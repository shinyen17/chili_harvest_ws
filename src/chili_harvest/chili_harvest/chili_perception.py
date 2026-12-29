"""Chili perception node.

Pipeline per colour frame:
  1. Ripeness detector (YOLO detect)      -> boxes labelled ripe / semi-ripe / unripe
  2. Chili + stem segmentation (YOLO seg) -> chili masks, stem masks (full frame)
  3. False-positive filters on every ripeness box (hands, table legs, ...):
       a. size: not tiny, not filling the frame
       b. both models agree: the segmentation model must also see a chili there
       c. colour: enough strongly red or green pixels (chili skin)
       d. shape: elongated like a chili
  4. Each confirmed ripe chili -> attached stem mask -> cut pixel
  5. Depth (stem, else chili body) -> 3D point -> TF to base_link

Publishes
  /chili/harvest_target  geometry_msgs/PointStamped  (base frame, nearest confirmed ripe chili)
  /chili/detections      std_msgs/String  JSON list: label, conf, box, status, reason, cut point
  /chili/stats           std_msgs/String  JSON counts, timing, current filter settings
  /chili/debug_image     sensor_msgs/Image (annotated frame, shown by the web console)

All thresholds are ROS parameters and can be changed while running
(ros2 param set /chili_perception ripeness_conf 0.7, or from the web console).
"""
import json
import os
import threading
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_geometry_msgs import do_transform_point  # noqa: F401  (registers PointStamped)
from tf2_ros import Buffer, TransformListener
from ultralytics import YOLO

from chili_harvest import vision_utils as vu

COLORS = {  # BGR
    'ripe': (29, 50, 196),
    'semiripe': (26, 138, 212),
    'unripe': (59, 138, 76),
}
GREY = (170, 170, 170)
STEM_GREEN = (80, 220, 120)
CUT_YELLOW = (40, 220, 255)

# Settings the web console may change at runtime (shown back in /chili/stats).
TUNABLE = ['ripeness_conf', 'seg_conf', 'require_seg_match', 'color_check',
           'min_color_fraction', 'min_elongation', 'max_box_frac',
           'show_rejected', 'zoom', 'other_conf', 'color_fallback']


class ChiliPerception(Node):
    def __init__(self):
        super().__init__('chili_perception')

        p = self.declare_parameter
        p('ripeness_model', 'chili_ripeness.pt')
        p('seg_model', 'chili_stem_seg.pt')
        p('models_dir', '~/chili_models')   # searched if a model is not in the package
        p('ripe_classes', ['ripe'])
        p('chili_class', 'chili')
        p('stem_class', 'stem')
        p('ripeness_conf', 0.6)            # ripe chilies (these start a harvest)
        p('other_conf', 0.3)               # semiripe / unripe (never harvested, so looser)
        # semiripe / unripe do not need the segmentation model to agree (it often misses them)
        p('relax_non_ripe', True)
        # chili found by the segmentation model but missed by the ripeness model:
        # guess ripeness from skin colour (red = ripe, green = unripe, orange/mix = semiripe)
        p('color_fallback', True)
        p('harvest_color_ripe', False)     # may a colour-guessed ripe chili start a harvest?
        p('seg_conf', 0.35)
        p('imgsz', 640)
        p('device', '')                    # '' = auto, 'cpu', '0' = first GPU
        # false-positive filters
        p('require_seg_match', True)
        p('match_iou', 0.3)
        p('color_check', True)
        p('min_color_fraction', 0.30)
        p('min_elongation', 1.3)           # 0 = off
        p('min_box_frac', 0.0005)
        p('max_box_frac', 0.20)
        p('show_rejected', True)
        # camera / geometry
        p('color_topic', '/camera/color/image_raw')
        p('depth_topic', '/camera/depth/image_raw')
        p('info_topic', '/camera/color/camera_info')
        p('base_frame', 'base_link')
        p('camera_frame', 'camera_color_optical_frame')  # '' = take it from camera_info
        p('min_depth_mm', 150)
        p('max_depth_mm', 1500)
        p('max_depth_jump_mm', 30.0)
        p('flip_depth_horizontal', False)
        p('stem_cut_ratio', 0.5)           # 0 = at the chili, 1 = far end of stem
        p('stem_gap_px', 12)
        p('stem_max_area_ratio', 0.5)      # a "stem" bigger than half the chili is a leaf
        p('stem_must_be_above', True)      # hanging chili: its stem is above its centre
        p('show_window', False)            # the web console shows the feed instead
        p('show_depth_overlay', False)
        p('process_every_n', 1)
        # Zoom: run both models on an enlarged window of the image, so a chili at a
        # distance where depth works looks as big as in the close-up training photos.
        # 1.0 = off, 2.0 = middle half of the image. zoom_center_x/y move the window
        # (0..1 of the image; 0.5, 0.5 = centre). Chilies outside the window are not seen.
        p('zoom', 1.5)
        p('zoom_center_x', 0.5)
        p('zoom_center_y', 0.5)
        # Display only: keep a box / stem / cut point on screen this long after it briefly
        # disappears, so the video does not flicker. Detections, counts and targets are
        # NOT held (harvesting reacts to the current frame only). 0 = off.
        p('display_hold_s', 0.5)
        p('zoom_crop_view', True)   # show only the zoomed part on the website, full size

        self.gp = lambda n: self.get_parameter(n).value

        self.model_ripe = YOLO(self._model_path(self.gp('ripeness_model')))
        self.model_seg = YOLO(self._model_path(self.gp('seg_model')))
        self.ripe_set = {vu.normalize_label(c) for c in self.gp('ripe_classes')}
        self.chili_cls = vu.normalize_label(self.gp('chili_class'))
        self.stem_cls = vu.normalize_label(self.gp('stem_class'))
        self.get_logger().info(f'Ripeness classes: {self.model_ripe.names}')
        self.get_logger().info(f'Segmentation classes: {self.model_seg.names}')
        self._check_class_names()

        self.bridge = CvBridge()
        self.K = None
        self.cam_frame = self.gp('camera_frame') or None
        self.depth = None
        self.depth_warned = False
        self.frame_i = 0
        self.fps, self._t_last = 0.0, None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Receiving and processing run in separate threads: frames keep being taken
        # from the camera while the two models are busy, so the link never jams.
        self.cb_rx = MutuallyExclusiveCallbackGroup()
        self.cb_work = MutuallyExclusiveCallbackGroup()
        self.lock = threading.Lock()
        self.latest_color, self.new_frame = None, False
        self.t_color = self.t_info = 0.0
        self.got_color = False
        self.reconnects = 0
        self.t_retry = 0.0
        self.held = []      # what was drawn recently (display hold)
        self.subs = []
        self._subscribe()
        self.create_timer(0.005, self.process, callback_group=self.cb_work)
        self.create_timer(1.0, self.watchdog, callback_group=self.cb_rx)

        self.pub_target = self.create_publisher(PointStamped, '/chili/harvest_target', 10)
        self.pub_dets = self.create_publisher(String, '/chili/detections', 10)
        self.pub_stats = self.create_publisher(String, '/chili/stats', 10)
        self.pub_img = self.create_publisher(Image, '/chili/debug_image', 1)

        if self.gp('show_window'):
            cv2.namedWindow('Chili perception', cv2.WINDOW_NORMAL)
        self.get_logger().info('Chili perception ready, waiting for camera...')

    # ---------------------------------------------------------------- setup
    def _model_path(self, name):
        name = os.path.expanduser(name)
        candidates = [name] if os.path.isabs(name) else [
            os.path.join(get_package_share_directory('chili_harvest'), 'models', name),
            os.path.join(os.path.expanduser(self.gp('models_dir')), name),
        ]
        for c in candidates:
            if os.path.exists(c):
                self.get_logger().info(f'Loading model {c}')
                return c
        raise FileNotFoundError(
            f'Model {name} not found in: {candidates}. Put it in ~/chili_models/ '
            '(survives reinstalling the workspace) or in src/chili_harvest/models/ and rebuild.')

    def _check_class_names(self):
        ripe_names = {vu.normalize_label(n) for n in self.model_ripe.names.values()}
        seg_names = {vu.normalize_label(n) for n in self.model_seg.names.values()}
        if not self.ripe_set & ripe_names:
            self.get_logger().error(f'None of ripe_classes {self.ripe_set} is in the ripeness '
                                    f'model {ripe_names}. Fix the parameter.')
        for c in (self.chili_cls, self.stem_cls):
            if c not in seg_names:
                self.get_logger().error(f"Class '{c}' not in segmentation model {seg_names}.")

    # ------------------------------------------------------------ callbacks
    def _subscribe(self):
        for sub in self.subs:
            self.destroy_subscription(sub)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.subs = [
            self.create_subscription(Image, self.gp('color_topic'), self.on_color, qos,
                                     callback_group=self.cb_rx),
            self.create_subscription(Image, self.gp('depth_topic'), self.on_depth, qos,
                                     callback_group=self.cb_rx),
            self.create_subscription(CameraInfo, self.gp('info_topic'), self.on_info, 10,
                                     callback_group=self.cb_rx),
        ]

    def watchdog(self):
        """Camera still running (camera_info arrives) but no colour image for 3 s:
        reconnect once; if that does not help, exit so a fresh program is started."""
        now = time.time()
        if now - self.t_color < 2.0:
            self.reconnects = 0                          # real images flowing again
        if (self.got_color and now - self.t_info < 2.0 and now - self.t_color > 3.0
                and now - self.t_retry > 3.0):
            if self.reconnects >= 1:
                # Reconnecting inside this program did not help: the message link of this
                # process is jammed. Exit so the console starts a fresh detection program.
                self.get_logger().error('Camera images still not arriving after reconnecting; '
                                        'exiting so detection can be restarted fresh')
                os._exit(3)
            self.reconnects += 1
            self.get_logger().warn('No camera images for 3 s while the camera is running; '
                                   'reconnecting to the camera topics')
            self._subscribe()
            self.t_retry = now          # give the new subscription time to receive

    def on_color(self, msg):
        with self.lock:
            self.latest_color, self.new_frame = msg, True
        self.t_color = time.time()
        self.got_color = True

    def on_info(self, msg):
        self.t_info = time.time()
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            if self.cam_frame is None:
                self.cam_frame = msg.header.frame_id or 'camera_color_optical_frame'
            self.get_logger().info(f'Camera intrinsics received, frame = {self.cam_frame}')

    def on_depth(self, msg):
        d = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        if d.dtype.kind == 'f':          # 32FC1 in metres -> millimetres
            d = np.nan_to_num(d * 1000.0).astype(np.uint16)
        if self.gp('flip_depth_horizontal'):
            d = cv2.flip(d, 1)
        self.depth = d

    def process(self):
        with self.lock:
            if not self.new_frame:
                return
            msg, self.new_frame = self.latest_color, False
        self.frame_i += 1
        if self.K is None or self.depth is None:
            return
        if self.frame_i % max(1, self.gp('process_every_n')):
            return
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        h, w = img.shape[:2]
        depth = self.depth
        if depth.shape[:2] != (h, w):
            if not self.depth_warned:
                self.get_logger().warn(
                    f'Depth {depth.shape[:2]} != colour {(h, w)}; resizing. Turn on depth '
                    'registration in the camera driver so pixels line up.')
                self.depth_warned = True
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST)

        t0 = time.time()
        kw = dict(imgsz=self.gp('imgsz'), verbose=False)
        if self.gp('device'):
            kw['device'] = self.gp('device')
        crop = self._zoom_window(w, h)
        x0, y0, cw, ch = crop
        view = img[y0:y0 + ch, x0:x0 + cw]
        conf_lo = min(float(self.gp('ripeness_conf')), float(self.gp('other_conf')))
        r_ripe = self.model_ripe(view, conf=conf_lo, **kw)[0]
        r_seg = self.model_seg(view, conf=self.gp('seg_conf'), retina_masks=True, **kw)[0]
        infer_ms = (time.time() - t0) * 1000.0
        stamp = getattr(msg.header, 'stamp', None)
        t_cap = (stamp.sec + stamp.nanosec * 1e-9) if hasattr(stamp, 'sec') else 0.0
        now = time.time()
        if self._t_last is not None:
            dt = max(1e-3, now - self._t_last)
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt) if self.fps else 1.0 / dt
        self._t_last = now

        chili_boxes, chili_masks, stem_masks = self._split_seg(r_seg, h, w, crop)
        chili_confs = self._chili_confs
        vis = img.copy()
        if self.gp('show_depth_overlay'):
            dv = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255.0 / 1500), cv2.COLORMAP_JET)
            vis = cv2.addWeighted(vis, 0.5, dv, 0.5, 0)
        crop_view = self.gp('zoom_crop_view') and (cw < w or ch < h)
        if not crop_view and (cw < w or ch < h):   # zoom window drawn on the full image
            outside = np.ones((h, w), bool)
            outside[y0:y0 + ch, x0:x0 + cw] = False
            vis[outside] = (vis[outside] * 0.45).astype(np.uint8)
            cv2.rectangle(vis, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (235, 235, 235), 1,
                          cv2.LINE_AA)
            label = f"zoom x{w / cw:.1f}"
            cv2.putText(vis, label, (x0 + 6, y0 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)

        # ---- 1. filter every ripeness box -------------------------------------
        candidates, rejected = [], []
        offset = np.array([x0, y0, x0, y0], float)
        for box, cls, conf in zip(r_ripe.boxes.xyxy.cpu().numpy() + offset,
                                  r_ripe.boxes.cls.cpu().numpy().astype(int),
                                  r_ripe.boxes.conf.cpu().numpy()):
            name = self.model_ripe.names[cls]
            key = vu.normalize_label(name)
            is_ripe = key in self.ripe_set
            if conf < float(self.gp('ripeness_conf') if is_ripe else self.gp('other_conf')):
                continue
            det = {'label': name, 'key': key,
                   'conf': round(float(conf), 3), 'box': [int(v) for v in box]}
            strict = is_ripe or not self.gp('relax_non_ripe')
            ci, reason = self._check(img, box, w, h, chili_boxes, chili_masks, strict)
            if reason:
                det.update(status='rejected', reason=reason)
                rejected.append(det)
            else:
                det['_ci'] = ci
                candidates.append(det)

        # ---- 1b. chilies only the segmentation model found: ripeness by colour ----
        if self.gp('color_fallback'):
            used = {d['_ci'] for d in candidates if d['_ci'] is not None}
            ripe_boxes = [d['box'] for d in candidates + rejected]
            for ci, (cbox, cmask) in enumerate(zip(chili_boxes, chili_masks)):
                if ci in used or vu.match_chili(cbox, ripe_boxes, 0.3) is not None:
                    continue
                cbox = [int(v) for v in cbox]
                _, reason = self._check(img, cbox, w, h, chili_boxes, chili_masks, False,
                                        ci_known=ci)
                key, shares = vu.ripeness_from_color(img, cmask)
                if reason or key is None:
                    continue
                candidates.append({'label': f'{key} (colour)', 'key': key, 'source': 'colour',
                                   'conf': round(chili_confs[ci], 3), 'box': cbox,
                                   'colour': shares, '_ci': ci})

        # ---- 2. persistence over frames --------------------------------------
        for det in candidates:          # no multi-frame check: counts from the first frame
            det['status'] = 'confirmed'

        # ---- 3. masks, stems and cut points --------------------------------
        counts = {'ripe': 0, 'semiripe': 0, 'unripe': 0, 'other': 0}
        dets = []
        if self.gp('show_rejected'):    # every stem the model found, even unattached (faint)
            for sm in stem_masks:
                self._draw_mask(vis, sm, STEM_GREEN, False)
        shown = []
        for det in candidates:
            ci = det.pop('_ci')
            det['mask'] = ci is not None
            stem_drawn = None
            if ci is not None:
                self._draw_mask(vis, chili_masks[ci],
                                COLORS.get(det['key'], GREY), det['status'] == 'confirmed')
            if det['status'] == 'confirmed':
                k = det['key'] if det['key'] in counts else 'other'
                counts[k] += 1
                det['ripe'] = det['key'] in self.ripe_set and (
                    det.get('source') != 'colour' or self.gp('harvest_color_ripe'))
                if det['ripe']:
                    det.update(self._locate_cut(depth, det['box'], ci, chili_masks,
                                                stem_masks, vis))
                    stem_drawn = det.pop('_stem', None)
                else:   # show its stem too, but no cut point
                    si, _ = vu.select_stem(stem_masks,
                                           chili_mask=chili_masks[ci] if ci is not None else None,
                                           chili_box=det['box'], gap_px=self.gp('stem_gap_px'),
                                           **self._stem_filters())
                    if si is not None:
                        self._draw_mask(vis, stem_masks[si], STEM_GREEN, True)
                        stem_drawn = stem_masks[si]
                now = time.time()
                shown.append({'box': det['box'], 't': now, 't_stem': now,
                              'det': {k: det[k] for k in ('box', 'key', 'label', 'conf')}
                              | {'status': 'confirmed'},
                              'mask': chili_masks[ci] if ci is not None else None,
                              'stem': stem_drawn, 'cut_px': det.get('cut_px'),
                              'cut_ok': det.pop('_cut_ok', None)})
            det.pop('_cut_ok', None)
            dets.append(det)
        dets += rejected

        self._hold_display(vis, shown)
        if self.gp('show_rejected'):
            for d in rejected:
                self._draw_box(vis, d, dashed=True)
        for d in dets:
            if d['status'] != 'rejected':
                self._draw_box(vis, d, dashed=d['status'] == 'verifying')

        target = self._choose_target(dets)
        if target is not None:
            pt = PointStamped()
            pt.header.stamp = msg.header.stamp
            pt.header.frame_id = self.gp('base_frame')
            pt.point.x, pt.point.y, pt.point.z = target['cut_base']
            self.pub_target.publish(pt)

        stats = dict(counts,
                     verifying=sum(d['status'] == 'verifying' for d in dets),
                     rejected=len(rejected),
                     stems_found=len(stem_masks),
                     stems_matched=sum('cut_px' in d for d in dets),
                     targets=int(target is not None),
                     target=target.get('cut_base') if target else None,
                     infer_ms=round(infer_ms, 1), fps=round(self.fps, 1),
                     latency_ms=round((time.time() - t_cap) * 1000.0, 1)
                     if 0 < time.time() - t_cap < 30 else None,
                     masks=sum(d.get('mask', False) for d in dets),
                     settings={k: self.gp(k) for k in TUNABLE})
        self.pub_dets.publish(String(data=json.dumps(dets)))
        self.pub_stats.publish(String(data=json.dumps(stats)))
        if crop_view:   # the website shows only the zoomed part, enlarged to full size
            vis = cv2.resize(vis[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.putText(vis, f"zoom x{w / cw:.1f}", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (235, 235, 235), 1, cv2.LINE_AA)
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(vis, 'bgr8'))
        if self.gp('show_window'):
            cv2.imshow('Chili perception', vis)
            cv2.waitKey(1)

    # -------------------------------------------------------------- filters
    def _check(self, img, box, w, h, chili_boxes, chili_masks, strict=True, ci_known=None):
        """Returns (matched chili index or None, rejection reason or '').
        strict=False: the segmentation model does not have to agree (semiripe / unripe)."""
        frac = vu.box_area_fraction(box, w, h)
        if frac < self.gp('min_box_frac'):
            return None, 'too small'
        if frac > self.gp('max_box_frac'):
            return None, 'too large (object too close or not a chili)'
        ci = ci_known if ci_known is not None else vu.match_chili(box, chili_boxes,
                                                                  self.gp('match_iou'))
        if ci is None and self.gp('require_seg_match') and strict:
            return None, 'segmentation model does not see a chili here'
        region = chili_masks[ci] if ci is not None else vu._box_mask(img.shape[:2], box)
        if self.gp('color_check'):
            frac_c, _, _ = vu.chili_color_fraction(img, region)
            if frac_c < self.gp('min_color_fraction'):
                return ci, f'colour not like a chili ({frac_c:.0%})'
        min_el = self.gp('min_elongation')
        if min_el > 0 and ci is not None:
            el = vu.elongation(region)
            if el < min_el:
                return ci, f'shape not like a chili ({el:.1f})'
        return ci, ''

    # -------------------------------------------------------------- helpers
    def _zoom_window(self, w, h):
        """(x0, y0, width, height) of the part of the image the models look at."""
        z = float(self.gp('zoom'))
        cx = float(self.gp('zoom_center_x')) * w
        cy = float(self.gp('zoom_center_y')) * h
        z = max(1.0, z)
        cw, ch = int(round(w / z)), int(round(h / z))
        x0 = int(np.clip(round(cx - cw / 2), 0, w - cw))  # noqa: E501
        y0 = int(np.clip(round(cy - ch / 2), 0, h - ch))
        return x0, y0, cw, ch

    def _split_seg(self, r, h, w, crop=None):
        """Masks and boxes in full-image coordinates (undoing the zoom)."""
        x0, y0, cw, ch = crop or (0, 0, w, h)
        chili_boxes, chili_masks, stem_masks = [], [], []
        self._chili_confs = []
        if r.masks is None:
            return chili_boxes, chili_masks, stem_masks
        masks = r.masks.data.cpu().numpy()
        try:
            confs = r.boxes.conf.cpu().numpy()
        except AttributeError:
            confs = []
        offset = np.array([x0, y0, x0, y0], float)
        for i, cls in enumerate(r.boxes.cls.cpu().numpy().astype(int)):
            mc = masks[i]
            if mc.shape != (ch, cw):
                mc = cv2.resize(mc, (cw, ch), interpolation=cv2.INTER_NEAREST)
            m = np.zeros((h, w), bool)
            m[y0:y0 + ch, x0:x0 + cw] = mc > 0.5
            name = vu.normalize_label(self.model_seg.names[cls])
            if name == self.chili_cls:
                chili_boxes.append(r.boxes.xyxy[i].cpu().numpy() + offset)
                chili_masks.append(m)
                self._chili_confs.append(float(confs[i]) if i < len(confs) else 0.0)
            elif name == self.stem_cls:
                stem_masks.append(m)
        return chili_boxes, chili_masks, stem_masks

    def _stem_filters(self):
        return {'max_area_ratio': float(self.gp('stem_max_area_ratio')),
                'require_above': bool(self.gp('stem_must_be_above'))}

    def _locate_cut(self, depth, box, ci, chili_masks, stem_masks, vis):
        out = {}
        chili_mask = chili_masks[ci] if ci is not None else None
        si, attach = vu.select_stem(stem_masks, chili_mask=chili_mask, chili_box=box,
                                    gap_px=self.gp('stem_gap_px'),
                                    **self._stem_filters())
        if si is None:
            out['reason'] = 'no stem attached'
            return out
        stem = stem_masks[si]
        self._draw_mask(vis, stem, STEM_GREEN, True)
        out['_stem'] = stem
        px = vu.cut_pixel(stem, attach, self.gp('stem_cut_ratio'))
        if px is None:
            out['reason'] = 'empty stem mask'
            return out
        u, v = px
        out['cut_px'] = [u, v]

        lo, hi = self.gp('min_depth_mm'), self.gp('max_depth_mm')
        stem_area = cv2.dilate(stem.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        z_stem = vu.robust_depth_mm(depth, stem_area, lo, hi)
        body = chili_mask if chili_mask is not None else vu._box_mask(depth.shape[:2], box)
        z_chili = vu.robust_depth_mm(depth, body, lo, hi)
        z_mm, src = vu.fuse_depth(z_stem, z_chili, self.gp('max_depth_jump_mm'))
        if z_mm is None:
            out['reason'] = 'no valid depth (move the chili further away)'
            out['_cut_ok'] = False
            cv2.circle(vis, (u, v), 7, (40, 40, 230), 2, cv2.LINE_AA)
            return out
        cam = vu.deproject(u, v, z_mm / 1000.0, self.K)
        out['cut_cam'] = [round(c, 4) for c in cam]
        out['depth_source'] = src

        base = self._to_base(cam)
        if base is None:
            out['reason'] = 'arm position unknown (robot not running)'
        else:
            out['cut_base'] = [round(c, 4) for c in base]
        out['_cut_ok'] = True
        self._draw_cut(vis, (u, v), True)
        return out

    @staticmethod
    def _draw_cut(vis, px, ok):
        u, v = int(px[0]), int(px[1])
        if ok:
            cv2.circle(vis, (u, v), 7, CUT_YELLOW, -1, cv2.LINE_AA)
            cv2.circle(vis, (u, v), 11, CUT_YELLOW, 1, cv2.LINE_AA)
        else:
            cv2.circle(vis, (u, v), 7, (40, 40, 230), 2, cv2.LINE_AA)

    def _hold_display(self, vis, shown):
        """Draw what flickered out for a moment (display only, see display_hold_s).
        shown: what this frame drew, one entry per chili. Returns nothing."""
        hold = float(self.gp('display_hold_s'))
        now = time.time()
        if hold <= 0:
            self.held = []
            return
        prev = [e for e in self.held if now - e['t'] < hold]
        used = set()
        for e in shown:
            j = vu.match_chili(e['box'], [q['box'] for q in prev], 0.3)
            if j is None:
                continue
            used.add(j)
            q = prev[j]
            if e['stem'] is None and q['stem'] is not None and now - q['t_stem'] < hold:
                # chili still seen, its stem flickered out: show the last stem + cut point
                self._draw_mask(vis, q['stem'], STEM_GREEN, True)
                if q['cut_px'] is not None:
                    self._draw_cut(vis, q['cut_px'], q['cut_ok'])
                e.update(stem=q['stem'], cut_px=q['cut_px'], cut_ok=q['cut_ok'],
                         t_stem=q['t_stem'])
        keep = list(shown)
        for j, q in enumerate(prev):
            if j in used:
                continue
            # chili not seen in this frame: show it as it was last seen
            if q['mask'] is not None:
                self._draw_mask(vis, q['mask'], COLORS.get(q['det']['key'], GREY), True)
            if q['stem'] is not None and now - q['t_stem'] < hold:
                self._draw_mask(vis, q['stem'], STEM_GREEN, True)
                if q['cut_px'] is not None:
                    self._draw_cut(vis, q['cut_px'], q['cut_ok'])
            self._draw_box(vis, q['det'])
            keep.append(q)
        self.held = keep

    def _to_base(self, cam_xyz):
        pt = PointStamped()
        pt.header.frame_id = self.cam_frame
        pt.point.x, pt.point.y, pt.point.z = cam_xyz
        try:
            tf = self.tf_buffer.lookup_transform(self.gp('base_frame'), self.cam_frame,
                                                 rclpy.time.Time())
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'TF {self.cam_frame} -> base: {e}',
                                   throttle_duration_sec=10.0)
            return None
        p = do_transform_point(pt, tf).point
        return (p.x, p.y, p.z)

    def _choose_target(self, dets):
        # nearest confirmed ripe chili with a valid cut point; reach is checked by the controller
        best, best_d = None, float('inf')
        for d in dets:
            if d.get('status') == 'confirmed' and d.get('ripe') and 'cut_base' in d:
                dist = float(np.linalg.norm(d['cut_base']))
                if dist < best_d:
                    best, best_d = d, dist
        return best

    @staticmethod
    def _draw_mask(vis, mask, color, solid):
        """Tint a segmentation mask and outline it."""
        a = 0.40 if solid else 0.20
        vis[mask] = ((1 - a) * vis[mask] + a * np.array(color)).astype(np.uint8)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, color, 1, cv2.LINE_AA)

    def _draw_box(self, vis, d, dashed=False):
        x1, y1, x2, y2 = d['box']
        rejected = d['status'] == 'rejected'
        c = GREY if rejected else COLORS.get(d['key'], (200, 200, 200))
        if dashed:
            for (a, b) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                           ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
                n = max(1, int(np.hypot(b[0] - a[0], b[1] - a[1]) // 8))
                for i in range(0, n, 2):
                    p0 = (int(a[0] + (b[0] - a[0]) * i / n), int(a[1] + (b[1] - a[1]) * i / n))
                    p1 = (int(a[0] + (b[0] - a[0]) * (i + 1) / n),
                          int(a[1] + (b[1] - a[1]) * (i + 1) / n))
                    cv2.line(vis, p0, p1, c, 1, cv2.LINE_AA)
        else:
            cv2.rectangle(vis, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
        if rejected:
            text = 'not a chili'
        elif d['status'] == 'verifying':
            text = f"{d['label']} (checking)"
        else:
            text = f"{d['label']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 6, y1)
        if not dashed:
            cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty), c, -1)
            cv2.putText(vis, text, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(vis, text, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1,
                        cv2.LINE_AA)


def main(args=None):
    rclpy.init(args=args)
    node = ChiliPerception()
    try:
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
