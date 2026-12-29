"""Web console for the chili harvesting robot.

  ros2 launch chili_harvest chili_console.launch.py
  then open http://localhost:8080 in a browser on the robot PC.

The console can start/stop the camera, MoveIt + arm, perception and the
harvest controller for you, set the camera up automatically, show the live
detections, and start / pause / stop harvesting.
"""
import collections
import csv
import json
import os
import shlex
import shutil
import subprocess
import threading
import time

import cv2
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rcl_interfaces.srv import SetParameters
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from chili_harvest.console_procs import ProcessManager
from chili_harvest.console_web import serve

CSV_FIELDS = ['time', 'result', 'failed_step', 'x', 'y', 'z',
              'detect_to_start_s', 'cycle_s', 'dry_run']

PARAM_TYPES = {
    'ripeness_conf': float, 'seg_conf': float, 'min_color_fraction': float,
    'min_elongation': float, 'max_box_frac': float,
    'require_seg_match': bool, 'color_check': bool,
    'show_rejected': bool, 'zoom': float, 'other_conf': float, 'color_fallback': bool,
}
CAMERA_FAIL_PATTERNS = ['No matched video stream profile', 'startDevice failed',
                        'Failed to setup devices']


class Console(Node):
    def __init__(self):
        super().__init__('chili_console')
        p = self.declare_parameter
        p('host', '127.0.0.1')              # 0.0.0.0 = reachable from other PCs/phones
        p('port', 8080)
        p('camera_command', 'ros2 launch orbbec_camera astra.launch.xml')
        p('camera_args_to_try', ['', 'depth_format:=Y12', 'depth_format:=Y16'])
        p('camera_timeout', 20.0)
        p('color_info_topic', '/camera/color/camera_info')
        p('depth_info_topic', '/camera/depth/camera_info')
        p('color_topic', '/camera/color/image_raw')
        p('arm_hardware', True)
        p('log_dir', '~/chili_harvest_logs')
        self.gp = lambda n: self.get_parameter(n).value

        self.log_dir = os.path.expanduser(self.gp('log_dir'))
        os.makedirs(self.log_dir, exist_ok=True)
        self.state_file = os.path.join(self.log_dir, 'console_state.json')
        self.saved = self._load_saved()
        self.procs = ProcessManager(self.log_dir)
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.frame_cv = threading.Condition()
        self.frame_id, self.jpeg, self.feed = 0, None, 'none'
        self.t_debug = self.t_raw_enc = 0.0
        self.color_times = collections.deque(maxlen=60)
        self.t_depth = 0.0
        self.stats = self.dets = self.ctl = None
        self.t_stats = self.t_ctl = 0.0
        self.events = collections.deque(maxlen=80)
        self.setup = {'busy': False, 'task': None, 'message': '', 'ok': None}
        self.dry_run = bool(self.saved.get('dry_run', True))
        self.arm_hardware = bool(self.saved.get('arm_hardware', self.gp('arm_hardware')))
        self.last_harvest_state = None
        self.t_auto_restart = 0.0
        self.prev_status = {}

        q = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                       history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, '/chili/debug_image', self.on_debug, q)
        self.raw_qos = q
        self.raw_sub = self.create_subscription(Image, self.gp('color_topic'), self.on_raw, q)
        self.create_subscription(CameraInfo, self.gp('color_info_topic'), self.on_cinfo, q)
        self.create_subscription(CameraInfo, self.gp('depth_info_topic'), self.on_dinfo, q)
        self.create_subscription(String, '/chili/stats', self.on_stats, 10)
        self.create_subscription(String, '/chili/detections', self.on_dets, 10)
        self.create_subscription(String, '/chili/controller_status', self.on_ctl, 10)
        self.create_subscription(String, '/chili/harvest_status', self.on_harvest_state, 10)

        self.cli_enable = self.create_client(SetBool, '/chili/enable')
        self.cli_stop = self.create_client(Trigger, '/chili/stop')
        self.cli_scan = self.create_client(Trigger, '/chili/go_scan')
        self.cli_dry = self.create_client(SetBool, '/chili/set_dry_run')
        self.cli_params = self.create_client(SetParameters, '/chili_perception/set_parameters')
        self.create_timer(1.0, self.watch)

        web_dir = os.path.join(get_package_share_directory('chili_harvest'), 'web')
        host, port = self.gp('host'), int(self.gp('port'))
        self.httpd = serve(self, web_dir, host, port)
        url = f'http://{"localhost" if host in ("127.0.0.1", "0.0.0.0") else host}:{port}'
        self.event('info', f'Console ready at {url}')
        self.get_logger().info(f'\n\n   Chili harvest console:  {url}\n')

    # ------------------------------------------------------------ helpers
    def event(self, level, text):
        with self.lock:
            self.events.appendleft({'t': time.strftime('%H:%M:%S'), 'level': level, 'text': text})

    def _load_saved(self):
        try:
            with open(self.state_file) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _save(self, **kw):
        self.saved.update(kw)
        with open(self.state_file, 'w') as f:
            json.dump(self.saved, f, indent=1)

    def _node_names(self):
        try:
            return {n for n, _ in self.get_node_names_and_namespaces()}
        except Exception:  # noqa: BLE001
            return set()

    def _call(self, client, req, timeout=5.0):
        if not client.wait_for_service(timeout_sec=1.0):
            return None
        done = threading.Event()
        fut = client.call_async(req)
        fut.add_done_callback(lambda _: done.set())
        if not done.wait(timeout):
            return None
        return fut.result()

    def _publish_frame(self, img, feed):
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        with self.frame_cv:
            self.frame_id += 1
            self.jpeg, self.feed = buf.tobytes(), feed
            self.frame_cv.notify_all()

    # ------------------------------------------------------------ topics
    def on_debug(self, msg):
        self.t_debug = time.time()
        self._publish_frame(self.bridge.imgmsg_to_cv2(msg, 'bgr8'), 'detections')

    def on_raw(self, msg):
        now = time.time()
        if now - self.t_debug < 1.5 or now - self.t_raw_enc < 0.12:
            return                      # perception feed is live, or throttle to ~8 fps
        self.t_raw_enc = now
        self._publish_frame(self.bridge.imgmsg_to_cv2(msg, 'bgr8'), 'camera')

    def on_cinfo(self, msg):
        self.color_times.append(time.time())

    def on_dinfo(self, msg):
        self.t_depth = time.time()

    def on_stats(self, msg):
        self.stats, self.t_stats = json.loads(msg.data), time.time()

    def on_dets(self, msg):
        self.dets = json.loads(msg.data)

    def on_ctl(self, msg):
        self.ctl, self.t_ctl = json.loads(msg.data), time.time()

    def on_harvest_state(self, msg):
        s = msg.data
        if s != self.last_harvest_state:
            self.last_harvest_state = s
            level = 'warn' if s in ('STOPPED',) or s.startswith('[FAILED') else 'info'
            self.event(level, f'Arm: {s.lower()}')

    # ------------------------------------------------------------ status
    def camera_hz(self):
        now = time.time()
        recent = [t for t in self.color_times if now - t < 2.0]
        return round(len(recent) / 2.0, 1)

    def components(self):
        now, names = time.time(), self._node_names()
        P = {n: self.procs[n].status() for n in ProcessManager.NAMES}
        hz = self.camera_hz()
        depth_ok = now - self.t_depth < 2.0
        busy = self.setup['task'] if self.setup['busy'] else None

        def comp(status, detail):
            return {'status': status, 'detail': detail}

        out = {}
        if hz > 0 and depth_ok:
            out['camera'] = comp('ok', f'Colour and depth, {hz:.0f} fps')
        elif hz > 0:
            out['camera'] = comp('warn', f'Colour only ({hz:.0f} fps), no depth')
        elif busy in ('camera', 'all') or P['camera']['running']:
            out['camera'] = comp('starting', 'Waiting for images')
        elif self.setup.get('failed') == 'camera':
            out['camera'] = comp('error', 'Setup failed; see the camera log')
        else:
            out['camera'] = comp('off', 'Not running')

        if 'move_group' in names:
            servos = 'robot_arm_controller' in names
            out['robot'] = comp('ok', 'MoveIt and servos' if servos else 'MoveIt only (simulation)')
        elif P['robot']['running']:
            out['robot'] = comp('starting', 'Starting MoveIt')
        else:
            out['robot'] = comp('off', 'Not running')

        if self.stats and now - self.t_stats < 3.0:
            out['perception'] = comp('ok', f"{self.stats.get('fps', 0):.0f} fps, "
                                           f"{self.stats.get('infer_ms', 0):.0f} ms per frame")
        elif 'chili_perception' in names or P['perception']['running']:
            msg = 'Loading models' if 'chili_perception' not in names else 'Waiting for camera'
            out['perception'] = comp('starting', msg)
        else:
            out['perception'] = comp('off', 'Not running')

        if self.ctl and now - self.t_ctl < 6.0:
            mode = 'dry run' if self.ctl.get('dry_run') else 'live'
            out['controller'] = comp('ok', f'Ready, {mode}')
        elif 'chili_harvest_control' in names or P['controller']['running']:
            out['controller'] = comp('starting', 'Waiting for MoveIt')
        else:
            out['controller'] = comp('off', 'Not running')
        for k in out:
            out[k]['managed'] = P[k]['running']
        return out

    def watch(self):
        # Raw camera images are only needed while the detection feed is off; each one is
        # 0.9 MB, so stop receiving them while detection's annotated feed is live.
        now = time.time()
        if now - self.t_debug < 2.0 and self.raw_sub is not None:
            self.destroy_subscription(self.raw_sub)
            self.raw_sub = None
        elif now - self.t_debug > 3.0 and self.raw_sub is None:
            self.raw_sub = self.create_subscription(Image, self.gp('color_topic'), self.on_raw,
                                                    self.raw_qos)
        # Detection exited by itself (e.g. its camera link jammed): start a fresh one.
        det = self.procs['perception']
        if (det.died() and not self.setup['busy']
                and time.time() - self.t_auto_restart > 20.0):
            self.t_auto_restart = time.time()
            self.event('warn', 'Detection stopped receiving images; restarting it automatically')
            self._settings_applied = False
            det.start(self._commands('perception'))
        comps = self.components()
        labels = {'camera': 'Camera', 'robot': 'Arm and MoveIt', 'perception': 'Detection',
                  'controller': 'Harvest controller'}
        for k, c in comps.items():
            prev = self.prev_status.get(k)
            if prev and prev != c['status']:
                if c['status'] == 'ok':
                    self.event('ok', f"{labels[k]} is running")
                elif prev == 'ok':
                    self.event('warn', f"{labels[k]} stopped")
            self.prev_status[k] = c['status']
        # re-apply remembered detection settings when perception (re)appears
        if comps['perception']['status'] == 'ok' and not getattr(self, '_settings_applied', False):
            self._settings_applied = True
            settings = self.saved.get('perception', {})
            if settings:
                threading.Thread(target=self._apply_settings, args=(settings,), daemon=True).start()
        elif comps['perception']['status'] == 'off':
            self._settings_applied = False

    def _apply_settings(self, settings):
        for name, value in settings.items():
            if name in PARAM_TYPES:     # skip settings that no longer exist (e.g. auto zoom)
                self._set_param(name, value, remember=False)
        self.event('info', 'Applied your saved detection settings')

    def cycles(self, n=8):
        try:
            with open(os.path.join(self.log_dir, 'cycles.csv')) as f:
                lines = [r for r in csv.reader(f) if r]
            if lines and lines[0][0] == 'time':      # header row (may be missing)
                lines = lines[1:]
            rows = [dict(zip(CSV_FIELDS, r)) for r in lines]
        except OSError:
            return {'rows': [], 'total': 0, 'ok': 0}
        return {'rows': rows[-n:][::-1], 'total': len(rows),
                'ok': sum(r.get('result') == 'success' for r in rows)}

    def state(self):
        now = time.time()
        with self.lock:
            events = list(self.events)
        return {
            'components': self.components(),
            'setup': dict(self.setup),
            'feed': self.feed if self.jpeg and now - max(self.t_debug, self.t_raw_enc) < 3 else 'none',
            'stats': self.stats if self.stats and now - self.t_stats < 3 else None,
            'detections': self.dets if self.stats and now - self.t_stats < 3 else [],
            'controller': self.ctl if self.ctl and now - self.t_ctl < 6 else None,
            'mode': {'dry_run': self.dry_run, 'arm_hardware': self.arm_hardware},
            'saved_settings': self.saved.get('perception', {}),
            'camera_args': self.saved.get('camera_args'),
            'events': events[:40],
            'cycles': self.cycles(),
        }

    def wait_frame(self, last_id, timeout=2.0):
        with self.frame_cv:
            if self.frame_id == last_id:
                self.frame_cv.wait(timeout)
            return self.frame_id, (self.jpeg if self.frame_id != last_id else None)

    def log(self, proc):
        if proc == 'activity':
            with self.lock:
                return [f"{e['t']}  {e['text']}" for e in self.events][::-1]
        if proc not in ProcessManager.NAMES:
            return []
        return self.procs[proc].tail()

    # ------------------------------------------------------------ actions
    def action(self, req):
        a = req.get('action')
        if a == 'camera_setup':
            return self._background('camera', self._camera_setup)
        if a == 'start_all':
            return self._background('all', self._start_all)
        if a == 'start':
            return self._start(req.get('proc'))
        if a == 'restart':
            proc = req.get('proc')
            if proc not in ProcessManager.NAMES:
                return False, 'Unknown program'
            return self._background(proc, lambda: self._restart(proc))
        if a == 'restart_all':
            return self._background('all', self._restart_all)
        if a == 'stop':
            proc = req.get('proc')
            if proc not in ProcessManager.NAMES:
                return False, 'Unknown program'
            if proc in ('controller', 'robot'):
                self._call(self.cli_stop, Trigger.Request(), 2.0)
            ok, msg = self.procs[proc].stop()
            self.event('info', msg)
            return ok, msg
        if a == 'stop_all':
            self._call(self.cli_stop, Trigger.Request(), 2.0)
            threading.Thread(target=self.procs.stop_all, daemon=True).start()
            self.event('warn', 'Stopping all programs started by the console')
            return True, 'Stopping everything'
        if a in ('enable', 'pause'):
            res = self._call(self.cli_enable, SetBool.Request(data=(a == 'enable')))
            if res is None:
                return False, 'Harvest controller is not running'
            msg = 'Harvesting started' if a == 'enable' else 'Harvesting paused'
            self.event('ok' if a == 'enable' else 'info', msg)
            return True, msg
        if a == 'stop_arm':
            res = self._call(self.cli_stop, Trigger.Request())
            if res is None:
                return False, 'Harvest controller is not running. Cut servo power if the arm is moving.'
            self.event('warn', 'Arm stopped from the console')
            return True, 'Arm stopped'
        if a == 'go_scan':
            res = self._call(self.cli_scan, Trigger.Request())
            if res is None:
                return False, 'Harvest controller is not running'
            return res.success, res.message
        if a == 'set_mode':
            dry = bool(req.get('dry_run', True))
            if self.ctl and time.time() - self.t_ctl < 6.0:
                res = self._call(self.cli_dry, SetBool.Request(data=dry))
                if res is None or not res.success:
                    return False, res.message if res else 'Controller did not answer'
            self.dry_run = dry
            self._save(dry_run=dry)
            msg = 'Dry run: the arm plans but does not move' if dry else 'Live: the arm will move'
            self.event('warn' if not dry else 'info', msg)
            return True, msg
        if a == 'set_hardware':
            self.arm_hardware = bool(req.get('value', True))
            self._save(arm_hardware=self.arm_hardware)
            return True, ('Real servos will be used' if self.arm_hardware
                          else 'Simulation only: servos stay off') + ' next time the arm starts'
        if a == 'set_param':
            return self._set_param(req.get('name'), req.get('value'))
        if a == 'reset_settings':
            self._save(perception={})
            return True, 'Saved settings cleared; restart detection to use the config file values'
        return False, f'Unknown action {a}'

    def _set_param(self, name, value, remember=True):
        if name not in PARAM_TYPES:
            return False, f'{name} cannot be changed here'
        value = PARAM_TYPES[name](value)
        req = SetParameters.Request(parameters=[Parameter(name, value=value).to_parameter_msg()])
        res = self._call(self.cli_params, req, 3.0)
        if res is None:
            return False, 'Detection is not running'
        if not res.results[0].successful:
            return False, res.results[0].reason or 'Rejected'
        if remember:
            self._save(perception={**self.saved.get('perception', {}), name: value})
        return True, f'{name} set to {value}'

    def _background(self, task, fn):
        with self.lock:
            if self.setup['busy']:
                return False, 'Setup is already running'
            self.setup = {'busy': True, 'task': task, 'message': 'Starting...', 'ok': None}

        def run():
            ok, msg = False, ''
            try:
                ok, msg = fn()
            except Exception as e:  # noqa: BLE001
                ok, msg = False, f'Error: {e}'
            failed = None if ok else (task if task == 'camera' else self.setup.get('failed'))
            self.setup = {'busy': False, 'task': task, 'message': msg, 'ok': ok, 'failed': failed}
            self.event('ok' if ok else 'error', msg)
        threading.Thread(target=run, daemon=True).start()
        return True, 'Working on it'

    def _progress(self, msg, failed=None):
        self.setup['message'] = msg
        if failed:
            self.setup['failed'] = failed
        self.event('info', msg)

    def _commands(self, proc, camera_args=''):
        if proc == 'camera':
            return shlex.split(self.gp('camera_command')) + shlex.split(camera_args or '')
        if proc == 'robot':
            hw = 'true' if self.arm_hardware else 'false'
            return ['ros2', 'launch', 'chili_harvest', 'chili_robot.launch.py',
                    f'use_hardware:={hw}']
        if proc == 'perception':
            return ['ros2', 'launch', 'chili_harvest', 'chili_harvest.launch.py', 'control:=false']
        if proc == 'controller':
            dry = 'true' if self.dry_run else 'false'
            return ['ros2', 'launch', 'chili_harvest', 'chili_harvest.launch.py',
                    'perception:=false', f'dry_run:={dry}']
        raise ValueError(proc)

    def _start(self, proc):
        if proc not in ProcessManager.NAMES:
            return False, 'Unknown program'
        if proc == 'camera':
            return self._background('camera', self._camera_setup)
        ok, msg = self.procs[proc].start(self._commands(proc))
        self.event('info', msg)
        return ok, msg

    # ------------------------------------------------------------ restart
    LABELS = {'camera': 'Camera', 'robot': 'Arm and MoveIt', 'perception': 'Detection',
              'controller': 'Harvest controller'}

    def _restart(self, proc):
        label = self.LABELS[proc]
        if proc in ('controller', 'robot'):
            self._call(self.cli_stop, Trigger.Request(), 2.0)
        self._progress(f'Restarting {label.lower()}')
        self.procs[proc].stop()
        if proc == 'perception':
            self._settings_applied = False
        # wait until the old one has really gone
        self._wait(lambda: self.components()[proc]['status'] != 'ok', 10)
        if proc == 'camera':
            return self._camera_setup()
        self.procs[proc].start(self._commands(proc))
        ok = self._wait(lambda: self.components()[proc]['status'] == 'ok',
                        90 if proc == 'perception' else 60)
        return (True, f'{label} restarted') if ok else (
            False, f'{label} did not come back. Open its log.')

    def _restart_all(self):
        self._call(self.cli_stop, Trigger.Request(), 2.0)
        self._progress('Stopping everything')
        self.procs.stop_all()
        self._settings_applied = False
        self._wait(lambda: all(c['status'] != 'ok' for k, c in self.components().items()
                               if k != 'camera'), 15)
        self._wait(lambda: not self._camera_live(), 5)
        ok, msg = self._start_all()
        return ok, ('Everything restarted. Press Start harvesting when ready.' if ok else msg)

    # ------------------------------------------------------------ camera
    def _camera_live(self):
        return self.camera_hz() > 0 and time.time() - self.t_depth < 2.0

    def _camera_setup(self):
        if self._camera_live():
            return True, 'Camera is already running'
        if self.camera_hz() > 0 and not self.procs['camera'].running():
            return False, ('A camera started outside the console is running without depth. '
                           'Close it, then set up again.')
        if shutil.which('lsusb'):
            try:
                usb = subprocess.run(['lsusb'], capture_output=True, text=True, timeout=5).stdout
                if '2bc5' not in usb.lower():
                    return False, ('Camera not found on USB. Check the cable or try '
                                   'another USB port, then set up again.')
            except (OSError, subprocess.SubprocessError):
                pass
        tries, seen = [], set()
        for args in [self.saved.get('camera_args')] + list(self.gp('camera_args_to_try')):
            if args is None or args in seen:
                continue
            seen.add(args)
            tries.append(args)
        cam = self.procs['camera']
        for i, args in enumerate(tries, 1):
            cam.stop()
            label = args or 'default settings'
            self._progress(f'Camera: trying {label} ({i} of {len(tries)})')
            cam.start(self._commands('camera', args))
            t0, deadline = time.time(), time.time() + float(self.gp('camera_timeout'))
            while time.time() < deadline:
                time.sleep(0.5)
                if self._camera_live():
                    self._save(camera_args=args)
                    return True, f'Camera ready with {label}'
                if not cam.running():
                    break
                if time.time() - t0 > 4 and cam.log_contains(CAMERA_FAIL_PATTERNS):
                    break
        cam.stop()
        return False, ('Camera did not start with any setting. Open the camera log below; '
                       'unplug and replug the camera and try again.')

    # ------------------------------------------------------------ start all
    def _wait(self, cond, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.5)
        return False

    def _start_all(self):
        comps = self.components()
        if comps['camera']['status'] != 'ok':
            ok, msg = self._camera_setup()
            if not ok:
                self.setup['failed'] = 'camera'
                return False, msg
        self._progress('Camera ready')

        if self.components()['robot']['status'] != 'ok':
            self._progress('Starting arm and MoveIt')
            self.procs['robot'].start(self._commands('robot'))
            if not self._wait(lambda: self.components()['robot']['status'] == 'ok', 60):
                return False, 'MoveIt did not start within 60 s. Open the arm log.'
        self._progress('Arm and MoveIt ready')

        if self.components()['perception']['status'] != 'ok':
            self._progress('Loading detection models (this can take 30 s)')
            self.procs['perception'].start(self._commands('perception'))
            if not self._wait(lambda: self.components()['perception']['status'] == 'ok', 90):
                return False, 'Detection did not start. Open the detection log.'
        self._progress('Detection ready')

        if self.components()['controller']['status'] != 'ok':
            self._progress('Starting harvest controller')
            self.procs['controller'].start(self._commands('controller'))
            if not self._wait(lambda: self.components()['controller']['status'] == 'ok', 60):
                return False, 'Harvest controller did not start. Open the controller log.'
        return True, 'Everything is running. Press Start harvesting when ready.'


def main(args=None):
    rclpy.init(args=args)
    node = Console()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('Stopping programs started by the console...')
        node.procs.stop_all()
        node.httpd.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
