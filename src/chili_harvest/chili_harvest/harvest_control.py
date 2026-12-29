"""Chili harvest controller (MoveIt MoveGroup action client).

Waits at the scan pose for a ripe-chili cut point on /chili/harvest_target (the first
reachable one starts a cycle, no multi-frame check),
then runs one harvest cycle:

  open cutter + gripper -> pre-approach (8 cm back) -> cut pose -> grip -> cut
  -> open cutter -> retreat -> drop pose -> release -> close tools -> scan pose

Disabled at start for safety. Enable with:
  ros2 service call /chili/enable std_srvs/srv/SetBool "{data: true}"

Other services (used by the web console):
  /chili/stop         std_srvs/Trigger  cancel the current motion, disable harvesting
  /chili/go_scan      std_srvs/Trigger  move to the scan pose
  /chili/set_dry_run  std_srvs/SetBool  plan-only (true) or live (false); only when idle
Status for the console: /chili/controller_status (JSON String, 2 Hz)

With dry_run:=true every motion is planned (shown in RViz) but never executed,
so the real arm does not move.
"""
import csv
import json
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PointStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (Constraints, JointConstraint, OrientationConstraint,
                             PlanningScene, PlanningSceneComponents, PositionConstraint)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from chili_harvest.arm_ik import ArmIK

SUCCESS = 1  # moveit_msgs/MoveItErrorCodes.SUCCESS
CSV_HEADER = ['time', 'result', 'failed_step', 'x', 'y', 'z',
              'detect_to_start_s', 'cycle_s', 'dry_run']


def yaw_quat(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class HarvestControl(Node):
    def __init__(self):
        super().__init__('chili_harvest_control')
        p = self.declare_parameter
        p('arm_group', 'arm_group')
        p('gripper_group', 'gripper_group')
        p('cutter_group', 'cutter_group')
        p('base_frame', 'base_link')
        p('ee_link', 'tcp_link')
        p('arm_joints', ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5'])
        p('scan_joints', [0.0, 0.35, -0.55, -0.2, 0.0])   # SRDF "detect"
        p('drop_joints', [0.0, 0.0, 0.0, 0.0, 0.0])       # SRDF "rest"
        # Tool angles (rad) for the controlled joints; left side mimics right.
        p('gripper_joint', 'right_gripper_joint')
        p('cutter_joint', 'right_cutter_joint')
        p('gripper_open', 0.30)
        p('gripper_hold', 0.06)
        p('gripper_closed', 0.0)
        p('cutter_open', 0.69)
        p('cutter_closed', 0.0)
        # Geometry
        p('cutter_offset', [0.0, 0.0, 0.09])  # cutter cut-point minus TCP, tool frame (m)
        p('target_offset', [0.0, 0.0, 0.0])   # extra correction in base frame (m)
        p('approach_distance', 0.08)
        p('position_tolerance', 0.01)
        p('level_tolerance', 0.35)            # roll/pitch tolerance (rad) to keep cutter level
        p('min_reach', 0.15)
        p('max_reach', 0.60)
        p('min_z', -0.10)
        p('max_z', 0.60)
        # Behaviour
        p('settle_time', 2.0)
        p('fast_velocity', 0.3)
        p('slow_velocity', 0.1)
        p('planning_time', 5.0)
        p('planning_attempts', 10)
        # 'joint': our own level-tool IK -> joint goal (reliable on this 5-joint arm)
        # 'pose' : let MoveIt solve the pose itself (often fails: no IK samples)
        p('ik_mode', 'joint')
        p('dry_run', False)
        p('start_enabled', False)
        p('go_to_scan_on_start', True)
        p('log_dir', os.path.expanduser('~/chili_harvest_logs'))
        # MoveIt builds an obstacle map (octomap) from the camera point cloud. The chili,
        # its stem and the thread/plant are then "obstacles" right where the cutter must go,
        # so every approach is refused (MoveIt error 99999). True = let the arm ignore it.
        p('ignore_camera_obstacles', True)

        self.gp = lambda n: self.get_parameter(n).value
        self.enabled = bool(self.gp('start_enabled'))
        self.state = 'STARTING'
        self.first_seen = None
        self.ready_since = None
        self.steps, self.step_i = [], 0
        self.cycle = {}
        self.wait_timer = None
        self.run_id = 0
        self.goal_handle = None
        self.phases = []
        self.phase = 'scan'
        self.n_cycles = self.n_ok = 0
        self.last_cycle = None

        self.client = ActionClient(self, MoveGroup, 'move_action')
        self.cli_get_scene = self.create_client(GetPlanningScene, '/get_planning_scene')
        self.cli_apply_scene = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.create_subscription(PointStamped, '/chili/harvest_target', self.on_target, 10)
        self.pub_status = self.create_publisher(String, '/chili/harvest_status', 10)
        self.ik = None
        self.joint_pos = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/robot_description', self.on_urdf, latched)
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10)
        self.create_service(SetBool, '/chili/enable', self.on_enable)
        self.create_service(Trigger, '/chili/stop', self.on_stop)
        self.create_service(Trigger, '/chili/go_scan', self.on_go_scan)
        self.create_service(SetBool, '/chili/set_dry_run', self.on_set_dry_run)
        self.pub_ctl = self.create_publisher(String, '/chili/controller_status', 10)
        self.create_timer(0.5, self.publish_status)

        os.makedirs(self.gp('log_dir'), exist_ok=True)
        self.log_path = os.path.join(self.gp('log_dir'), 'cycles.csv')
        if not os.path.exists(self.log_path):
            with open(self.log_path, 'w', newline='') as f:
                csv.writer(f).writerow(CSV_HEADER)

        self.get_logger().info('Waiting for MoveIt move_action server...')
        while not self.client.wait_for_server(timeout_sec=2.0):
            self.get_logger().info('  ...still waiting (is MoveIt running?)')
        mode = 'DRY RUN (plan only)' if self.gp('dry_run') else 'LIVE (arm will move)'
        self.get_logger().info(f'Harvest controller online: {mode}. '
                               f"Enabled={self.enabled}")
        self.ignore_octomap()
        if self.gp('go_to_scan_on_start'):
            self.run_steps([('go to scan pose', 'joints', self.gp('scan_joints'),
                             self.gp('fast_velocity'))], on_done=self.at_scan)
        else:
            self.at_scan(True, None)

    # ------------------------------------------------------------ kinematics
    def on_urdf(self, msg):
        if self.ik is not None:
            return
        try:
            self.ik = ArmIK(msg.data, base=self.gp('base_frame'), tip=self.gp('ee_link'),
                            joints=list(self.gp('arm_joints'))[:4])
            self.get_logger().info('Arm model loaded: using level-tool IK for approach moves')
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'Could not build IK from robot_description: {e}')

    def on_joints(self, msg):
        self.joint_pos.update(zip(msg.name, msg.position))

    def solve_ik(self, xyz):
        names = list(self.gp('arm_joints'))[:4]
        seeds = [[self.joint_pos.get(n, 0.0) for n in names], list(self.gp('scan_joints'))[:4]]
        q = self.ik.solve(xyz, seeds=seeds, pos_tol=float(self.gp('position_tolerance')),
                          level_tol=float(self.gp('level_tolerance')))
        return None if q is None else q + [0.0]          # joint_5 (wrist roll) = 0

    # ------------------------------------------------------------ status
    def set_state(self, s):
        self.state = s
        self.pub_status.publish(String(data=s))
        self.get_logger().info(f'[STATE] {s}')

    def publish_status(self):
        busy = self.state not in ('IDLE', 'STOPPED', 'STARTING')
        self.pub_ctl.publish(String(data=json.dumps({
            'state': self.state, 'phase': self.phase if busy else
            ('stopped' if self.state == 'STOPPED' else 'scan'),
            'enabled': self.enabled, 'dry_run': bool(self.gp('dry_run')), 'busy': busy,
            'step': self.step_i + 1 if busy else 0, 'steps': len(self.steps) if busy else 0,
            'stable': 0, 'stable_needed': 1,
            'cycles': self.n_cycles, 'successes': self.n_ok, 'last': self.last_cycle})))

    def on_enable(self, req, res):
        self.enabled = bool(req.data)
        res.success, res.message = True, f'enabled={self.enabled}'
        self.get_logger().info(res.message)
        if self.enabled and self.state == 'STOPPED':
            self._go_scan()
        return res

    def on_stop(self, req, res):
        self.run_id += 1                    # callbacks of the old run are ignored
        self.enabled = False
        if self.wait_timer is not None:
            self.wait_timer.cancel()
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            self.goal_handle = None
        self.steps, self.step_i = [], 0
        self.set_state('STOPPED')
        res.success, res.message = True, 'Arm stopped and harvesting disabled'
        self.get_logger().warn(res.message)
        return res

    def on_go_scan(self, req, res):
        if self.state not in ('IDLE', 'STOPPED'):
            res.success, res.message = False, f'Busy ({self.state}); stop the arm first'
            return res
        self._go_scan()
        res.success, res.message = True, 'Moving to scan pose'
        return res

    def _go_scan(self):
        self.run_steps([('go to scan pose', 'joints', self.gp('scan_joints'),
                         self.gp('fast_velocity'))], on_done=self.at_scan, phases=['return'])

    def on_set_dry_run(self, req, res):
        if self.state not in ('IDLE', 'STOPPED', 'STARTING'):
            res.success, res.message = False, f'Busy ({self.state}); wait or stop first'
            return res
        self.set_parameters([Parameter('dry_run', value=bool(req.data))])
        res.success = True
        res.message = 'Dry run: plans only' if req.data else 'Live: the arm will move'
        self.get_logger().warn(res.message)
        return res

    # ------------------------------------------------------------ planning scene
    OCTOMAP = '<octomap>'

    def ignore_octomap(self):
        """Allow the arm to touch the camera obstacle map (MoveIt's '<octomap>').
        Reads MoveIt's collision rules, adds '<octomap>: allowed', writes them back.
        Called at start-up and before every harvest (in case MoveIt was restarted)."""
        if not self.gp('ignore_camera_obstacles'):
            return
        if not (self.cli_get_scene.service_is_ready() and self.cli_apply_scene.service_is_ready()):
            self.get_logger().warn('MoveIt planning scene services not available; '
                                   'camera obstacles are not ignored', throttle_duration_sec=30.0)
            return
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        self.cli_get_scene.call_async(req).add_done_callback(self._got_scene)

    def _got_scene(self, fut):
        try:
            acm = fut.result().scene.allowed_collision_matrix
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'Could not read MoveIt collision rules: {e}')
            return
        if not acm.entry_names:
            self.get_logger().warn('MoveIt returned empty collision rules; not changing them')
            return
        names = list(acm.default_entry_names)
        vals = list(acm.default_entry_values)
        if self.OCTOMAP in names:
            if vals[names.index(self.OCTOMAP)]:
                return                                   # already ignored
            vals[names.index(self.OCTOMAP)] = True
        else:
            names.append(self.OCTOMAP)
            vals.append(True)
        acm.default_entry_names, acm.default_entry_values = names, vals
        req = ApplyPlanningScene.Request()
        req.scene = PlanningScene(is_diff=True, allowed_collision_matrix=acm)
        self.cli_apply_scene.call_async(req).add_done_callback(
            lambda f: self.get_logger().info(
                'Camera obstacle map (octomap) ignored for arm planning'
                if (f.result() is not None and f.result().success)
                else 'Could not change MoveIt collision rules'))

    def at_scan(self, ok, failed):
        self.phase = 'scan'
        self.ready_since = time.time()
        self.first_seen = None
        self.set_state('IDLE')

    # ------------------------------------------------------------ targets
    def on_target(self, msg):
        if self.state != 'IDLE' or not self.enabled:
            return
        if time.time() - self.ready_since < self.gp('settle_time'):
            return
        if msg.header.frame_id != self.gp('base_frame'):
            self.get_logger().warn(f'Target in {msg.header.frame_id}, expected base frame',
                                   throttle_duration_sec=5.0)
            return
        pt = np.array([msg.point.x, msg.point.y, msg.point.z])
        if not self.reachable(pt):
            return
        self.first_seen = time.time()
        self.start_cycle(pt)            # first reachable cut point starts the harvest

    def reachable(self, pt):
        r = math.hypot(pt[0], pt[1])
        ok = (self.gp('min_reach') <= r <= self.gp('max_reach')
              and self.gp('min_z') <= pt[2] <= self.gp('max_z'))
        if not ok:
            self.get_logger().info(f'Target {np.round(pt, 3)} out of reach, ignored',
                                   throttle_duration_sec=3.0)
        return ok

    # ------------------------------------------------------------ cycle
    def start_cycle(self, cut):
        cut = cut + np.array(self.gp('target_offset'))
        yaw = math.atan2(cut[1], cut[0])
        R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                      [math.sin(yaw), math.cos(yaw), 0.0],
                      [0.0, 0.0, 1.0]])
        tcp_goal = cut - R @ np.array(self.gp('cutter_offset'))
        pre = tcp_goal - R @ np.array([self.gp('approach_distance'), 0.0, 0.0])

        self.ignore_octomap()
        self.cycle = {'t0': time.time(), 'cut': cut,
                      'detect_to_start': time.time() - (self.first_seen or time.time())}
        self.get_logger().info(
            f'\n>>> HARVEST CYCLE  cut point (base) = {np.round(cut, 3)} m'
            f'\n    TCP goal = {np.round(tcp_goal, 3)}, pre-approach = {np.round(pre, 3)}'
            f'\n    yaw = {math.degrees(yaw):.1f} deg')
        fast, slow = self.gp('fast_velocity'), self.gp('slow_velocity')
        g, c = self.gp('gripper_joint'), self.gp('cutter_joint')
        self.run_steps([
            ('open cutter', 'tool', 'cutter_group', c, self.gp('cutter_open')),
            ('open gripper', 'tool', 'gripper_group', g, self.gp('gripper_open')),
            ('move to pre-approach', 'pose', pre, yaw, fast),
            ('move to cut pose', 'pose', tcp_goal, yaw, slow),
            ('grip chili', 'tool', 'gripper_group', g, self.gp('gripper_hold')),
            ('wait', 'wait', 0.5),
            ('CUT', 'tool', 'cutter_group', c, self.gp('cutter_closed')),
            ('wait', 'wait', 0.5),
            ('open cutter', 'tool', 'cutter_group', c, self.gp('cutter_open')),
            ('retreat', 'pose', pre, yaw, slow),
            ('move to drop pose', 'joints', self.gp('drop_joints'), fast),
            ('release chili', 'tool', 'gripper_group', g, self.gp('gripper_open')),
            ('wait', 'wait', 0.5),
            ('close gripper', 'tool', 'gripper_group', g, self.gp('gripper_closed')),
            ('close cutter', 'tool', 'cutter_group', c, self.gp('cutter_closed')),
            ('back to scan pose', 'joints', self.gp('scan_joints'), fast),
        ], on_done=self.end_cycle,
            phases=['approach'] * 4 + ['grip'] * 2 + ['cut'] * 3 + ['release'] * 4
            + ['return'] * 3)

    def end_cycle(self, ok, failed):
        dt = time.time() - self.cycle.get('t0', time.time())
        cut = self.cycle.get('cut', [float('nan')] * 3)
        new_file = not os.path.exists(self.log_path) or os.path.getsize(self.log_path) == 0
        with open(self.log_path, 'a', newline='') as f:
            if new_file:        # file was cleared while running: write the header again
                csv.writer(f).writerow(CSV_HEADER)
            csv.writer(f).writerow([time.strftime('%Y-%m-%d %H:%M:%S'),
                                    'success' if ok else 'failed', failed or '',
                                    *[round(float(v), 4) for v in cut],
                                    round(self.cycle.get('detect_to_start', 0.0), 2),
                                    round(dt, 1), self.gp('dry_run')])
        self.n_cycles += 1
        self.n_ok += int(ok)
        self.last_cycle = {'time': time.strftime('%H:%M:%S'), 'ok': ok, 'failed': failed or '',
                           'cut': [round(float(v), 3) for v in cut], 'seconds': round(dt, 1)}
        if ok:
            self.get_logger().info(f'[DONE] Cycle complete in {dt:.1f} s')
            self.at_scan(True, None)
        else:
            self.get_logger().error(f'[FAILED] at step "{failed}". Returning to scan pose.')
            self.run_steps([('open gripper', 'tool', 'gripper_group',
                             self.gp('gripper_joint'), self.gp('gripper_open')),
                            ('back to scan pose', 'joints', self.gp('scan_joints'),
                             self.gp('fast_velocity'))],
                           on_done=self.at_scan, phases=['release', 'return'])

    # ------------------------------------------------------------ step runner
    def run_steps(self, steps, on_done, phases=None):
        self.run_id += 1
        self.steps, self.step_i, self.on_done = steps, 0, on_done
        self.phases = phases or []
        self.next_step()

    def next_step(self):
        if self.step_i >= len(self.steps):
            return self.on_done(True, None)
        step = self.steps[self.step_i]
        name, kind = step[0], step[1]
        if self.step_i < len(self.phases):
            self.phase = self.phases[self.step_i]
        self.set_state(name.upper())
        rid = self.run_id
        if kind == 'wait':
            self.wait_timer = self.create_timer(step[2], lambda: self._wait_done(rid))
            return
        goal = MoveGroup.Goal()
        req = goal.request
        req.num_planning_attempts = int(self.gp('planning_attempts'))
        req.allowed_planning_time = float(self.gp('planning_time'))
        goal.planning_options.plan_only = bool(self.gp('dry_run'))
        cons = Constraints()
        if kind == 'tool':
            _, _, group, joint, value = step
            req.group_name = self.gp(group)
            req.max_velocity_scaling_factor = 1.0
            cons.joint_constraints.append(self.jc(joint, value, 0.01))
        elif kind == 'joints':
            _, _, values, vel = step
            req.group_name = self.gp('arm_group')
            req.max_velocity_scaling_factor = float(vel)
            req.max_acceleration_scaling_factor = float(vel)
            for j, v in zip(self.gp('arm_joints'), values):
                cons.joint_constraints.append(self.jc(j, v, 0.02))
        elif kind == 'pose':
            _, _, xyz, yaw, vel = step
            req.group_name = self.gp('arm_group')
            req.max_velocity_scaling_factor = float(vel)
            req.max_acceleration_scaling_factor = float(vel)
            if self.gp('ik_mode') == 'joint' and self.ik is not None:
                q = self.solve_ik(xyz)
                if q is None:
                    return self.on_done(False, f'{name} (point {np.round(xyz, 3).tolist()} '
                                               'cannot be reached with the tool level)')
                self.get_logger().info(f'  IK: {[round(v, 3) for v in q]}')
                for j, v in zip(self.gp('arm_joints'), q):
                    cons.joint_constraints.append(self.jc(j, v, 0.01))
            else:
                if self.gp('ik_mode') == 'joint':
                    self.get_logger().warn('No arm model yet (robot_description); '
                                           'falling back to MoveIt pose goal')
                cons.position_constraints.append(self.pc(xyz, yaw))
                cons.orientation_constraints.append(self.oc(yaw))
        req.goal_constraints.append(cons)
        self.client.send_goal_async(goal).add_done_callback(lambda f: self._accepted(f, rid))

    def _wait_done(self, rid):
        timer, self.wait_timer = self.wait_timer, None
        if timer is not None:
            timer.cancel()
            self.destroy_timer(timer)
        if rid != self.run_id:
            return
        self.step_i += 1
        self.next_step()

    def _accepted(self, fut, rid):
        gh = fut.result()
        if rid != self.run_id:              # stopped meanwhile
            if gh.accepted:
                gh.cancel_goal_async()
            return
        if not gh.accepted:
            return self.on_done(False, self.steps[self.step_i][0] + ' (goal rejected)')
        self.goal_handle = gh
        gh.get_result_async().add_done_callback(lambda f: self._finished(f, rid))

    def _finished(self, fut, rid):
        if rid != self.run_id:
            return
        self.goal_handle = None
        code = fut.result().result.error_code.val
        if code != SUCCESS:
            name = self.steps[self.step_i][0]
            return self.on_done(False, f'{name} (MoveIt error {code})')
        self.step_i += 1
        self.next_step()

    # ------------------------------------------------------------ constraints
    @staticmethod
    def jc(name, pos, tol):
        return JointConstraint(joint_name=name, position=float(pos), tolerance_above=tol,
                               tolerance_below=tol, weight=1.0)

    def pc(self, xyz, yaw):
        c = PositionConstraint()
        c.header.frame_id = self.gp('base_frame')
        c.link_name = self.gp('ee_link')
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE,
                                dimensions=[float(self.gp('position_tolerance'))])
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = [float(v) for v in xyz]
        pose.orientation.w = 1.0
        c.constraint_region.primitives.append(sphere)
        c.constraint_region.primitive_poses.append(pose)
        c.weight = 1.0
        return c

    def oc(self, yaw):
        # Keep the tool level (cutter blades horizontal, cutting a hanging stem).
        # Yaw is left free: joint_1 sets it, and tcp_joint is virtual.
        c = OrientationConstraint()
        c.header.frame_id = self.gp('base_frame')
        c.link_name = self.gp('ee_link')
        q = yaw_quat(yaw)
        c.orientation.x, c.orientation.y, c.orientation.z, c.orientation.w = q
        tol = float(self.gp('level_tolerance'))
        c.absolute_x_axis_tolerance = tol
        c.absolute_y_axis_tolerance = tol
        c.absolute_z_axis_tolerance = math.pi
        c.weight = 1.0
        return c


def main(args=None):
    rclpy.init(args=args)
    node = HarvestControl()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
