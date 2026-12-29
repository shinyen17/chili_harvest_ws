"""Inverse kinematics for the cocoabot arm with the tool kept level.

MoveIt's default KDL solver often fails on this 5-joint arm when the goal is a
position plus a "keep level" orientation ("Unable to sample any valid states for
goal tree"). Here we solve it directly from the URDF: find joint_1..joint_4
(joint_5 = 0, tcp_joint = 0) so that tcp_link reaches the point with its z-axis
pointing up. The controller then sends MoveIt a joint-space goal, which plans
reliably. No ROS imports, so it can be tested on any PC.
"""
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(ax, t):
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


class ArmIK:
    def __init__(self, urdf_xml, base='base_link', tip='tcp_link',
                 joints=('joint_1', 'joint_2', 'joint_3', 'joint_4')):
        root = ET.fromstring(urdf_xml)
        by_child = {}
        for j in root.findall('joint'):
            o, a, lim = j.find('origin'), j.find('axis'), j.find('limit')
            by_child[j.find('child').get('link')] = {
                'name': j.get('name'), 'parent': j.find('parent').get('link'),
                'type': j.get('type'),
                'xyz': np.array([float(v) for v in (o.get('xyz', '0 0 0') if o is not None else '0 0 0').split()]),
                'rpy': np.array([float(v) for v in (o.get('rpy', '0 0 0') if o is not None else '0 0 0').split()]),
                'axis': np.array([float(v) for v in (a.get('xyz') if a is not None else '1 0 0').split()]),
                'lim': (float(lim.get('lower', -np.pi)), float(lim.get('upper', np.pi)))
                if lim is not None else (-np.pi, np.pi),
            }
        chain, link = [], tip
        while link != base:
            if link not in by_child:
                raise ValueError(f'No joint chain from {base} to {tip} in the URDF')
            chain.append(by_child[link])
            link = by_child[link]['parent']
        self.chain = chain[::-1]
        for j in self.chain:
            n = np.linalg.norm(j['axis'])
            j['axis'] = j['axis'] / n if n > 0 else j['axis']
        self.joints = list(joints)
        self.limits = np.array([next(j['lim'] for j in self.chain if j['name'] == n)
                                for n in self.joints])

    def fk(self, q):
        """q: values for self.joints (others 0). Returns 4x4 pose of the tip."""
        vals = dict(zip(self.joints, q))
        T = np.eye(4)
        for j in self.chain:
            A = np.eye(4)
            A[:3, :3] = _rpy(*j['rpy'])
            A[:3, 3] = j['xyz']
            T = T @ A
            if j['type'] in ('revolute', 'continuous'):
                R = np.eye(4)
                R[:3, :3] = _axis_angle(j['axis'], vals.get(j['name'], 0.0))
                T = T @ R
        return T

    def _residual(self, q, target, w_level):
        T = self.fk(q)
        return np.concatenate([T[:3, 3] - target, w_level * T[:2, 2]])  # z-axis x,y -> 0 = level

    def solve(self, target, seeds=(), pos_tol=0.005, level_tol=0.35, w_level=0.3,
              iters=80, restarts=12, rng_seed=0):
        """Returns joint values (list) or None if the point cannot be reached level."""
        target = np.asarray(target, float)
        lo, hi = self.limits[:, 0], self.limits[:, 1]
        rng = np.random.default_rng(rng_seed)
        starts = [np.clip(np.asarray(s, float), lo, hi) for s in seeds]
        starts += [rng.uniform(lo, hi) for _ in range(restarts)]
        ref = starts[0] if seeds else None      # prefer the answer nearest the arm's pose
        best, best_cost = None, np.inf
        n_seeds = len(seeds)
        for k, q in enumerate(starts):
            if k == n_seeds and best is not None:
                break                           # a seed already gave a good answer: done
            q = q.copy()
            lam = 1e-2
            for _ in range(iters):
                r = self._residual(q, target, w_level)
                Jm = np.zeros((len(r), len(q)))
                for i in range(len(q)):
                    dq = np.zeros(len(q))
                    dq[i] = 1e-5
                    Jm[:, i] = (self._residual(q + dq, target, w_level) - r) / 1e-5
                step = np.linalg.solve(Jm.T @ Jm + lam * np.eye(len(q)), -Jm.T @ r)
                q_new = np.clip(q + step, lo, hi)
                if np.linalg.norm(self._residual(q_new, target, w_level)) < np.linalg.norm(r):
                    q, lam = q_new, max(lam / 3, 1e-6)
                else:
                    lam *= 4
                if np.linalg.norm(step) < 1e-7:
                    break
            T = self.fk(q)
            pos_err = np.linalg.norm(T[:3, 3] - target)
            tilt = np.arccos(np.clip(T[2, 2], -1, 1))
            if pos_err <= pos_tol and tilt <= level_tol:
                cost = np.linalg.norm(q - ref) if ref is not None else pos_err
                if cost < best_cost:
                    best, best_cost = q, cost
        return None if best is None else [float(v) for v in best]
