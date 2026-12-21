"""Confirmation protocol for the opt-in kinematic dialogue runner."""
import json
import math
import secrets
import socket
import time
import numpy as np
from IK_controller.episode_geometry import book_episode_target, privileged_thickness
from IK_controller.motion_planning import continuous_ik, interpolate_joint_path, rank_paths


class Stopped(Exception):
    """No further motion. A new attempt needs a new gate and an explicit approval."""


class Channel:
    """Private socketpair between the controller and its own simulator. No network port."""
    def __init__(self, sock):
        self.sock = sock
        self.stream = sock.makefile("rb")

    def send(self, event):
        self.sock.sendall((json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n").encode())

    def receive(self):
        line = self.stream.readline(16384)
        if not line:
            return None
        if not line.endswith(b"\n"):
            raise Stopped("对话帧不完整")
        msg = json.loads(line)
        if not isinstance(msg, dict):
            raise Stopped("对话消息格式不正确")
        return msg

    def close(self):
        self.stream.close()
        self.sock.close()

    @classmethod
    def inherited(cls, fd):
        return cls(socket.socket(fileno=fd))

    def wait(self, state):
        ticket = secrets.token_hex(16)
        self.send(dict(state, event="at_aim", ticket=ticket))
        reply = self.receive()
        if (not reply or reply.get("ticket") != ticket or reply.get("target_id") != state["target_id"]
                or reply.get("op") not in ("confirm_grasp", "adjust_target", "reset", "reselect")):
            raise Stopped("连接断开或确认目标已失效，未授权插入")
        return reply


def adjacent(current, selected, paused):
    if not selected or not selected.get("graspable", True) or selected["name"] in paused:
        raise Stopped("目标不可用")
    if (selected["kind"] != "book" or selected["bookshelf"] != current["bookshelf"]
            or selected["shelf"] != current["shelf"] or abs(selected["row_index"] - current["row_index"]) != 1):
        raise Stopped("微调只允许切换至同一层的相邻书本")


def shift_path(kin, collision, start, selected, previous, *, angular_step, lift_step, self_min, env_min):
    """Preflight the entire sideways move AND insertion. Execute only the move before approval."""
    goal = book_episode_target(selected, insertion_depth=previous["insertion_depth"])
    goal["thickness_measurement"] = privileged_thickness(selected)
    goal["present_height_tolerance_m"] = previous["present_height_tolerance_m"]
    # Retain the current wrist branch while translating along the shelf.
    start_pose = kin.pose(start[:7])
    rotation = previous["contact_rotation"]
    if rotation[:,2] @ goal["approach"] < .999:
        raise ValueError("斜向插入需要重新搜索接近姿态")
    goal["contact_rotation"] = rotation.copy()
    goal["rotation"] = rotation.copy()
    goal["aim_rotation"] = rotation.copy()
    start_xyz = start_pose[:3,3]
    deadline = time.monotonic() + 12.
    for clearance in (.012,.035,.060):
        path = [np.asarray(start)[None]]
        anchor = goal["aim_base"]
        try:
            for insert in (False,True):
                for t in np.linspace(.1,1.,10):
                    prior = path[-1][-1]
                    if insert:
                        p = anchor + t*(goal["contact_base"]-anchor)
                        gap = goal["preclose_finger_position"]
                    else:
                        p = start_xyz + t*(anchor-start_xyz) + 4*t*(1-t)*clearance*goal["opening_normal"]
                        gap = start[7] + t*(goal["preclose_finger_position"] - start[7])
                    q = continuous_ik(kin, prior[:7], p, rotation, .0005, math.radians(.15), deadline=deadline)
                    seg = interpolate_joint_path(kin,prior,np.r_[q,gap],1,angular_step,lift_step)
                    path.append(seg[1:])
                if not insert:
                    split = sum(len(piece) for piece in path)-1
        except (StopIteration, ValueError):
            continue
        whole = np.concatenate(path)
        poses = kin.poses(whole[:,:7])
        motion = rank_paths(kin, [whole], angular_step, lift_step)[0]
        if not motion["joint_limits_valid"] or not motion["control_step_valid"]:
            continue
        if (np.min(poses[:,:,2][:,:3] @ goal["approach"]) < .995
                or np.min(np.abs(poses[:,:3,1] @ rotation[:,1])) < .995):
            continue
        # Stay on the aisle side of the aim plane (5 mm nominal tip gap).
        if np.min((poses[:split+1,:3,3]-anchor) @ goal["opening_normal"]) < -.003:
            continue
        sc, ec = collision.clearance_components(whole[:split+1])
        si, ei = collision.clearance_components(whole[split:], selected["name"])
        if min(sc.min(), si.min()) < self_min or min(ec.min(), ei.min()) < env_min:
            continue
        goal["planned_insert_path"] = whole[split:].copy()
        stats = dict(frames=split, min_self_m=float(sc.min()), min_environment_m=float(ec.min()),
                     retreat_m=clearance, insertion_preview_frames=len(whole)-split-1)
        return goal, whole[:split+1], stats
    raise ValueError("相邻书本没有可直接平移的路径")
