#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g2_vr_teleop_collector_v2_lower_manual.py

智元 G2 / G02 VR 遥操作标准化数据采集脚本：下排4槽位人工确认版。

设计目标：
1. 只记录，不主动控制机器人，避免与 VR 遥操作控制源打架。
2. 同步记录 head / left wrist / right wrist 视频，左右末端位姿、夹爪、22关节。
3. 保存 frames.jsonl、npy、video_index.json、quality_report.json、meta.json。
4. 训练动作标签 delta_actions.npy 由连续末端轨迹后处理得到。

建议：先用 --hz 10 --img_w 320 --img_h 240 测试 1 条 10~20 秒 episode。
"""

import os
import sys
import time
import json
import signal
import argparse
import datetime
import threading
import select
import termios
from typing import Optional, Dict, List, Any, Tuple

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False
    print("⚠️ OpenCV 未安装，无法保存视频。建议安装 opencv-python。")

import agibot_gdk

SCRIPT_VERSION = "g2_vr_teleop_collector_v2_lower_manual"

CAMERAS = [
    ("head_color",  agibot_gdk.CameraType.kHeadColor,      "头部彩色"),
    ("hand_left",   agibot_gdk.CameraType.kHandLeftColor,   "左腕彩色"),
    ("hand_right",  agibot_gdk.CameraType.kHandRightColor,  "右腕彩色"),
]

LEFT_EE_FRAME = "arm_l_end_link"
RIGHT_EE_FRAME = "arm_r_end_link"

JOINT_NAMES = [
    "idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3",
    "idx04_body_joint4", "idx05_body_joint5",
    "idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3",
    "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
    "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
    "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3",
    "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
]


def now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def atomic_write_json(path: str, obj: Any):
    ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.array([0, 0, 0, 1], dtype=np.float64)
    return q / n


def quat_delta_vector(q0, q1):
    q0 = normalize_quat(q0)
    q1 = normalize_quat(q1)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    return (q1[:3] - q0[:3]).astype(np.float32)


def pose_delta(p0, p1):
    p0 = np.asarray(p0, dtype=np.float32)
    p1 = np.asarray(p1, dtype=np.float32)
    dpos = p1[:3] - p0[:3]
    dq = quat_delta_vector(p0[3:7], p1[3:7])
    return np.concatenate([dpos, dq]).astype(np.float32)


def get_end_pose(tf, frame: str) -> np.ndarray:
    t = tf.get_tf_from_base_link(frame)
    q = normalize_quat([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
    return np.array([
        t.translation.x, t.translation.y, t.translation.z,
        q[0], q[1], q[2], q[3]
    ], dtype=np.float32)


def get_gripper(robot, side: str) -> float:
    try:
        es = robot.get_end_state()
        key = "left_end_state" if side == "left" else "right_end_state"
        states = es.get(key, {}).get("end_states", [])
        if states:
            return float(states[0].get("position", 0.0))
    except Exception:
        pass
    return 0.0


def get_joint_positions(robot) -> np.ndarray:
    try:
        js = robot.get_joint_states()
        states = js.get("states", [])
        vals = []
        for s in states[:22]:
            if "motor_position" in s:
                vals.append(float(s["motor_position"]))
            elif "position" in s:
                vals.append(float(s["position"]))
            else:
                vals.append(0.0)
        if len(vals) < 22:
            vals += [0.0] * (22 - len(vals))
        return np.asarray(vals[:22], dtype=np.float32)
    except Exception:
        return np.zeros(22, dtype=np.float32)


def decode_gdk_image(img_msg, img_w: int, img_h: int) -> Optional[np.ndarray]:
    if img_msg is None:
        return None
    try:
        data = np.asarray(img_msg.data, dtype=np.uint8)
        h, w = int(img_msg.height), int(img_msg.width)
        image = None
        if h > 0 and w > 0 and data.size == h * w * 3:
            image = data.reshape((h, w, 3)).copy()
        elif HAS_CV2:
            decoded = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if decoded is not None:
                image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        if image is None:
            return None
        if HAS_CV2 and (image.shape[1] != img_w or image.shape[0] != img_h):
            image = cv2.resize(image, (img_w, img_h), interpolation=cv2.INTER_AREA)
        return image.astype(np.uint8)
    except Exception:
        return None


def get_image(camera, cam_type, img_w, img_h, timeout_ms=200.0) -> Optional[np.ndarray]:
    try:
        try:
            msg = camera.get_latest_image(cam_type, float(timeout_ms))
        except TypeError:
            msg = camera.get_latest_image(cam_type)
        return decode_gdk_image(msg, img_w, img_h)
    except Exception:
        return None


_old_termios = None

def setup_terminal():
    global _old_termios
    fd = sys.stdin.fileno()
    _old_termios = termios.tcgetattr(fd)
    new = termios.tcgetattr(fd)
    new[3] = new[3] & ~(termios.ICANON | termios.ECHO)
    new[6][termios.VMIN] = 0
    new[6][termios.VTIME] = 0
    termios.tcsetattr(fd, termios.TCSANOW, new)


def restore_terminal():
    global _old_termios
    if _old_termios is not None:
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSANOW, _old_termios)


def getch_nonblocking() -> Optional[str]:
    try:
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1)
    except Exception:
        pass
    return None


class AsyncVideoWriter:
    def __init__(self, path: str, fps: float, size: Tuple[int, int], codec: str = "mp4v"):
        self.path = path
        self.fps = fps
        self.size = size
        self.codec = codec
        self.queue = []
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.closed = False
        self.thread = None
        self.writer = None
        self.count = 0
        self.drop_count = 0

    def start(self):
        if not HAS_CV2:
            return False
        ensure_dir(os.path.dirname(self.path))
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(self.path, fourcc, float(self.fps), self.size)
        if not self.writer or not self.writer.isOpened():
            print(f"  ⚠️ VideoWriter 打开失败: {self.path}")
            self.writer = None
            return False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return True

    def write_rgb(self, rgb: Optional[np.ndarray]):
        if self.closed or self.writer is None:
            return
        if rgb is None:
            frame = np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        else:
            if rgb.shape[1] != self.size[0] or rgb.shape[0] != self.size[1]:
                frame = cv2.resize(rgb, self.size, interpolation=cv2.INTER_AREA)
            else:
                frame = rgb
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        with self.lock:
            if len(self.queue) > 60:
                self.queue.pop(0)
                self.drop_count += 1
            self.queue.append(frame.copy())
            self.event.set()

    def _run(self):
        while not self.closed or self.queue:
            item = None
            with self.lock:
                if self.queue:
                    item = self.queue.pop(0)
                else:
                    self.event.clear()
            if item is None:
                self.event.wait(0.05)
                continue
            try:
                self.writer.write(item)
                self.count += 1
            except Exception:
                pass

    def close(self):
        self.closed = True
        self.event.set()
        if self.thread:
            self.thread.join(timeout=3)
        if self.writer:
            self.writer.release()


class G2VRTeleopCollector:
    def __init__(self, task: str, save_dir: str, hz: float = 10.0, img_w: int = 320, img_h: int = 240, video_codec: str = "mp4v", no_video: bool = False):
        self.task = task
        self.save_dir = os.path.abspath(save_dir)
        self.hz = float(hz)
        self.period = 1.0 / self.hz
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.video_codec = video_codec
        self.no_video = bool(no_video)
        self.running = True
        self.recording = False
        self.frames: List[Dict[str, Any]] = []
        self.lock = threading.Lock()
        self.record_thread = None
        self.episode_count = 0
        self.total_frames = 0
        self.active_arm_manual = "auto"
        self.label_next = "unknown"
        self.note_next = ""
        self._init_gdk()
        signal.signal(signal.SIGINT, lambda s, f: setattr(self, "running", False))

    def _init_gdk(self):
        print("[G2] 初始化 GDK...")
        agibot_gdk.gdk_init()
        time.sleep(0.8)
        self.robot = agibot_gdk.Robot()
        time.sleep(1.0)
        self.camera = agibot_gdk.Camera()
        time.sleep(2.0)
        self.tf = agibot_gdk.TF()
        time.sleep(1.0)
        print("  ✅ GDK / Robot / Camera / TF OK")
        self.available_cameras = []
        for key, cam_type, name in CAMERAS:
            ok = False
            for _ in range(3):
                img = get_image(self.camera, cam_type, self.img_w, self.img_h)
                if img is not None:
                    ok = True
                    self.available_cameras.append((key, cam_type, name))
                    print(f"  ✅ {name}: {img.shape[1]}x{img.shape[0]}")
                    break
                time.sleep(0.5)
            if not ok:
                print(f"  ⚠️ {name}: 暂不可用")
        try:
            lp = get_end_pose(self.tf, LEFT_EE_FRAME)
            rp = get_end_pose(self.tf, RIGHT_EE_FRAME)
            print(f"  ✅ 左末端: ({lp[0]:.3f},{lp[1]:.3f},{lp[2]:.3f})")
            print(f"  ✅ 右末端: ({rp[0]:.3f},{rp[1]:.3f},{rp[2]:.3f})")
        except Exception as e:
            print(f"  ⚠️ 末端读取失败: {e}")
        ensure_dir(self.save_dir)
        self.episode_count = len([d for d in os.listdir(self.save_dir) if d.startswith("episode_") and os.path.isdir(os.path.join(self.save_dir, d))])
        print(f"[G2] 初始化完成: episode_count={self.episode_count}, cameras={len(self.available_cameras)}")

    def _collect_one_frame(self, frame_idx: int) -> Dict[str, Any]:
        ts = time.time()
        mono = time.monotonic()
        left_pose = get_end_pose(self.tf, LEFT_EE_FRAME)
        right_pose = get_end_pose(self.tf, RIGHT_EE_FRAME)
        left_grip = float(get_gripper(self.robot, "left"))
        right_grip = float(get_gripper(self.robot, "right"))
        joints = get_joint_positions(self.robot)
        images = {}
        image_valid = {}
        for key, cam_type, _ in self.available_cameras:
            img = get_image(self.camera, cam_type, self.img_w, self.img_h)
            images[key] = img
            image_valid[key] = img is not None
        robot_state = np.concatenate([left_pose, np.array([left_grip], dtype=np.float32), right_pose, np.array([right_grip], dtype=np.float32), joints]).astype(np.float32)
        return {"frame_idx": int(frame_idx), "timestamp": float(ts), "monotonic": float(mono), "left_eef_pose": left_pose, "right_eef_pose": right_pose, "left_gripper": left_grip, "right_gripper": right_grip, "joint_positions": joints, "robot_state": robot_state, "images": images, "image_valid": image_valid}

    def _record_loop(self):
        print("  🔴 录制线程启动")
        next_t = time.monotonic()
        frame_idx = 0
        t0 = time.time()
        while self.recording and self.running:
            try:
                frame = self._collect_one_frame(frame_idx)
                with self.lock:
                    self.frames.append(frame)
                self.total_frames += 1
                frame_idx += 1
                if frame_idx % max(1, int(self.hz * 5)) == 0:
                    elapsed = time.time() - t0
                    hz = frame_idx / elapsed if elapsed > 0 else 0
                    lp = frame["left_eef_pose"]
                    rp = frame["right_eef_pose"]
                    print(f"\r  🔴 {frame_idx}帧 {elapsed:.1f}s {hz:.1f}Hz L=({lp[0]:.2f},{lp[1]:.2f},{lp[2]:.2f}) R=({rp[0]:.2f},{rp[1]:.2f},{rp[2]:.2f}) g=({frame['left_gripper']:.2f},{frame['right_gripper']:.2f})", end="", flush=True)
            except Exception as e:
                print(f"\n  ⚠️ 采帧失败: {e}")
            next_t += self.period
            wait = next_t - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            else:
                next_t = time.monotonic() + self.period
        print("\n  ⏹ 录制线程停止")

    def _infer_active_arm(self, left_poses, right_poses):
        n = len(left_poses)
        active = np.zeros((n,), dtype=np.int64)
        if self.active_arm_manual == "left":
            active[:] = 1
            return active
        if self.active_arm_manual == "right":
            active[:] = 2
            return active
        for i in range(n - 1):
            dl = float(np.linalg.norm(left_poses[i + 1, :3] - left_poses[i, :3]))
            dr = float(np.linalg.norm(right_poses[i + 1, :3] - right_poses[i, :3]))
            if dl > dr * 1.3 and dl > 1e-4:
                active[i] = 1
            elif dr > dl * 1.3 and dr > 1e-4:
                active[i] = 2
            else:
                active[i] = 0
        if n > 1:
            active[-1] = active[-2]
        return active

    def _build_delta_actions(self, left_poses, right_poses, left_grips, right_grips, active):
        n = len(left_poses)
        actions = np.zeros((n, 8), dtype=np.float32)
        for i in range(n - 1):
            arm = int(active[i])
            if arm == 2:
                d = pose_delta(right_poses[i], right_poses[i + 1])
                g = right_grips[i + 1]
            else:
                d = pose_delta(left_poses[i], left_poses[i + 1])
                g = left_grips[i + 1]
            actions[i, :6] = d
            actions[i, 6] = float(g)
            actions[i, 7] = float(arm)
        if n > 1:
            actions[-1] = actions[-2]
        return actions

    def _write_frames_jsonl(self, ep_dir: str, frames: List[Dict[str, Any]], active: np.ndarray):
        path = os.path.join(ep_dir, "frames.jsonl")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for i, fr in enumerate(frames):
                row = {"frame_idx": int(fr["frame_idx"]), "timestamp": round(float(fr["timestamp"]), 6), "monotonic": round(float(fr["monotonic"]), 6), "active_arm": int(active[i]), "active_arm_name": "left" if active[i] == 1 else ("right" if active[i] == 2 else "unknown"), "left_eef_pose": [float(x) for x in fr["left_eef_pose"]], "right_eef_pose": [float(x) for x in fr["right_eef_pose"]], "left_gripper": float(fr["left_gripper"]), "right_gripper": float(fr["right_gripper"]), "image_valid": {k: bool(v) for k, v in fr["image_valid"].items()}}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, path)

    def _save_videos(self, ep_dir: str, frames: List[Dict[str, Any]]):
        video_dir = os.path.join(ep_dir, "videos")
        ensure_dir(video_dir)
        video_index = {"fps": self.hz, "size": [self.img_w, self.img_h], "videos": {}, "frames": []}
        if self.no_video or not HAS_CV2:
            return video_index
        writers = {}
        for key, _, name in self.available_cameras:
            path = os.path.join(video_dir, f"{key}.mp4")
            writer = AsyncVideoWriter(path, fps=self.hz, size=(self.img_w, self.img_h), codec=self.video_codec)
            if writer.start():
                writers[key] = writer
                video_index["videos"][key] = {"path": os.path.relpath(path, ep_dir), "name": name, "frame_count": 0, "drop_count": 0}
        for fr in frames:
            for key, writer in writers.items():
                writer.write_rgb(fr["images"].get(key))
            video_index["frames"].append({"frame_idx": int(fr["frame_idx"]), "timestamp": round(float(fr["timestamp"]), 6), "image_valid": {k: bool(v) for k, v in fr["image_valid"].items()}})
        for key, writer in writers.items():
            writer.close()
            video_index["videos"][key]["frame_count"] = int(writer.count)
            video_index["videos"][key]["drop_count"] = int(writer.drop_count)
        atomic_write_json(os.path.join(ep_dir, "video_index.json"), video_index)
        return video_index

    def _quality_report(self, frames, arrays, active, video_index):
        n = len(frames)
        timestamps = arrays["timestamps"]
        dt = np.diff(timestamps) if n > 1 else np.array([])
        duration = float(timestamps[-1] - timestamps[0]) if n > 1 else 0.0
        actual_hz = float(n / duration) if duration > 0 else 0.0
        image_valid_rates = {}
        for key, _, _ in self.available_cameras:
            valid = [bool(fr["image_valid"].get(key, False)) for fr in frames]
            image_valid_rates[key] = float(np.mean(valid)) if valid else 0.0
        left_move = float(np.sum(np.linalg.norm(np.diff(arrays["left_eef_poses"][:, :3], axis=0), axis=1))) if n > 1 else 0.0
        right_move = float(np.sum(np.linalg.norm(np.diff(arrays["right_eef_poses"][:, :3], axis=0), axis=1))) if n > 1 else 0.0
        left_grip_range = float(arrays["left_grippers"].max() - arrays["left_grippers"].min()) if n else 0.0
        right_grip_range = float(arrays["right_grippers"].max() - arrays["right_grippers"].min()) if n else 0.0
        report = {"script_version": SCRIPT_VERSION, "num_steps": int(n), "duration_s": round(duration, 3), "target_hz": self.hz, "actual_hz": round(actual_hz, 3), "dt_mean": round(float(dt.mean()), 4) if dt.size else 0.0, "dt_max": round(float(dt.max()), 4) if dt.size else 0.0, "image_valid_rates": image_valid_rates, "left_move_distance_m": round(left_move, 4), "right_move_distance_m": round(right_move, 4), "left_gripper_range": round(left_grip_range, 4), "right_gripper_range": round(right_grip_range, 4), "active_counts": {"unknown": int(np.sum(active == 0)), "left": int(np.sum(active == 1)), "right": int(np.sum(active == 2))}, "video_frame_counts": {k: int(v.get("frame_count", 0)) for k, v in video_index.get("videos", {}).items()}, "warnings": []}
        if n < max(10, int(self.hz * 3)):
            report["warnings"].append("too_few_frames")
        if actual_hz < self.hz * 0.6:
            report["warnings"].append("low_actual_hz")
        for key, rate in image_valid_rates.items():
            if rate < 0.8:
                report["warnings"].append(f"low_image_valid_rate:{key}")
        if left_move < 0.02 and right_move < 0.02:
            report["warnings"].append("low_motion_distance")
        if left_grip_range < 0.01 and right_grip_range < 0.01:
            report["warnings"].append("no_gripper_change")
        return report

    def _save_episode(self) -> Optional[str]:
        with self.lock:
            frames = list(self.frames)
        if len(frames) < 5:
            print(f"\n  ⚠️ 帧数太少: {len(frames)}，丢弃")
            return None
        ep_idx = self.episode_count
        ts_name = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        ep_name = f"episode_{ep_idx:06d}_{ts_name}"
        ep_dir = os.path.join(self.save_dir, ep_name)
        ensure_dir(ep_dir)
        print(f"\n💾 保存 {ep_name}: {len(frames)} frames")
        left_poses = np.asarray([f["left_eef_pose"] for f in frames], dtype=np.float32)
        right_poses = np.asarray([f["right_eef_pose"] for f in frames], dtype=np.float32)
        left_grips = np.asarray([f["left_gripper"] for f in frames], dtype=np.float32)
        right_grips = np.asarray([f["right_gripper"] for f in frames], dtype=np.float32)
        joints = np.asarray([f["joint_positions"] for f in frames], dtype=np.float32)
        robot_states = np.asarray([f["robot_state"] for f in frames], dtype=np.float32)
        timestamps = np.asarray([f["timestamp"] for f in frames], dtype=np.float64)
        monotonic = np.asarray([f["monotonic"] for f in frames], dtype=np.float64)
        active = self._infer_active_arm(left_poses, right_poses)
        delta_actions = self._build_delta_actions(left_poses, right_poses, left_grips, right_grips, active)
        arrays = {"left_eef_poses": left_poses, "right_eef_poses": right_poses, "left_grippers": left_grips, "right_grippers": right_grips, "joint_positions": joints, "robot_state": robot_states, "timestamps": timestamps, "monotonic": monotonic, "active_arm": active.astype(np.int64), "delta_actions": delta_actions}
        for name, arr in arrays.items():
            np.save(os.path.join(ep_dir, f"{name}.npy"), arr)
        self._write_frames_jsonl(ep_dir, frames, active)
        video_index = self._save_videos(ep_dir, frames)
        meta = {"script_version": SCRIPT_VERSION, "task": self.task, "episode_name": ep_name, "episode_index": ep_idx, "created": now_iso(), "operator_label": self.label_next, "operator_note": self.note_next, "num_steps": len(frames), "target_hz": self.hz, "image_size": {"width": self.img_w, "height": self.img_h}, "cameras": [c[0] for c in self.available_cameras], "state_spec": {"type": "dual_arm_pose_gripper_joints", "dim": 38, "layout": "left_pose7,left_gripper1,right_pose7,right_gripper1,joints22"}, "action_spec": {"type": "active_arm_delta_pose_plus_gripper", "dim": 8, "layout": "dx,dy,dz,dqx,dqy,dqz,gripper_next,active_arm_id", "active_arm_id": {"unknown": 0, "left": 1, "right": 2}}, "notes": ["This script records actual robot trajectory under VR teleoperation.", "delta_actions.npy is derived from consecutive actual poses.", "For training, prefer filtering operator_label=success and active_arm != 0."]}
        atomic_write_json(os.path.join(ep_dir, "meta.json"), meta)
        report = self._quality_report(frames, arrays, active, video_index)
        report["slot_id"] = self.current_slot_id
        report["row"] = self.current_row
        report["preferred_arm"] = preferred_arm
        report["start_pose_deviation_m"] = round(float(start_pose_deviation_m), 4)
        if self.label_next != "success":
            report["warnings"].append("operator_label_not_success")
        atomic_write_json(os.path.join(ep_dir, "quality_report.json"), report)
        print(f"  ✅ 保存完成: {ep_dir}")
        print(f"  质量: actual_hz={report['actual_hz']} warnings={report['warnings']}")
        print(f"  运动: left={report['left_move_distance_m']}m right={report['right_move_distance_m']}m")
        print(f"  夹爪: left_range={report['left_gripper_range']} right_range={report['right_gripper_range']}")
        print(f"  active_counts={report['active_counts']}")
        self.episode_count += 1
        self.label_next = "unknown"
        self.note_next = ""
        self.start_snapshot = None
        return ep_dir


    def _slot_preferred_arm(self, slot_id=None):
        slot_id = slot_id or self.current_slot_id
        return LOWER_SLOT_BY_ID.get(slot_id, {}).get("preferred_arm", "auto")

    def _set_slot(self, slot_id: str):
        if slot_id not in LOWER_SLOT_BY_ID:
            print(f"\n⚠️ 未知 slot_id={slot_id}")
            return
        self.current_slot_id = slot_id
        self.current_row = "lower"
        pref = self._slot_preferred_arm(slot_id)
        self.active_arm_manual = pref
        print(f"\n🎯 当前采集槽位: {slot_id} ({LOWER_SLOT_BY_ID[slot_id]['description']}), 建议手={pref}")
        print("   请先用规则/VR把手放到该目标预抓取附近，夹爪打开，再按 s 开始录制。")

    def _episode_dirs(self):
        if not os.path.exists(self.save_dir):
            return []
        return sorted([
            os.path.join(self.save_dir, d)
            for d in os.listdir(self.save_dir)
            if d.startswith("episode_") and os.path.isdir(os.path.join(self.save_dir, d))
        ])

    def _slot_stats(self):
        stats = {sid: {"success": 0, "fail": 0, "unknown": 0, "total": 0} for sid in LOWER_SLOT_IDS}
        for ep in self._episode_dirs():
            meta_p = os.path.join(ep, "meta.json")
            if not os.path.exists(meta_p):
                continue
            try:
                meta = json.load(open(meta_p, "r", encoding="utf-8"))
                sid = meta.get("slot_id", "unknown")
                label = meta.get("operator_label", "unknown")
                if sid not in stats:
                    continue
                stats[sid]["total"] += 1
                if label not in stats[sid]:
                    label = "unknown"
                stats[sid][label] += 1
            except Exception:
                pass
        return stats

    def _print_plan_status(self):
        stats = self._slot_stats()
        print("\n📊 下排4槽位采集进度")
        for item in LOWER_SLOT_PLAN:
            sid = item["slot_id"]
            st = stats[sid]
            done = st["success"]
            target = self.target_success_per_slot
            mark = "✅" if done >= target else "⏳"
            print(f"  {mark} {sid:<8s} success={done}/{target} fail={st['fail']} unknown={st['unknown']} total={st['total']} arm={item['preferred_arm']} {item['description']}")

    def _suggest_next_slot(self):
        stats = self._slot_stats()
        for item in LOWER_SLOT_PLAN:
            sid = item["slot_id"]
            if stats[sid]["success"] < self.target_success_per_slot:
                return sid
        return LOWER_SLOT_IDS[-1]

    def print_menu(self):
        print(f"""
╔════════════════════════════════════════════════════════════════════╗
║ G2 VR Teleop Collector V2 Lower Manual                                         ║
╠════════════════════════════════════════════════════════════════════╣
║ 任务: {self.task[:54]:<54s} ║
║ 保存: {self.save_dir[:54]:<54s} ║
║ 频率: {self.hz}Hz | 图像: {self.img_w}x{self.img_h} | 相机: {len(self.available_cameras)}个                         ║
╠════════════════════════════════════════════════════════════════════╣
║ [s] 开始录制        [e] 保存 episode       [x] 丢弃               ║
║ [1] 标记成功        [2] 标记失败           [0] 标记未知           ║
║ [l] active=left     [r] active=right        [a] active=auto        ║
║ [z/x/c/v] 选择 lower_1~4 下排槽位                                ║
║ [p] 采集计划进度    [n] 建议下一个槽位     [t] 测试一帧           ║
║ [i] 状态信息        [q] 退出                                      ║
╚════════════════════════════════════════════════════════════════════╝
注意：本脚本默认不控制机器人，只记录 VR 遥操作过程。\n当前槽位: {self.current_slot_id} | 目标每槽 success={self.target_success_per_slot}\n""")

    def run(self):
        setup_terminal()
        self.print_menu()
        try:
            while self.running:
                key = getch_nonblocking()
                if key is None:
                    time.sleep(0.01)
                    continue
                k = key.lower()
                if k == "q":
                    if self.recording:
                        print("\n⚠️ 当前正在录制，请先 e 保存或 x 丢弃")
                    else:
                        break
                elif k == "s" and not self.recording:
                    print(f"\n🎯 准备录制 slot={self.current_slot_id}, label={self.label_next}, active_arm={self.active_arm_manual}")
                    print("   请确认：目标是当前slot、夹爪打开、手在预抓取位姿附近。")
                    self.start_snapshot = make_robot_snapshot(self.robot, self.tf)
                    with self.lock:
                        self.frames = []
                    self.recording = True
                    self.record_thread = threading.Thread(target=self._record_loop, daemon=True)
                    self.record_thread.start()
                    print(f"\n🔴 Episode {self.episode_count} 开始录制")
                elif k == "e" and self.recording:
                    self.recording = False
                    if self.record_thread:
                        self.record_thread.join(timeout=3)
                    self._save_episode()
                    self._print_plan_status()
                elif k == "x" and self.recording:
                    self.recording = False
                    if self.record_thread:
                        self.record_thread.join(timeout=3)
                    print(f"\n🗑 丢弃 episode，帧数={len(self.frames)}")
                    with self.lock:
                        self.frames = []
                elif k == "z" and not self.recording:
                    self._set_slot("lower_1")

                elif k == "x" and not self.recording:
                    self._set_slot("lower_2")

                elif k == "c" and not self.recording:
                    self._set_slot("lower_3")

                elif k == "v" and not self.recording:
                    self._set_slot("lower_4")

                elif k == "p":
                    self._print_plan_status()

                elif k == "n" and not self.recording:
                    sid = self._suggest_next_slot()
                    self._set_slot(sid)

                elif k == "1":
                    self.label_next = "success"
                    print("\n✅ 下一次保存标记 success")
                elif k == "2":
                    self.label_next = "fail"
                    print("\n❌ 下一次保存标记 fail")
                elif k == "0":
                    self.label_next = "unknown"
                    print("\n❔ 下一次保存标记 unknown")
                elif k == "l":
                    self.active_arm_manual = "left"
                    print("\n🖐 active_arm 手动设为 left")
                elif k == "r":
                    self.active_arm_manual = "right"
                    print("\n🖐 active_arm 手动设为 right")
                elif k == "a":
                    self.active_arm_manual = "auto"
                    print("\n🤖 active_arm 自动估计")
                elif k == "t" and not self.recording:
                    print("\n📷 测试一帧")
                    fr = self._collect_one_frame(0)
                    print("  left_pose:", np.round(fr["left_eef_pose"], 4))
                    print("  right_pose:", np.round(fr["right_eef_pose"], 4))
                    print("  gripper:", fr["left_gripper"], fr["right_gripper"])
                    print("  joint shape:", fr["joint_positions"].shape)
                    print("  images:", {k: (v.shape if v is not None else None) for k, v in fr["images"].items()})
                elif k == "i":
                    print(f"\n状态: episode_count={self.episode_count}, total_frames={self.total_frames}, recording={self.recording}")
                    print(f"active_arm_manual={self.active_arm_manual}, label_next={self.label_next}")
                    if self.recording:
                        with self.lock:
                            print(f"current_frames={len(self.frames)}")
        finally:
            self.recording = False
            self.running = False
            if self.record_thread and self.record_thread.is_alive():
                self.record_thread.join(timeout=3)
            restore_terminal()
            print(f"\n采集结束: episodes={self.episode_count}, total_frames={self.total_frames}")
            try:
                self.camera.close_camera()
            except Exception:
                pass
            try:
                agibot_gdk.gdk_release()
            except Exception:
                pass
            print("GDK 已释放")


def main():
    parser = argparse.ArgumentParser(description="G2 VR 遥操作标准化数据采集：下排4槽位人工确认版")
    parser.add_argument("--task", type=str, required=True, help="任务描述，例如 aluminum_profile_pick")
    parser.add_argument("--save_dir", type=str, default="/data/robot_test/vr_datasets/g2_vr_dataset")
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--img_w", type=int, default=320)
    parser.add_argument("--img_h", type=int, default=240)
    parser.add_argument("--video_codec", type=str, default="mp4v")
    parser.add_argument("--no_video", action="store_true", help="只保存数值和 frames.jsonl，不保存视频")
    parser.add_argument("--target_success_per_slot", type=int, default=1, help="下排每个slot目标成功条数，阶段0建议1，阶段1建议5")
    args = parser.parse_args()
    collector = G2VRTeleopCollector(task=args.task, save_dir=args.save_dir, hz=args.hz, img_w=args.img_w, img_h=args.img_h, video_codec=args.video_codec, no_video=args.no_video)
    collector.run()


if __name__ == "__main__":
    main()
def make_robot_snapshot(robot, tf) -> Dict[str, Any]:
    """采集 episode 开始/结束快照，方便后处理判断初始姿态是否干净。"""
    try:
        left_pose = get_end_pose(tf, LEFT_EE_FRAME)
    except Exception:
        left_pose = np.zeros(7, dtype=np.float32)
    try:
        right_pose = get_end_pose(tf, RIGHT_EE_FRAME)
    except Exception:
        right_pose = np.zeros(7, dtype=np.float32)
    try:
        joints = get_joint_positions(robot)
    except Exception:
        joints = np.zeros(22, dtype=np.float32)
    return {
        "timestamp": round(time.time(), 6),
        "left_eef_pose": [float(x) for x in left_pose],
        "right_eef_pose": [float(x) for x in right_pose],
        "left_gripper": float(get_gripper(robot, "left")),
        "right_gripper": float(get_gripper(robot, "right")),
        "joint_positions": [float(x) for x in joints],
    }


def pose_distance_xyz(a, b) -> float:
    try:
        return float(np.linalg.norm(np.asarray(a[:3], dtype=np.float32) - np.asarray(b[:3], dtype=np.float32)))
    except Exception:
        return 0.0

