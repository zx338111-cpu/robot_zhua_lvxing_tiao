#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
g2_pick_aluminum_profile_v4_13_stable_safe.py  —  G2机器人铝型条拣选（v4.13稳定动作 + v4.14上排逻辑 + 伺服失败保护）

基于 v3 修改：
  1. 保留 v3 的 YOLO识别、深度多次采样、上下排判断、左右手自动分配、提前视觉纠偏。
  2. 抓完铝型条后：
       - 严格直线上抬
       - 向后缩回
       - 第1点：直起腰，只控制腰部5关节到 UPRIGHT_BODY_POS
       - 第2点：只转腰，只控制腰部5关节到 TURN_WAIST_BODY_POS，手臂不动
       - 第3点：当前抓取手移动到对应 DROP_POSE_L/R 放料点
       - 松开夹爪
       - 手臂从箱子中上抬退出
       - 腰部转回第1点直腰姿态
       - 左右手回到抓取准备位
       - 进入下一轮识别抓取
  3. 重要：turn_waist_pose 采集文件里虽然有左右手 TF，但 V4 完全忽略，第二步只动腰。

用法：
  python3 g2_pick_aluminum_profile_v4_15.py              # 全自动
  python3 g2_pick_aluminum_profile_v4_15.py --max 4      # 最多抓4根
  python3 g2_pick_aluminum_profile_v4_15.py --confirm    # 单步确认
  python3 g2_pick_aluminum_profile_v4_15.py --arm left   # 强制左手
  python3 g2_pick_aluminum_profile_v4_15.py --arm right  # 强制右手
"""

import argparse
import math
import os
import sys
import atexit
import json
import shutil
import threading
import http.server
import socketserver
from functools import partial
from datetime import datetime
import time
import cv2
import numpy as np
import agibot_gdk



# ════════════════════════════════════════
#  v40 自动日志工具
# ════════════════════════════════════════

class _TeeStream:
    def __init__(self, *streams):
        self.streams = [s for s in streams if s is not None]

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


def setup_run_logging(log_dir=None, enabled=True):
    """
    把 stdout/stderr 同时写到终端和日志文件。
    日志路径默认 /data/robot_test/run_logs/v40_YYYYmmdd_HHMMSS.log
    """
    if not enabled:
        print("[日志] 自动保存已关闭")
        return None

    if log_dir is None:
        log_dir = "/data/robot_test/run_logs"

    try:
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(log_dir, f"{SCRIPT_VERSION}_{ts}.log")
        f = open(log_path, "w", encoding="utf-8", buffering=1)

        sys.stdout = _TeeStream(sys.__stdout__, f)
        sys.stderr = _TeeStream(sys.__stderr__, f)

        def _close_log():
            try:
                f.flush()
                f.close()
            except Exception:
                pass

        atexit.register(_close_log)
        print(f"[日志] 本次完整日志保存到: {log_path}")
        return log_path
    except Exception as e:
        print(f"[日志] 自动保存日志失败，继续只输出到终端: {e}")
        return None


# ════════════════════════════════════════
#  相机 / 视觉配置
# ════════════════════════════════════════

COLOR_CAM   = agibot_gdk.CameraType.kHeadColor
DEPTH_CAM   = agibot_gdk.CameraType.kHeadDepth
CAM_TIMEOUT = 1000.0

CALIBRATION_OFFSET_L = [-0.1994,  0.0230, -0.2076]
CALIBRATION_OFFSET_R = [-0.2017, -0.0012, -0.1916]

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = os.path.join(SCRIPT_DIR, "weights", "aluminum_best.pt")
YOLO_CONFIDENCE = 0.50
YOLO_CLASS_NAME = "aluminum-profile"

# V4.14：今日临时提高识别率的增强检测配置
# 正常 YOLO 没框时，对料架区域做裁剪、放大、对比度增强、锐化后再跑 YOLO。
YOLO_ENHANCED_DETECT = True
YOLO_ENHANCED_CONF_TRIGGER = 0.35
YOLO_ENHANCED_MIN_AREA = 260
YOLO_ENHANCED_SCALE = 2.0

YOLO_ENHANCED_ROIS = [
    (0.04, 0.02, 0.96, 0.96, 1.5, "rack_all"),
    (0.10, 0.00, 0.90, 0.62, 2.0, "upper_half"),
    (0.10, 0.34, 0.90, 0.98, 2.0, "lower_half"),
    (0.00, 0.08, 0.58, 0.98, 2.0, "left_side"),
    (0.42, 0.08, 1.00, 0.98, 2.0, "right_side"),
]


# V4.14：最后两根经常因为角度/遮挡/画面边缘导致置信度变低。
# 正常检测先用 0.50；如果没找到，再进入低置信度宽范围复查。
YOLO_RETRY_CONFIDENCE = 0.30
YOLO_LAST_CHANCE_CONFIDENCE = 0.22

# 最小框面积降低一点，避免最后剩余铝型条在画面边缘时被当成挂钩跳过。
YOLO_MIN_AREA = 500

# 宽范围复查角度：覆盖更低头、更高抬、左右偏头。
# 第3个关节是你现场主要用来低头看的轴。
SCAN_HEADS_NORMAL = [
    [0.0, 0.0, 0.22],
    [0.0, 0.0, 0.34],
    [0.10, 0.0, 0.30],
    [-0.10, 0.0, 0.30],
]

SCAN_HEADS_WIDE = [
    [0.0, 0.0, 0.16],
    [0.0, 0.0, 0.22],
    [0.0, 0.0, 0.30],
    [0.0, 0.0, 0.38],
    [0.16, 0.0, 0.24],
    [-0.16, 0.0, 0.24],
    [0.16, 0.0, 0.34],
    [-0.16, 0.0, 0.34],
]

# V4.14：末尾/上排剩余铝型条在画面边缘时，框面积会变小。
# 原来 800 有时会把真实目标当成挂钩跳过，降到 650 提高召回。
YOLO_MIN_AREA = 500

# V4.14：复查角度下的远侧/上排目标，base_link X 可能略超过 0.90。
# 适当放宽到 1.00，但仍保留前方安全边界。
SAFE_X_MIN = 0.30
SAFE_X_MAX = 1.00
SAFE_Z_MIN = 0.50
SAFE_Z_MAX = 1.35

HEAD_DOWN    = [0.0, 0.0, 0.30]
HEAD_FORWARD = [0.0, 0.0, 0.0]

# v20：头部多角度复查。
# 当单一视角检测数量太少、找不到有效目标、或剩余目标靠边漏检时，触发小范围扫描。
# 注意：每个角度检测后立即在该角度下取深度/TF，不要转回头再算坐标。
ENABLE_HEAD_MULTI_SCAN = True
SCAN_TRIGGER_DET_COUNT = 1
SCAN_HEAD_POSES = [
    HEAD_DOWN,
    [0.0, 0.18, 0.30],   # 左/右扩大视角
    [0.0, -0.18, 0.30],
    [0.0, 0.28, 0.30],   # 边缘料兜底：更大偏转
    [0.0, -0.28, 0.30],
    [0.0, 0.00, 0.42],   # 稍微低头
    [0.0, 0.00, 0.18],   # 稍微抬头
]
SCAN_HEAD_WAIT = 0.45
# v74：严格清空确认等待，修复旧版 SCAN_WAIT 未定义导致空料确认异常。
SCAN_WAIT = 0.28
SCAN_MAX_EXTRA_TARGETS = 12
HEAD_VEL     = [0.2, 0.2, 0.2]


# ════════════════════════════════════════
#  关节 / 姿态配置
# ════════════════════════════════════════

BODY_JOINTS = [
    "idx01_body_joint1",
    "idx02_body_joint2",
    "idx03_body_joint3",
    "idx04_body_joint4",
    "idx05_body_joint5",
]

JOINTS_L = [
    "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
    "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
]

JOINTS_R = [
    "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3",
    "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
]

ZERO_L    = [1.9744, -0.4123, -1.4687, -2.0585,  0.5102, -0.34,   0.0441]
RETRACT_L = [2.2209, -1.2663, -2.0469, -2.0733,  1.1262, -0.2567, 0.0962]
ZERO_R    = [-2.35,  -1.4046,  2.1118, -2.0224, -1.2704, -0.2903, -0.259]
RETRACT_R = [-2.35,  -1.4046,  2.1118, -2.0224, -1.2704, -0.2903, -0.259]

# ── 下排抓取姿态（Z约0.77-0.80）──
LOWER_CFG = {
    "grasp_quat_l": [-0.5016, 0.5741, -0.4878, 0.4253],
    "grasp_quat_r": [ 0.4520, 0.5689,  0.5103, 0.4601],
}

# ── 上排抓取姿态（Z约1.20）──

# ── 上排抓取前的腰部直起位置 ──
UPPER_PICK_BODY_POS = [
    -0.1283285708560874,
    0.13313508064591817,
    0.11942329673322222,
    0.001054445020905179,
    -0.07697448652607806,
]
UPPER_CFG = {
    "grasp_quat_l": [-0.4964, 0.5025, -0.4809, 0.5193],
    "grasp_quat_r": [0.5065, 0.4800, 0.5343, 0.4771],
}

# ── 通用抓取参数 ──
GRASP_CFG = {
    "z_offset":      -0.02,
    "approach_back": -0.06,
    "x_offset":      -0.02,
    "y_offset_r":    -0.015,
    "grip_force":     1.0,
    "grip_wait":      0.8,
    "lift_height":    0.07,
    "retract_back":   0.20,
}

# ── V4 采集好的关键姿态 ──
# 第1点：放箱前直起腰，只控制腰部5关节。
# 注意：这不是“下一轮抓料待机点”，不要用新采集的抓料待机点覆盖这里。
UPRIGHT_BODY_POS = [
    -0.050012063394311856,
    0.11703082941754794,
    -0.3358093763830228,
    0.011503036591692863,
    0.11694753868221078,
]

# 新采集的“下一轮抓料待机点”。
# 放完箱子并从转腰姿态回正后，机器人最终回到这里，准备下一轮识别/抓取。
PICK_STANDBY_BODY_POS = [
    -0.6980164580596764,
    1.5707270786927334,
    -0.8725218920237588,
    0.0,
    0.0,
]

PICK_STANDBY_L_POS = [
    0.5402568045687729,
    0.2434976739539445,
    0.7789754328806178,
]
PICK_STANDBY_L_QUAT = [
    0.7071747174747064,
    -1.454415065481435e-06,
    0.707038838358535,
    -3.881758396267057e-06,
]

PICK_STANDBY_R_POS = [
    0.5402581339277402,
    -0.24349999926095348,
    0.7789772741892417,
]
PICK_STANDBY_R_QUAT = [
    0.7071734330668669,
    -1.4124855219437266e-08,
    0.7070401230230297,
    -1.4122233359805672e-08,
]

# 第2点：转腰，只控制腰部5关节，手臂不动
TURN_WAIST_BODY_POS = [
    -0.050012063394311856,
    0.2629276768555191,
    -0.016791828240074053,
    -0.4163140659810175,
    1.2283325907162694,
]

# 第3点：放料位置，只控制当前抓取手
DROP_POSE_L_POS = [
    0.1854622111181768,
    0.7607023690179684,
    1.1882798471190241,
]
DROP_POSE_L_QUAT = [
    -0.6952890954243283,
    0.08558811411051279,
    -0.17451573580166987,
    0.6919479795942959,
]

DROP_POSE_R_POS = [
    0.4467491942050697,
    0.7409840682570045,
    1.219440376212908,
]
DROP_POSE_R_QUAT = [
    -0.07714072739934222,
    0.6907706090705689,
    0.7189447560517699,
    0.0019265425603209314,
]

# V4.14：左手放料时，末端夹爪额外横向旋转 90 度。
# 只影响“左手去箱子放料”的末端姿态，不影响抓取、不影响右手。
#
# 上一版 local_x 会让夹爪竖起来，不符合需求。
# 这里默认使用 local_z：更像夹爪在水平面里横向转 90 度。
# 如果现场方向反了，把 LEFT_DROP_ROTATE_DEG 改成 -90.0。
# 如果轴仍不对，可改 LEFT_DROP_ROTATE_AXIS 为 "y" 或 "x" 现场试。
LEFT_DROP_ROTATE_90 = True
LEFT_DROP_ROTATE_DEG = 90.0
LEFT_DROP_ROTATE_AXIS = "z"   # "z"=横向旋转优先；可选 "x" / "y" / "z"

# v11：右手放料也像左手一样横过来放。
# 如果现场发现右手横向方向反了，把 RIGHT_DROP_ROTATE_DEG 改成 -90.0。
RIGHT_DROP_ROTATE_90 = True
RIGHT_DROP_ROTATE_DEG = 90.0
RIGHT_DROP_ROTATE_AXIS = "z"


# ════════════════════════════════════════
#  运行配置
# ════════════════════════════════════════

Y_THRESHOLD = 0.05

EE_L = "arm_l_end_link"
EE_R = "arm_r_end_link"

SERVO_HZ   = 50.0
SERVO_LIFE = 0.02

SAVE_DIR = "detect_output"
MAX_PICK_DEFAULT = 20

# V4.14：去箱子放料时，先比最终放料点额外抬高 5cm，再水平过去，避免碰箱子。
DROP_APPROACH_EXTRA_Z = 0.05

# V4.14：松夹后的斜向快速甩料参数。
# 斜向方向：X略往前、Z往下，Y保持基本不变。
SHAKE_SLANT_X = 0.035      # 斜甩时 X 方向偏移 3.5cm
SHAKE_SLANT_Z = -0.055     # 斜甩时 Z 方向向下 5.5cm
SHAKE_UP_Z = 0.015         # 回弹时 Z 上抬 0.5cm
SHAKE_FAST_DUR = 0.08      # v11：抖料更快，单段 0.08s      # 单段动作时长，越小频率越快；V4.14 提快

# v4.13-stable-safe：优先稳定，不再使用 v4.14 的激进提速。
FAST_MODE = False

# 放箱动作时长
DUR_DROP_HEIGHT_ALIGN = 0.45
DUR_DROP_HORIZONTAL = 0.72
DUR_DROP_VERTICAL = 0.32

# 放完返回动作时长
DUR_EXIT_BOX_UP = 0.45
DUR_RETURN_ARM = 0.70

# 腰部动作等待时间
WAIT_BODY_UPRIGHT = 0.78
WAIT_BODY_TURN = 0.86
WAIT_BODY_RETURN = 0.78
WAIT_BODY_STANDBY = 0.92

# 手臂关节回位等待
WAIT_JOINT_RETURN = 1.05

# V4.15：伺服失败硬拦截阈值。
# GDK 的 end_effector_pose_control 是连续插补控制，不能只发命令就默认到位。
# 到位误差超过阈值时，本轮直接中止：不闭爪、不放料、不计数。
MAX_ALIGN_ERR_CM = 8.0
# 上排横向对齐时只改 Y/Z，目标 Z 高，第一段常有 10~13cm 误差；
# 能动版 v4.13 会继续进入慢速接近并收敛，所以这里单独放宽上排首段容差。
MAX_UPPER_ALIGN_ERR_CM = 15.0
MAX_APPROACH_ERR_CM = 15.0
MAX_FINAL_ERR_CM = 5.0
MAX_RETRACT_ERR_CM = 8.0

# 保留变量但默认不再使用：v4.13 成功版横向对齐沿用当前 X。
ALIGN_SAFE_X_MIN = 0.48
ALIGN_SAFE_X_MAX = 0.58

MIN_LIFT_REAL_CM = 2.0

# 当前这台 G2 的 omnipicker 夹爪关节范围为 [-0.785, 0]。
# 当前现场测试：0.0 没有打开，负向接近 -0.78 才是打开方向；0.0 作为闭合端。
GRIPPER_OPEN_POS = -0.78
GRIPPER_CLOSE_POS = 0.0

# ════════════════════════════════════════
# v12 目标选择/可达性策略
# ════════════════════════════════════════
LOWER_MIN_CY_GOOD = 225
LOWER_MIN_CONF_GOOD = 0.75
LOWER_MIN_DEPTH_GOOD = 0.75
LOWER_MAX_DEPTH_GOOD = 1.08
LOWER_MAX_Z_GOOD = 0.90

HAND_Y_DEAD_ZONE = 0.12

# v18：中线目标抓取模式。
# 工业场景必须全清空，|Y| < HAND_Y_DEAD_ZONE 的目标不能直接跳过。
# 普通目标优先；没有普通目标时，中线目标先用优先手抓；
# 横向对齐失败后自动换另一只手试一次，两只手都不行才中止/报警。
CENTER_TARGET_MODE = True
CENTER_ALIGN_ERR_LIMIT_CM = 13.5
CENTER_RETRY_OTHER_ARM = True
CENTER_FAIL_STOP = False

# v22：上排清理模式。
# 当连续多轮没有有效下排时，认为下排已基本清空；
# 后续每轮不再先弯腰，而是直接直腰检测/抓取上排，减少腰部来回和视觉坐标漂移。
ENABLE_UPPER_ONLY_MODE = True
UPPER_ONLY_NO_LOWER_STREAK = 2
BODY_SPEED_FAST = 0.52
# v37：工业节拍速度分档。空手动作快，夹料动作稳。
BODY_SPEED_FAST_EMPTY = 0.56
BODY_SPEED_CARRY = 0.40
UPPER_ONLY_RECHECK_LOWER_EVERY = 2

# v23：扫描候选可信度过滤。
# 多角度扫描阶段必须按 base_link Z 分类上下排，不能用像素 cy。
SCAN_UPPER_DEPTH_MIN = 0.50
SCAN_UPPER_DEPTH_MAX = 0.95
SCAN_UPPER_X_MIN = 0.45
SCAN_UPPER_X_MAX = 0.82
SCAN_UPPER_Z_MIN = 1.05
SCAN_UPPER_Z_MAX = 1.35

SCAN_LOWER_DEPTH_MIN = 0.70
SCAN_LOWER_DEPTH_MAX = 1.12
SCAN_LOWER_X_MIN = 0.30
SCAN_LOWER_X_MAX = 1.00
SCAN_LOWER_Z_MIN = 0.50
SCAN_LOWER_Z_MAX = 1.02

# 上排中线目标主手横向对齐放宽，避免 13~16cm 就过早换另一只手。
CENTER_UPPER_ALIGN_ERR_LIMIT_CM = 16.0

# 上排右手最终 X 补偿限幅，防止异常 depth 把 X 补偿算成负数或过大。
UPPER_RIGHT_X_COMP_MIN = 0.085
UPPER_RIGHT_X_COMP_MAX = 0.140

# v29：抓后验证使用独立置信度阈值，避免 CONF_THRES 未定义。
VERIFY_CONF_THRES = 0.50

# v29：现场反馈左手上/下排抓点偏高，左手抓取Z整体下移3.5cm。
LEFT_GRASP_Z_DOWN_COMP = 0.035

# v30：进入上排清理模式前，必须弯腰确认下排为空，避免太早永久跳过下排。
ENABLE_LOWER_CONFIRM_BEFORE_UPPER_ONLY = True
LOWER_CONFIRM_SCAN_POSES = [
    HEAD_DOWN,
    [0.0, 0.16, 0.30],
    [0.0, -0.16, 0.30],
]
LOWER_CONFIRM_WAIT = 0.45

# v30：左手抓取Z分排补偿。上排下移减小到2.0cm；下排保留3.5cm。
UPPER_LEFT_GRASP_Z_DOWN_COMP = 0.020
LOWER_LEFT_GRASP_Z_DOWN_COMP = 0.035

# v30：上排左手不要只靠extra，给最终X补偿一个较温和的下限。
UPPER_LEFT_X_COMP_MIN = 0.050

# v31：右手抓取Z分排补偿。上排右手下移从6cm降到5cm，避免从料下方擦过；下排仍保持6cm。
UPPER_RIGHT_GRASP_Z_DOWN_COMP = 0.050
LOWER_RIGHT_GRASP_Z_DOWN_COMP = 0.040

# v35：右下角下排保守抓取模式。
# 日志证明 Y<-0.30 的最右侧下排，右手普通精确推进目标太前/太低，反复到不了。
# 保守模式不再强追目标点，而是在右手稳定可达区域闭爪尝试。
RIGHT_LOWER_CORNER_Y_TH = -0.30
RIGHT_LOWER_CORNER_Z_DOWN_COMP = 0.020
RIGHT_LOWER_CORNER_X_COMP = 0.000
RIGHT_LOWER_CORNER_FINAL_ERR_CM = 8.0
RIGHT_LOWER_CORNER_APPROACH_BACK = 0.075

# v36：最后阶段状态机保护。
# YOLO反复看到疑似料但深度失败，不能当作清空；应退出upper_only并报警/重试。
DEPTH_FAIL_SEEN_CONF_THRES = 0.50
DEPTH_FAIL_SEEN_MIN_AREA = 120
DEPTH_FAIL_SEEN_MAX_STREAK = 3

# v38/v39：工业状态机 + 增强深度采样 + 节拍提速。
# 目标：最后几根料不再因为中心深度打到背景/反光就无限空转。
ENHANCED_DEPTH_ENABLE = True
DEPTH_PATCH_RADII = [3, 5, 8]
DEPTH_MULTI_ATTEMPTS = 8
DEPTH_MIN_VALID_PIXELS = 3
UPPER_ONLY_MAX_NO_TRUST_STREAK = 2
GLOBAL_RECHECK_AFTER_UPPER_FAIL = True

# v39：工业节拍提速。伺服分段时长统一参数化，便于现场微调。
DUR_ALIGN_SERVO = 1.35
DUR_APPROACH_SERVO = 1.45
DUR_FINAL_SERVO = 1.45
DUR_RETRACT_SERVO = 1.05
RELEASE_SETTLE_WAIT = 0.16

# v39：多角度扫描早停。已有足够可信候选后不再扫满7个角度，提升节拍。
SCAN_EARLY_STOP_ENABLE = True
SCAN_EARLY_STOP_MIN_ANGLE = 3
SCAN_EARLY_STOP_MIN_SCORE = 102.0
SCAN_EARLY_STOP_MIN_CANDIDATES = 2

# v40：自动保存完整日志，方便工业现场复盘。
SCRIPT_VERSION = "v99f"
RUN_LOG_DIR_DEFAULT = "/data/robot_test/run_logs"

# v40：下排夹料后从低位去箱子，第一段不能太猛。
# 先做一次垂直预抬，再进入过箱高度，避免 40cm/0.5s 的大跨度甩料。
LOWER_DROP_PRELIFT_Z = 0.18
DUR_LOWER_DROP_PRELIFT = 0.45
DUR_DROP_HEIGHT_ALIGN_LOWER = 0.95

# v40：上排清理模式里，如果当前直腰画面明显是下排候选，立即复查下排，不再隔轮等待。
UPPER_ONLY_DIRECT_LOWER_CY = 200

# v40：清空模式。--clear-all 时，max 作为安全上限；真正结束应以连续空料确认为准。
CLEAR_EMPTY_CONFIRM_ROUNDS_DEFAULT = 2

# v42：工业安全边界与故障熔断。
JOINT_FAIL_ROUND_LIMIT = 2
BODY_FAIL_ROUND_LIMIT = 2
SAFE_Y_ABS_MAX_NORMAL = 0.55
SAFE_Y_ABS_MAX_HARD = 0.62

# v42：下排密集场景抓后验证容易误判；下排安全送箱后记为疑似成功。
COUNT_LOWER_SUSPECTED_SUCCESS = True

# v42：下排中线偏右目标给右手更符合实际横向可达；右手精确推进容差略放宽。
LOWER_CENTER_RIGHT_Y_TH = -0.05
LOWER_CENTER_RIGHT_FINAL_ERR_CM = 6.5

# v43：已处理目标冷却，避免 success/suspected_success 后重复抓同一区域。
DONE_PIXEL_RADIUS = 22
DONE_BASE_RADIUS = 0.035
DONE_SKIP_ROUNDS = 2

# v63：下排最后一根防卡死。
# probable_success 不能像 verified_success 一样强冷却；下排复查/确认阶段允许对软成功区域重新抓一次。
DONE_PROBABLE_SKIP_ROUNDS = 0
LOWER_DONE_REGRAB_ENABLE = True
LOWER_DONE_REGRAB_STATUSES = ("probable_success", "verified_success_with_neighbors", "suspected_success", "success_by_gripper")
LOWER_DONE_REGRAB_MIN_AGE_ROUNDS = 1
LOWER_DONE_REGRAB_COUNT_LIMIT_PER_ROUND = 2
LOWER_UNKNOWN_STREAK_REGRAB_ENABLE = True
LOWER_UNKNOWN_STREAK_LIMIT = 2

# v64：工业化库存地图 / 重复计数防呆 / 清空状态机。
INVENTORY_MAP_ENABLE = True
INVENTORY_SLOT_GRID_PX = 38
INVENTORY_SLOT_BASE_Y_GRID_M = 0.08
INVENTORY_REPEAT_WARN_COUNT = 2
INVENTORY_REPEAT_HARD_WARN_COUNT = 3
INVENTORY_PRINT_EACH_PICK = True
CLEAR_FINAL_STATE_ENABLE = True



# v45：done_targets 不能把相邻下排误判为已处理。
# 如果下排候选被冷却挡掉，但距离上一个已处理目标已经足够远，则允许本轮破例抓。
DONE_LOWER_OVERRIDE_PIXEL_RADIUS = 18
DONE_LOWER_OVERRIDE_BASE_RADIUS = 0.030
LOWER_DONE_BLOCKED_CONFIRM_ENABLE = True

# v46：严格清空确认 + 下排库存复查。
# done_targets 只用于避免重复抓，不能作为“物理清空”的依据。
STRICT_CLEAR_CONFIRM_ENABLE = True
CLEAR_RAW_DET_MAX_FOR_EMPTY = 0
CLEAR_DONE_VISIBLE_BLOCKS_EMPTY = True
CLEAR_DEPTH_UNCERTAIN_BLOCKS_EMPTY = True
MANUAL_CONFIRM_AFTER_UNCERTAIN_ROUNDS = 2

# 下排库存复查：进入上排前必须确认下排 truly empty。
LOWER_INVENTORY_SCAN_ENABLE = True
LOWER_INVENTORY_CONFIRM_BEFORE_UPPER = True
LOWER_INVENTORY_DEPTH_MIN = 0.70
LOWER_INVENTORY_DEPTH_MAX = 1.15
LOWER_INVENTORY_BASE_Z_MAX = 1.02
LOWER_INVENTORY_MIN_CONF = 0.50
LOWER_INVENTORY_POSES = [
    HEAD_DOWN,
    [0.0, 0.18, 0.32],
    [0.0, -0.18, 0.32],
    [0.0, 0.00, 0.42],
    [0.0, 0.00, 0.22],
]

# 下排视觉复查降频：下排 gripper-first，默认不做耗时视觉验证。
LOWER_VISUAL_VERIFY_ENABLE = False
LOWER_VISUAL_VERIFY_IF_FINAL_ERR_GT_CM = 5.0

# v48：抓后验证升级。
# 不再只看“附近有没有框”，而是判断“原来那一根是否还在”。
POST_VERIFY_ENABLE = True
POST_VERIFY_LOWER_ENABLE = True
POST_VERIFY_UPPER_ENABLE = True
POST_VERIFY_IOU_FAIL = 0.38
POST_VERIFY_CENTER_FAIL_PX_LOWER = 34
POST_VERIFY_CENTER_FAIL_PX_UPPER = 42
POST_VERIFY_NEAR_WARN_PX_LOWER = 58
POST_VERIFY_NEAR_WARN_PX_UPPER = 65
POST_VERIFY_CONF_THRES = 0.45
POST_VERIFY_MIN_AREA_RATIO = 0.45
POST_VERIFY_MAX_AREA_RATIO = 2.20
POST_VERIFY_UNKNOWN_COUNTS_AS_PROBABLE = True

# v49：抓后验证图片保存。
# 红框=抓前原目标bbox；绿框=抓后所有检测框；黄框=best match；图中文字显示 status/IoU/dist。
VERIFY_DEBUG_SAVE_IMAGES = True
VERIFY_DEBUG_DIR = "/data/robot_test/verify_debug"
VERIFY_DEBUG_DRAW_ALL_DETS = True
VERIFY_DEBUG_JPEG_QUALITY = 92

# v50：验证状态升级 + 放料点前移。
# 旁边还有料但原目标已离开，不再叫 probable_success，而叫 verified_success_with_neighbors。
POST_VERIFY_NEIGHBOR_IOU_MAX = 0.32
POST_VERIFY_NEIGHBOR_DIST_MIN = 35.0

# 左右手放料点整体向机器人前方/箱内方向移动 5cm。
# 如果现场发现方向反了，把 +0.05 改成 -0.05。
DROP_IN_BOX_FORWARD_X = 0.05

# v51：放箱转腰提速。只加快腰部转箱这一段，不改抓取姿态安全速度。
BODY_SPEED_TURN_CARRY = 0.52
WAIT_BODY_TURN_FAST = 0.62

# v51：左右手放料点独立偏移，后续可分别标定。
# 继承 v50：X 方向先整体向箱内/前方移动 5cm。
DROP_OFFSET_L = [0.13, 0.00, 0.00]
DROP_OFFSET_R = [0.13, 0.00, 0.00]

# v51：严格清空复查发现可信目标后，不丢掉，保存为 pending target，下一轮直接接管抓取。
ENABLE_PENDING_TARGET_FROM_CLEAR = True

# v51：最后阶段小面积/挂钩/反光假框抑制。连续深度失败后不再阻塞清空确认。
ARTIFACT_IGNORE_ENABLE = True
ARTIFACT_DEPTH_FAIL_ROUNDS = 3
ARTIFACT_KEY_GRID_PX = 24
ARTIFACT_SMALL_AREA = 260

# v52：上排状态机修复。
# 下排确认清空后，当前轮立即进入 upper_only；上排抓取前强制直腰姿态保险。
UPPER_ONLY_IMMEDIATE_AFTER_LOWER_EMPTY = True
FORCE_UPPER_UPRIGHT_BEFORE_GRASP = True
UPPER_GRASP_POSTURE_WAIT = 0.25

# v53：lower_inventory_scan 工业化假框抑制。
# 下排已清空后，cy≈200~230 的挂钩/边框/反光假框不能长期阻塞进入上排。
LOWER_INVENTORY_ARTIFACT_ENABLE = True
LOWER_INVENTORY_ARTIFACT_DEPTH_FAIL_ROUNDS = 2
LOWER_INVENTORY_ARTIFACT_AREA_MAX = 900
LOWER_INVENTORY_ARTIFACT_CY_MIN = 175
LOWER_INVENTORY_ARTIFACT_CY_MAX = 245
LOWER_INVENTORY_ARTIFACT_ALLOW_EMPTY_IF_ONLY_ARTIFACTS = True

# v53：同一轮上排姿态保险只执行一次，避免重复直腰命令拖节拍。
UPPER_POSTURE_GUARD_ONCE_PER_ROUND = True

# v54：工业化补料安全流程。
# 创建 /data/robot_test/PAUSE_REFILL 文件触发安全暂停；
# 删除该文件后，倒计时恢复运行。
REFILL_SAFE_ENABLE_DEFAULT = True
REFILL_PAUSE_FILE = "/data/robot_test/PAUSE_REFILL"
REFILL_RESUME_COUNTDOWN = 3
REFILL_PAUSE_CHECK_EACH_ROUND = True

# v65：UI补料按钮 + 批次管理。
# UI点击“申请补料”会创建 PAUSE_REFILL，主循环在安全点暂停。
# UI点击“补料完成”会创建 REFILL_DONE；脚本归档库存地图、batch_id+1、清空冷却/缓存，再倒计时恢复。
REFILL_DONE_FILE = "/data/robot_test/REFILL_DONE"
REFILL_CANCEL_FILE = "/data/robot_test/REFILL_CANCEL"
REFILL_ARCHIVE_DIR = "/data/robot_test/refill_batches"
REFILL_UI_API_ENABLE = True
REFILL_BATCH_ARCHIVE_ENABLE = True

# v69：工业HMI与补料安全联锁
REFILL_DONE_REQUIRES_SAFE_TO_REFILL = True
REFILL_WAIT_VOICE_INTERVAL_SEC = 18.0
REFILL_WAIT_LOG_INTERVAL_SEC = 10.0
UPPER_STRICT_PICK_CONF = 0.65
LOW_CONF_MANUAL_CONFIRM_AFTER = 2

# v70：透明Logo + 工业状态增强
LOWER_UNCERTAIN_UI_ENABLE = True
SCAN_UPPER_LOW_CONF_FILTER_ENABLE = True

# v71：展示观感优化
LOGO_AUTO_TRANSPARENT_ENABLE = True
LOGO_DARK_ALPHA_THRESHOLD = 38
LOGO_TRANSPARENT_FILE = "/data/robot_test/dashboard/minth_logo_transparent.png"
FIRST_ROUND_FAST_SCAN_ENABLE = True
FIRST_ROUND_MAX_SCAN_ANGLES = 3
SLOT_VERIFY_UI_ENABLE = True

# v72：安全补料闭环 + 库存地图参与决策
SAFE_POSE_STRICT_ENABLE = True
SAFE_POSE_REQUIRE_BOTH_ARMS = True
REFILL_DONE_REQUIRES_SAFE_POSE_OK = True
INVENTORY_SLOT_LOCK_ENABLE = True
INVENTORY_SLOT_LOCK_SUCCESS_LIKE = 2
INVENTORY_SLOT_LOCK_ALLOW_PROBABLE_RECHECK = True
DROP_BOX_CONFIRM_UI_ENABLE = True

# v73：工业AI展示与安全恢复
REFILL_SAFE_ARM_SPEED = 0.42
REFILL_RETRY_SAFE_FILE = "/data/robot_test/REFILL_RETRY_SAFE"
AI_TRACE_ENABLE = True
AI_TRACE_MAX_ITEMS = 42
AI_TRACE_PRINT_TO_STDOUT = False
ALARM_CENTER_ENABLE = True
INVENTORY_SLOT_LOCK_CONFIRMED_IMMEDIATE = True
INVENTORY_SLOT_LOCK_PROBABLE_AFTER = 2

# v74：Empty Mode，解决无料/幽灵候选无限复查
EMPTY_MODE_ENABLE = True
EMPTY_MODE_UNCERTAIN_STOP_ROUNDS = 2
EMPTY_MODE_GHOST_CONF_MAX = 0.88
EMPTY_MODE_GHOST_SOURCE_KEYWORDS = ("roi", "enhanced")
EMPTY_MODE_CONFIRM_AFTER_GHOST_ROUNDS = 2
EMPTY_MODE_RETURN_SAFE_STANDBY = True
EMPTY_MODE_MAX_RAW_DET_FOR_EMPTY = 2
FINAL_GUARD_SLOT_LOCK_ENABLE = True
RUN_REPORT_EXPORT_ENABLE = True
RUN_REPORT_DIR = "/data/robot_test/run_reports"

# v75：UI即时刷新 + 主循环幽灵目标拦截 + 上排左手最左侧补偿
UPPER_LEFT_FAR_LEFT_Y_THRESHOLD = 0.25
UPPER_LEFT_FAR_LEFT_Y_INNER_COMP = 0.03
UPPER_LEFT_NORMAL_Y_INNER_COMP = 0.05
MAIN_GHOST_GUARD_ENABLE = True
MAIN_GHOST_CONF_MAX = 0.82
MAIN_GHOST_DEPTH_MIN = 0.95
MAIN_GHOST_BASE_X_MIN = 0.86
MAIN_GHOST_BLOCK_TO_EMPTY_MODE = True
UI_FORCE_UPDATE_ON_PICK = True
UI_STATUS_SEQ_ENABLE = True

# v77：高清主视觉 + 空料/幽灵目标拦截增强
DASHBOARD_HQ_MAIN_ENABLE = True
DASHBOARD_HQ_JPEG_QUALITY = 95
DASHBOARD_HQ_SCALE = 2.0
DASHBOARD_HQ_SHARPEN = True
DASHBOARD_HQ_HEAD_FILE = "/data/robot_test/dashboard/latest_head_hq.jpg"
DASHBOARD_HQ_VERIFY_FILE = "/data/robot_test/dashboard/latest_verify_hq.jpg"
GHOST_GUARD_EXTENDED_ENABLE = True
GHOST_EXT_CONF_MAX = 0.82
GHOST_EXT_DEPTH_MIN = 0.95
GHOST_EXT_BASE_X_MIN = 0.86
GHOST_EXT_ABS_Y_MIN = 0.42
EMPTY_FULL_ZERO_FAST_STOP_ENABLE = True
EMPTY_FULL_ZERO_STOP_AFTER = 1

# v78：主视觉回退修复，避免 /snapshot/head_hq 未准备好导致主画面黑屏
DASHBOARD_MAIN_USE_HQ_ROUTE = False
DASHBOARD_MAIN_IMG_ONERROR_FALLBACK = True

# v79：达到max后不直接判未清空，先做最终全局清空确认
FINAL_CLEAR_SCAN_ON_MAX_ENABLE = True
FINAL_CLEAR_SCAN_RETURN_SAFE = True
FINAL_CLEAR_SCAN_EMPTY_STATES = ("CLEAR_CONFIRMED", "CLEAR_CONFIRMED_BY_FINAL_SCAN")
FINAL_CLEAR_SCAN_UNCERTAIN_STATE = "EMPTY_RACK_UNCERTAIN"
FINAL_CLEAR_SCAN_NOT_EMPTY_STATE = "NOT_CLEAR_SAFE_LIMIT"

# v80：启动就绪状态机，避免 MotionControlStatus DDS 慢导致一启动就崩
STARTUP_READY_STATE_MACHINE_ENABLE = True
STARTUP_GDK_SETTLE_SEC = 2.5
STARTUP_ROBOT_SETTLE_SEC = 1.5
MOTION_READY_TIMEOUT_SEC = 18.0
MOTION_READY_RETRY_INTERVAL_SEC = 0.5
CAMERA_WORKER_START_AFTER_MOTION_READY = True
FATAL_STARTUP_NO_JOINT_CONTROL = True

# v81：工业化基础修复
FINAL_CLEAR_SCAN_ERROR_STATE = "FINAL_CLEAR_SCAN_ERROR"
FINAL_CLEAR_SCAN_ERROR_AS_FAULT = True
CYCLE_METRICS_SPLIT_ENABLE = True
HAND_DEPTH_SILENCE_AFTER_UNAVAILABLE = True
HAND_DEPTH_SILENCE_SEC = 60.0
QUALITY_GATE_ENABLE = True

# v82：补料请求最高优先级，避免 Empty Mode / 最终清空抢先结束
REFILL_REQUEST_LATCH_ENABLE = True
REFILL_REQUEST_PRIORITY_ENABLE = True
REFILL_REQUEST_LATCH_STATE = "REFILL_REQUEST_LATCHED"
REFILL_REQUEST_PENDING_STATE = "REFILL_PENDING_SAFE_STOP"
CYCLE_METRICS_SAFE_DEFAULT_ENABLE = True
HAND_DEPTH_DISABLE_AFTER_FIRST_FAIL = True
INVENTORY_HARD_LOCK_SUCCESS_LIKE = 2

# v83W：补料事务闭环，避免 PAUSE/REFILL_DONE 残留和重复消费导致 batch 连续跳变
REFILL_TRANSACTION_ENABLE = True
REFILL_REQUEST_META_FILE = "/data/robot_test/REFILL_REQUEST.json"
REFILL_CONSUMED_META_FILE = "/data/robot_test/REFILL_CONSUMED.json"
REFILL_STARTUP_CLEAR_STALE_DONE = True
REFILL_STARTUP_CLEAR_STALE_PAUSE = True
REFILL_DONE_REJECT_CLEARS_STALE_DONE = True
REFILL_CONSUME_ONCE_ENABLE = True
REFILL_BATCH_DEBOUNCE_SEC = 3.0
REFILL_DEBUG_TRANSACTION_LOG = True
CYCLE_METRICS_RESET_EACH_ROUND = True

# v84：最终清空确认 round_idx 修复 + 补料残留二次清理
FINAL_CLEAR_ROUND_IDX_SAFE_ENABLE = True
REFILL_CLEAN_BEFORE_BATCH_RESET = True
REFILL_CLEAN_BEFORE_RESUME_COUNTDOWN = True
REFILL_CLEAN_AFTER_RESUME_COUNTDOWN = True
REFILL_STALE_PAUSE_IGNORE_IF_CONSUMED = True
HAND_DEPTH_WORKER_SKIP_DISABLED = True
INVENTORY_CONFIRMED_LOCK_WRITEBACK = True

# v85：清空续抓 + 工业质量/库存统计语义修复
AUTO_EXTEND_CLEAR_DEFAULT = 0
AUTO_EXTEND_CLEAR_HARD_MAX = 5
REMAINING_TARGET_FOUND_STATE = "REMAINING_TARGET_FOUND"
REMAINING_TARGET_FOUND_AS_PAUSED = True
QUALITY_LAYER_UI_ENABLE = True
INVENTORY_SLOT_FILTER_METRICS_ENABLE = True
TAKEOVER_COORD_JUMP_GUARD_ENABLE = True
TAKEOVER_COORD_JUMP_GUARD_CM = 10.0
HAND_DEPTH_SUPPRESS_DASHBOARD_AFTER_DISABLED = True

# v86：工业状态机出口/中断报告/库存锁定复核
REFILL_STALE_PRECHECK_BEFORE_SAFE_MOVE = True
INVENTORY_LOCKED_REVIEW_ENABLE = True
INVENTORY_LOCKED_REVIEW_THRESHOLD = 3
INVENTORY_LOCKED_REVIEW_STATE = "INVENTORY_LOCKED_REVIEW_REQUIRED"
KEYBOARD_INTERRUPT_EXPORT_REPORT = True
USER_INTERRUPTED_STATE = "USER_INTERRUPTED"
RUN_COMPLETION_MARKERS_ENABLE = True
HAND_DEPTH_PERMANENT_UNAVAILABLE_CARD = True
REVIEW_COMPOSITE_UPGRADE_ENABLE = True
REVIEW_GRIPPER_EFFORT_MIN = 18.0

# v87：工业HMI/清空复核闭环/质量证据链
VISION_ARTIFACT_REVIEW_ENABLE = True
VISION_ARTIFACT_REVIEW_STATE = "VISION_ARTIFACT_REVIEW_REQUIRED"
VISION_ARTIFACT_GHOST_THRESHOLD = 1
VISION_ARTIFACT_UNCERTAIN_THRESHOLD = 2
OPERATOR_CLEAR_CONFIRM_ENABLE = True
CLEAR_OPERATOR_CONFIRM_FILE = "/data/robot_test/CLEAR_OPERATOR_CONFIRM"
CLEAR_RESCAN_FILE = "/data/robot_test/CLEAR_RESCAN"
CLEAR_CONTINUE_FILE = "/data/robot_test/CLEAR_CONTINUE"
CLEAR_OPERATOR_CONFIRMED_STATE = "OPERATOR_CONFIRMED_CLEAR"
SHOW_HAND_DEPTH_DEFAULT = False
HAND_DEPTH_DISABLED_BY_DEFAULT = True
ALARM_CODE_ENABLE = True
RUN_INTEGRITY_ENABLE = True
DROP_DEBUG_EVIDENCE_ENABLE = True
QUALITY_EVIDENCE_IN_SUMMARY = True

# v88：库存锁定退出 + 防误挡真实料
LOWER_REVIEW_REQUIRED_STATE = "LOWER_REVIEW_REQUIRED"
LOWER_UNKNOWN_REVIEW_ENABLE = True
LOWER_UNKNOWN_REVIEW_THRESHOLD = 3
INVENTORY_SLOT_BASE_DISTANCE_GATE_ENABLE = True
INVENTORY_SLOT_BASE_DISTANCE_ALLOW_CM = 6.0
INVENTORY_SLOT_BASE_DISTANCE_HARD_BLOCK_CM = 4.0
INVENTORY_ALLOW_SAME_SLOT_FAR_TARGET = True
INVENTORY_NEIGHBOR_SUCCESS_SOFT_LOCK = True
INVENTORY_PROBABLE_SOFT_LOCK_ONLY = True
INVENTORY_LOCK_EXIT_HARD_ENABLE = True
SUMMARY_EVIDENCE_FIX_ENABLE = True

# v89：视频式视觉数据采集版收口
FINAL_RELEASE_VERSION = True
FINAL_VERSION_LABEL = "v89-final"
VISION_ARTIFACT_FORCE_ON_FINAL_UNCERTAIN = True
REFILL_CLEAR_META_AFTER_CONSUMED = True
REFILL_CLEAN_UNKNOWN_PAUSE_AT_ROUND_BEGIN = True
HAND_DEPTH_REMOVE_FROM_DASHBOARD_DEFAULT = True
QUALITY_REVIEW_WITH_GRIPPER_GRADE = "REVIEW_WITH_GRIPPER_EVIDENCE"
REPORT_EXPORTED_MARKER_ENABLE = True
CYCLE_METRICS_INDUSTRIAL_SPLIT_ENABLE = True
PICK_CYCLE_TRIM_LONG_TAIL_FACTOR = 1.8
FINAL_CLEAR_SCAN_TIMING_ENABLE = True
OEE_SIMPLE_ENABLE = True
TARGET_PICK_CYCLE_SEC = 50.0
RECIPE_NAME = "Minth Aluminum Profile"
RECIPE_PART_NAME = "Aluminum Profile"
RECIPE_MODEL_NAME = "aluminum_best.pt"
UI_FINAL_HMI_POLISH_ENABLE = True
MOTION_CMD_ID_ENABLE = True

# v90：Diffusion/模仿学习数据采集
RECORD_DEMO_DEFAULT = False
DATASET_DIR_DEFAULT = "/data/robot_test/datasets/g2_aluminum_pick"
DATASET_IMAGE_FORMAT = "jpg"
DATASET_IMAGE_QUALITY = 90
DATASET_RECORD_INTERVAL_SEC = 0.08
DATASET_RECORD_MAX_STEPS_PER_EPISODE = 300
DATASET_RECORD_RGB_ENABLE = True
DATASET_RECORD_ONLY_SUCCESS_DEFAULT = True
DATASET_SUCCESS_STATUS_SET = ("verified_success", "verified_success_with_neighbors", "probable_success")
DATASET_VERSION = "g2_aluminum_pick_v1"

# v91：轨迹级采集增强
DATASET_TRAJECTORY_RECORD_ENABLE = True
DATASET_SERVO_RECORD_INTERVAL_SEC = 0.08
DATASET_SERVO_RECORD_MIN_DELTA_M = 0.002
DATASET_REUSE_LAST_IMAGE_FOR_SERVO = True
DATASET_FORCE_IMAGE_ON_PHASE_STEP = True
DATASET_IMAGE_SAVE_RETRY_DASHBOARD = True
DATASET_RECORD_TARGET_POS_IN_SERVO = True
DATASET_MIN_STEPS_WARN = 30
DATASET_VERSION_V91 = "g2_aluminum_pick_v6_video_wrist"

# v92：Dashboard图像兜底 + 数据集质量校验
DATASET_VERSION_V92 = "g2_aluminum_pick_v6_video_wrist"
DATASET_IMAGE_FALLBACK_DASHBOARD_ENABLE = True
DATASET_DASHBOARD_IMAGE_CANDIDATES = (
    "/data/robot_test/dashboard/latest_head_color.jpg",
    "/data/robot_test/dashboard/latest_camera.jpg",
    "/data/robot_test/dashboard/latest_verify.jpg",
    "/data/robot_test/dashboard/latest_drop.jpg",
)
DATASET_IMAGE_MIN_BYTES = 2048
DATASET_IMAGE_ERROR_LOG = "dataset_image_errors.log"
DATASET_QUALITY_REPORT_NAME = "dataset_quality_report.json"
DATASET_IMAGE_NONEMPTY_RATIO_WARN = 0.20
DATASET_VALIDATE_EPISODE_ON_FINISH = True
DATASET_COPY_VERIFY_DROP_ON_FINISH = True
DATASET_VERBOSE_IMAGE_FAILURE = True

# v93：多相机Diffusion数据采集，Head + selected Wrist
DATASET_VERSION_V93 = "g2_aluminum_pick_v6_video_wrist"
DATASET_RECORD_WRIST_ENABLE = True
DATASET_WRIST_FALLBACK_DASHBOARD_ENABLE = True
DATASET_LEFT_WRIST_IMAGE_CANDIDATES = (
    "/data/robot_test/dashboard/latest_hand_left.jpg",
    "/data/robot_test/dashboard/latest_head_color.jpg",
    "/data/robot_test/dashboard/latest_camera.jpg",
)
DATASET_RIGHT_WRIST_IMAGE_CANDIDATES = (
    "/data/robot_test/dashboard/latest_hand_right.jpg",
    "/data/robot_test/dashboard/latest_head_color.jpg",
    "/data/robot_test/dashboard/latest_camera.jpg",
)
DATASET_DIRECT_WRIST_CAMERA_TRY = True
DATASET_WRIST_NONEMPTY_RATIO_WARN = 0.20
DATASET_ACTION_NONZERO_RATIO_WARN = 0.25
DATASET_MULTICAM_REQUIRED = True

# v99：视频式视觉数据采集配置
DATASET_VERSION_V99 = "g2_aluminum_pick_v6_video_wrist"
DATASET_VIDEO_RECORD_ENABLE = True
DATASET_VIDEO_SELECTED_WRIST_ONLY = True
DATASET_VIDEO_HEAD_ENABLE = False
DATASET_VIDEO_FPS = 10.0   # v99f: key-window playback fps
DATASET_VIDEO_SIZE = (640, 480)
DATASET_VIDEO_CODEC = "MJPG"
DATASET_VIDEO_EXT = ".avi"
DATASET_VIDEO_QUEUE_MAX = 120
DATASET_VIDEO_CAPTURE_INTERVAL_SEC = 1.0 / DATASET_VIDEO_FPS
DATASET_VIDEO_TRAINABLE_PHASES = ("servo_align", "servo_approach", "servo_fine_push", "align_start", "approach_start", "fine_push_start")
DATASET_VIDEO_KEY_PHASES = ("servo_approach", "servo_fine_push")
DATASET_VIDEO_PREVIEW_JPG_ENABLE = True
DATASET_VIDEO_PREVIEW_EVERY_N_FRAMES = 5
DATASET_VIDEO_ATOMIC_WRITE = True
DATASET_VIDEO_DIRECT_CAMERA_FIRST = True
DATASET_VIDEO_DASHBOARD_FALLBACK = True
DATASET_VIDEO_MIN_KEY_FRAMES_WARN = 45
DATASET_VIDEO_MIN_TOTAL_FRAMES_WARN = 45
DATASET_VIDEO_NOTE = "Video is used for observation; steps.jsonl is used for state/action/timestamp alignment."

# v99f：独立后台连续采集线程配置
DATASET_VIDEO_CONTINUOUS_CAPTURE = True
DATASET_VIDEO_CONTINUOUS_FPS = 10.0
DATASET_VIDEO_CONTINUOUS_INTERVAL_SEC = 1.0 / DATASET_VIDEO_CONTINUOUS_FPS
DATASET_VIDEO_CONTINUOUS_MAX_IDLE_SEC = 120.0

# v99f：只录训练关键窗口
DATASET_VIDEO_KEY_WINDOW_ONLY = True
DATASET_VIDEO_STOP_PHASES = ("grasp_start", "lift_start", "servo_retreat", "retreat_start", "drop_start", "servo_drop", "result")
DATASET_VIDEO_START_PHASES = ("align_start", "servo_align", "approach_start", "servo_approach", "fine_push_start", "servo_fine_push")
DATASET_VIDEO_MIN_APPROACH_FRAMES_WARN = 20
DATASET_VIDEO_MIN_FINE_PUSH_FRAMES_WARN = 12

# v99f：record-demo 慢动作采集配置
DATASET_SLOW_DEMO_ENABLE = True
DATASET_SLOW_DEMO_ONLY_RECORD_DEMO = True
DATASET_SLOW_DEMO_ALIGN_SCALE = 1.25
DATASET_SLOW_DEMO_APPROACH_SCALE = 2.0
DATASET_SLOW_DEMO_FINE_PUSH_SCALE = 3.0
DATASET_SLOW_DEMO_MIN_DURATION_ALIGN = 1.2
DATASET_SLOW_DEMO_MIN_DURATION_APPROACH = 2.5
DATASET_SLOW_DEMO_MIN_DURATION_FINE_PUSH = 1.5
DATASET_SLOW_DEMO_NOTE = "Only slows data collection under --record-demo; production run should disable record-demo."




# v99c：不同阶段采样间隔
DATASET_VIDEO_INTERVAL_APPROACH_SEC = 0.08
DATASET_VIDEO_INTERVAL_FINE_PUSH_SEC = 0.04
DATASET_VIDEO_INTERVAL_ALIGN_SEC = 0.12
DATASET_VIDEO_INTERVAL_NONTRAIN_SEC = 1.0
DATASET_VIDEO_INTERVAL_RETREAT_SEC = 2.0
DATASET_VIDEO_MAX_FRAMES_PER_EPISODE = 120



# v94：多相机数据一致性修复
DATASET_VERSION_V94 = "g2_aluminum_pick_v6_video_wrist"
DATASET_SEPARATE_HEAD_WRIST_CACHE = True
DATASET_EVIDENCE_DOES_NOT_UPDATE_OBSERVATION = True
DATASET_SOURCE_CONSISTENCY_CHECK = True
DATASET_SANITY_REPORT_NAME = "dataset_sanity_report.json"
DATASET_HEAD_FILENAME_KEY = "head_rgb"
DATASET_WRIST_FILENAME_KEY = "wrist_rgb"
DATASET_HEAD_SOURCE_FORBID_TOKENS = ("latest_hand_left", "latest_hand_right", "hand_left", "hand_right", "wrist")
DATASET_WRIST_SOURCE_EXPECT_TOKENS = ("latest_hand_left", "latest_hand_right", "hand_left", "hand_right", "wrist")
DATASET_STRICT_OBSERVATION_FILENAME_CHECK = True

























REFILL_RESET_INVENTORY_ON_DONE = True
REFILL_RESET_DONE_TARGETS_ON_DONE = True
REFILL_RESET_ARTIFACTS_ON_DONE = True


VOICE_ENABLE_DEFAULT = True
VOICE_COOLDOWN_SEC = 3.0

# v54：放箱后保存图片，用于判断是否真正进箱/是否偏箱外。
DROP_DEBUG_SAVE_IMAGES = True
DROP_DEBUG_DIR = "/data/robot_test/drop_debug"

# v55：总统/工厂示范大屏 Dashboard 数据接口。
DASHBOARD_ENABLE_DEFAULT = True
DASHBOARD_DIR = "/data/robot_test/dashboard"
DASHBOARD_STATUS_JSON = "status.json"
DASHBOARD_PORT = 8088
DASHBOARD_START_HTTP_SERVER_DEFAULT = True
DASHBOARD_CAMERA_SAVE_EVERY_SEC = 0.6
DASHBOARD_ATOMIC_WRITE = True

DASHBOARD_OVERWRITE_INDEX = True
MODEL_SELF_CHECK_ENABLE = True

# v57：工业大屏 UI 增强，多相机低频展示。
DASHBOARD_MULTICAM_ENABLE = True
DASHBOARD_MULTICAM_SAVE_EVERY_SEC = 1.2
DASHBOARD_DEPTH_SAVE_EVERY_SEC = 1.5
DASHBOARD_JPEG_QUALITY = 84

# 手部相机/深度相机默认只做展示低频快照，不参与抓取闭环，避免拖慢主流程。
DASHBOARD_SHOW_HAND_CAMERAS = True
DASHBOARD_SHOW_DEPTH_CAMERAS = True

# v58：缓存式 MJPEG 实时流。网页只读缓存，不直接抢 GDK 相机资源。
DASHBOARD_STREAM_ENABLE = False  # v62：默认关闭多路MJPEG长连接，避免电视浏览器连接池被占满
DASHBOARD_STREAM_FPS = 3
DASHBOARD_STREAM_BOUNDARY = "g2minthframe"
DASHBOARD_CAMERA_FAIL_DISABLE_AFTER = 2
DASHBOARD_CAMERA_UNAVAILABLE_LOG_ONCE = True

# v59：真正实时 UI 架构：状态心跳 + 相机后台采集。
DASHBOARD_HEARTBEAT_ENABLE = True
DASHBOARD_HEARTBEAT_SEC = 0.5
DASHBOARD_CAMERA_WORKER_ENABLE = True
DASHBOARD_CAMERA_WORKER_SEC = 0.8
DASHBOARD_CAMERA_WORKER_IDLE_SEC = 1.2
DASHBOARD_CAMERA_WORKER_GRASP_SEC = 1.6

# v60：Dashboard status.json 并发写入修复。
DASHBOARD_STATUS_LOCK_ENABLE = True
DASHBOARD_STATUS_READ_BACK = False

# v61：Dashboard实时API，电视端不再依赖静态 status.json 缓存。
DASHBOARD_API_ENABLE = True
DASHBOARD_NO_STORE_HEADERS = True
DASHBOARD_DEBUG_STATUS_ENABLE = True
MINTH_LOGO_DATA_URI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAwwAAAH9CAYAAAC3LvvuAAAACXBIWXMAADLAAAAywAEoZFrbAAAgAElEQVR4Xuzdd3xV9f3H8df3nJubPSCDEQgQAmEqQlVwIBuCAxVFXDgrrdbWUWtbbaltbW1rl1qtrdVfXUDAjeKqe9RZxcHem7AhISS55/v740IgR1BGcnPH+/lXH+fzlUcJ39zzfd/vAhERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERERGJd8b/QERE4kjJHcm0DqSRnO4AUJMRxA2lE6wLNGhXi4vjpJHkJDd4fqCsV4X1qvyPqdlZTchWEnQ9ALa7tdRV7uCjibW+liIiEqUUGEREos0Rf0gnOzcNm5xJssnAmgxck4HrpGPJwJCPMblYMoE8jE0Fmw+0BOPgOHnh/x3tPA+PDWA3gAmB2YBlA9bbjkMFmEqs3QDuRupsFY7dRl2oEsfdRrVTidm6jS2BKmZNqPT/ySIi0ngUGEREmpah371ZpGcUkJLcEmuzCZCPMa2wNhcTaos1bTBOHpb2GFpijOv/Qw6aiYHPd4v1Pzok4ZmNDeCswnprwGwEuwJr1gIbgQpCNRvYGdrCTmcD712w1fcniIjI14j+F4qISLQ69uEsMoLtMKECXCcX47QC2x5DJ6ADmDa7ZgNS/f/p14qFwX40OdjgYe02LCswrMHaNVizFFiKrVuB561kq13PDm+TZi5ERML0UhIR2Z8THmlBKh0wgY4ETAes7QimA5aOQAccJxtDeG/A11EAiC4HFDA8D89uwTiLsSzGsgRrl2K9JdR6i6nylmumQkQShV5iIpLAJgUY0rWQQFJXDKW4pgvWdgKnA8Z2xJhM/3/xFQoD8ekbQ4UNYe1GPJZgWIZhMSFvHnV2LqHq+bx2yVr4pj9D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"

# v62：电视稳定UI，图片使用短连接snapshot轮询，不再默认多路MJPEG长连接。
DASHBOARD_SNAPSHOT_ENABLE = True
DASHBOARD_STATUS_REFRESH_MS = 500
DASHBOARD_IMAGE_REFRESH_MS = 900

# v59：中线下排可达性微调。之前 12.4cm > 12.0cm 会过早失败。
CENTER_LOWER_ALIGN_ERR_LIMIT_CM_V59 = 13.5
DROP_PRELIFT_WARN_ERR_CM = 8.0













# v43：工业清空闭环。clear-all 模式必须连续多轮无可信目标才确认清空。
CLEAR_NO_TARGET_CONFIRM_ROUNDS = 2

# v44：工业节拍与动作美观优化。
# 1) 自适应伺服时长：短动作更快、长动作不猛。
ADAPTIVE_SERVO_ENABLE = True
ADAPT_EMPTY_BASE = 0.22
ADAPT_EMPTY_SPEED = 0.46
ADAPT_CARRY_BASE = 0.32
ADAPT_CARRY_SPEED = 0.34
ADAPT_MIN_DUR = 0.32
ADAPT_MAX_DUR_EMPTY = 1.35
ADAPT_MAX_DUR_CARRY = 1.55

# 2) 最后一根/低置信搜索模式：低置信边缘目标必须有多角度一致性，否则报警而不是盲抓。
LAST_SEARCH_ENABLE = True
LAST_SEARCH_LOW_CONF = 0.80
LAST_SEARCH_MIN_ACCEPT_CONF = 0.70
LAST_SEARCH_EDGE_X_MARGIN = 85
LAST_SEARCH_BASE_SIM_THRESH = 0.055
LAST_SEARCH_ALLOW_IF_POOL_GE = 2

# 3) 下排放箱弧线搬运：低位预抬后走中间过渡点，再到箱子上方，观感更顺。
LOWER_ARC_ENABLE = True
LOWER_ARC_XY_RATIO = 0.35
LOWER_ARC_Z_BELOW_APPROACH = 0.08
DUR_LOWER_ARC_MID = 0.62
DUR_LOWER_ARC_ABOVE = 0.70

# 4) 头部下一轮预置：正常循环时直接预置到检测姿态，减少回正再低头的顿挫。
HEAD_NEXT_DETECT_POSE_ENABLE = True









# v31：上排闭爪前轻微慢速包夹推进。只在精确推进误差较小时执行，避免大力顶料。
ENABLE_UPPER_PRE_GRIP_MICRO_PUSH = True
UPPER_PRE_GRIP_MICRO_PUSH = 0.008
UPPER_PRE_GRIP_MICRO_PUSH_DUR = 0.32
UPPER_PRE_GRIP_MICRO_PUSH_MAX_ERR_CM = 3.0



# v24：上排左手 X 额外补偿。
# 正值表示沿 base_link X 正方向继续前伸。现场反馈上排左手有点够不到，先额外 +3.5cm。
UPPER_LEFT_X_EXTRA_COMP = 0.015
UPPER_LEFT_X_COMP_MIN = 0.070
UPPER_LEFT_X_COMP_MAX = 0.160

# v24：上排候选评分加强 depth/X 合理性，避免 depth偏近/X偏后的候选抢目标。
UPPER_SCORE_IDEAL_DEPTH = 0.70
UPPER_SCORE_IDEAL_X = 0.65

# v25：下排候选可信过滤与排序。
# 之前“普通下排永远优先”会选到 depth≈0.52、X≈0.43 的假近点，导致空抓。
# 现在普通/中线下排统一按可信度排序；异常近深度/过小X直接过滤或强降权。
LOWER_DEPTH_TRUST_MIN = 0.65
LOWER_DEPTH_TRUST_MAX = 1.12
LOWER_X_TRUST_MIN = 0.55
LOWER_X_TRUST_MAX = 0.98
LOWER_Z_TRUST_MIN = 0.55
LOWER_Z_TRUST_MAX = 1.02

# 下排最终 X 补偿限幅，避免 depth 异常偏近时算出 25cm 前推。
LOWER_X_COMP_MIN = -0.030
LOWER_X_COMP_MAX = 0.150
LOWER_RIGHT_X_COMP_MIN = 0.010




MAX_TARGET_FAILS = 2
TARGET_SKIP_ROUNDS = 5

# v13：上排右手前后方向补偿
# 正值表示沿 base_link X 正方向继续前伸。当前在 v12 基础上额外 +0.5cm。
# v17：上排右手 X 额外补偿统一说明
# 只对“上排 + 右手”生效；正值表示沿 base_link X 正方向前伸。
# 当前值 0.015m = 0.5cm。
UPPER_RIGHT_X_EXTRA_COMP = 0.025




# V7：上排左手横向补偿。
# 现场观察：上排左手需要往机器人右侧横移约5cm。
# base_link 下左侧为 +Y，往右/往中线方向等价于 Y 减小，所以这里设为 -0.05m。
UPPER_LEFT_Y_COMP = -0.050




# ════════════════════════════════════════
#  数学工具
# ════════════════════════════════════════

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _qnorm(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    return [0, 0, 0, 1] if n < 1e-12 else [x/n, y/n, z/n, w/n]


def _quat_mul(q1, q2):
    """
    四元数乘法，输入/输出均为 [x, y, z, w]。
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    return _qnorm([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ])


def rotate_quat_local_axis(q, axis, deg):
    """
    在末端自身坐标系某个轴上额外旋转 deg 度。
    q: [x, y, z, w]
    axis: "x" / "y" / "z"
    """
    rad = math.radians(deg)
    half = rad / 2.0
    s = math.sin(half)
    c = math.cos(half)

    axis = axis.lower()
    if axis == "x":
        q_rot = [s, 0.0, 0.0, c]
    elif axis == "y":
        q_rot = [0.0, s, 0.0, c]
    elif axis == "z":
        q_rot = [0.0, 0.0, s, c]
    else:
        print(f"    [放料姿态] 未知旋转轴 {axis}，不额外旋转")
        return q

    return _quat_mul(q, q_rot)


def _slerp(q0, q1, t):
    q0, q1 = _qnorm(q0), list(_qnorm(q1))
    d = sum(a*b for a, b in zip(q0, q1))
    if d < 0:
        q1 = [-x for x in q1]
        d = -d
    d = _clamp(d, -1, 1)

    if d > 0.9995:
        return _qnorm([q0[i] + t*(q1[i]-q0[i]) for i in range(4)])

    t0 = math.acos(d)
    s0 = math.sin(t0)
    th = t0 * t
    sT = math.sin(th)
    a = math.cos(th) - d * sT / s0
    b = sT / s0
    return _qnorm([a*q0[i] + b*q1[i] for i in range(4)])


def _lerp3(a, b, t):
    return [a[i] + (b[i]-a[i]) * t for i in range(3)]


def _s_curve(t):
    return t * t * (3.0 - 2.0 * t)


def _rate_sleep(nt, p):
    now = time.monotonic()
    if nt > now:
        time.sleep(nt - now)
    return nt + p


# ════════════════════════════════════════
#  GDK 控制
# ════════════════════════════════════════

def read_ee(tf_obj, frame):
    t = tf_obj.get_tf_from_base_link(frame)
    return (
        [t.translation.x, t.translation.y, t.translation.z],
        [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w],
    )


def joint_move(robot, arm, positions, speed=0.3, wait=3.0, retry=3):
    joints = JOINTS_L if arm == "left" else JOINTS_R

    for k in range(retry):
        try:
            req = agibot_gdk.JointControlReq()
            req.life_time = wait + 2.0
            req.joint_names = joints
            req.joint_positions = positions
            req.joint_velocities = [speed] * len(joints)

            cmd_id = _next_motion_cmd_id(f"{arm}_joint_return") if MOTION_CMD_ID_ENABLE else ""
            print(f"    [关节] {arm} 回位 第{k+1}/{retry}次" + (f" cmd_id={cmd_id}" if cmd_id else ""))
            robot.joint_control_request(req)
            time.sleep(wait)
            return True

        except Exception as e:
            print(f"    [关节] {arm} 回位失败: {e}")
            time.sleep(2.0)

    print(f"    [关节] {arm} 回位连续失败，触发本轮运动异常标记")
    try:
        run._joint_control_fail_total = int(getattr(run, "_joint_control_fail_total", 0)) + 1
    except Exception:
        pass
    return False


def body_joint_move(robot, positions, speed=0.22, wait=3.0, name="腰部动作", retry=2):
    """
    控制腰部5关节。
    V4.14 用于：
      - 第1点：直起腰
      - 第2点：只转腰

    注意：这里绝不控制左右手。
    """
    for k in range(retry):
        try:
            req = agibot_gdk.JointControlReq()
            req.life_time = wait + 2.0
            req.joint_names = BODY_JOINTS
            req.joint_positions = positions
            req.joint_velocities = [speed] * len(BODY_JOINTS)

            print(f"    [{name}] 第{k+1}/{retry}次 目标腰部关节={['%.3f' % p for p in positions]}")
            robot.joint_control_request(req)
            time.sleep(wait)
            return True

        except Exception as e:
            print(f"    [{name}] 失败: {e}")
            time.sleep(1.0)

    print(f"    [{name}] 连续失败，触发本轮腰部运动异常标记")
    try:
        run._body_control_fail_total = int(getattr(run, "_body_control_fail_total", 0)) + 1
    except Exception:
        pass
    return False


def gripper_ctrl(robot, arm, pos):
    """
    夹爪控制适配 v10：
      - 保持主流程语义不变：pos<0.1 表示张开，pos>=0.5 表示闭合
      - 当前这台 G2 的 omnipicker 范围是 [-0.785, 0]
      - 现场反馈：发送 0.0 没有打开，所以反转方向：
          张开 -> -0.78
          闭合 -> 0.0
    """
    raw_pos = float(pos)

    if raw_pos >= 0.5:
        cmd_pos = float(GRIPPER_CLOSE_POS)
        action = f"闭合({cmd_pos:.2f}rad)"
    elif raw_pos <= 0.1:
        cmd_pos = float(GRIPPER_OPEN_POS)
        action = f"张开({cmd_pos:.2f}rad)"
    else:
        # 中间值按 [-0.78, 0] 插值，raw 越大越接近闭合
        r = _clamp(raw_pos, 0.0, 1.0)
        cmd_pos = GRIPPER_OPEN_POS + r * (GRIPPER_CLOSE_POS - GRIPPER_OPEN_POS)
        cmd_pos = _clamp(cmd_pos, -0.785, 0.0)
        action = f"位置({cmd_pos:.2f}rad)"

    tool = "left_tool" if arm == "left" else "right_tool"
    js = agibot_gdk.JointStates()
    js.group = tool
    js.target_type = "omnipicker"

    j = agibot_gdk.JointState()
    j.position = float(cmd_pos)

    js.states = [j]
    js.nums = 1

    try:
        robot.move_ee_pos(js)
        print(f"    [{arm}夹爪] {action}")
        time.sleep(0.16)
        return True
    except Exception as e:
        print(f"    [{arm}夹爪] 控制失败 raw={raw_pos:.3f} cmd={cmd_pos:.3f}: {e}")
        return False


def smooth_servo_to(robot, tf_obj, target_pos, target_quat, arm, dur=2.0):
    period = 1.0 / SERVO_HZ
    steps  = max(1, int(dur * SERVO_HZ))

    grp = getattr(agibot_gdk, "EndEffectorControlGroup", None)
    if arm == "left":
        group = 4 if grp is None else getattr(grp, "kLeftArm", 4)
    else:
        group = 8 if grp is None else getattr(grp, "kRightArm", 8)

    lp, lq = read_ee(tf_obj, EE_L)
    rp, rq = read_ee(tf_obj, EE_R)
    sp, sq = (lp, lq) if arm == "left" else (rp, rq)

    dist = math.sqrt(sum((a-b)**2 for a, b in zip(sp, target_pos)))
    print(f"    [伺服] {arm}手 距离={dist*100:.1f}cm ({dur:.1f}s)")

    nt = time.monotonic()
    ep = None

    for i in range(steps):
        t = _s_curve((i + 1) / steps)
        cp = _lerp3(sp, target_pos, t)
        cq = _slerp(sq, target_quat, t)
        try:
            _dataset_record_servo_point("servo_" + str(getattr(run, "_dataset_active_phase", "traj")), robot, arm, cp, target_pos=target_pos, force=(i == 0 or i == steps - 1))
        except Exception:
            pass

        ep = agibot_gdk.EndEffectorPose()
        ep.life_time = float(SERVO_LIFE)
        ep.group = int(group)

        if arm == "left":
            ep.left_end_effector_pose.position.x    = cp[0]
            ep.left_end_effector_pose.position.y    = cp[1]
            ep.left_end_effector_pose.position.z    = cp[2]
            ep.left_end_effector_pose.orientation.x = cq[0]
            ep.left_end_effector_pose.orientation.y = cq[1]
            ep.left_end_effector_pose.orientation.z = cq[2]
            ep.left_end_effector_pose.orientation.w = cq[3]

            # 另一只手保持当前读取到的位置
            ep.right_end_effector_pose.position.x    = rp[0]
            ep.right_end_effector_pose.position.y    = rp[1]
            ep.right_end_effector_pose.position.z    = rp[2]
            ep.right_end_effector_pose.orientation.x = rq[0]
            ep.right_end_effector_pose.orientation.y = rq[1]
            ep.right_end_effector_pose.orientation.z = rq[2]
            ep.right_end_effector_pose.orientation.w = rq[3]
        else:
            # 另一只手保持当前读取到的位置
            ep.left_end_effector_pose.position.x    = lp[0]
            ep.left_end_effector_pose.position.y    = lp[1]
            ep.left_end_effector_pose.position.z    = lp[2]
            ep.left_end_effector_pose.orientation.x = lq[0]
            ep.left_end_effector_pose.orientation.y = lq[1]
            ep.left_end_effector_pose.orientation.z = lq[2]
            ep.left_end_effector_pose.orientation.w = lq[3]

            ep.right_end_effector_pose.position.x    = cp[0]
            ep.right_end_effector_pose.position.y    = cp[1]
            ep.right_end_effector_pose.position.z    = cp[2]
            ep.right_end_effector_pose.orientation.x = cq[0]
            ep.right_end_effector_pose.orientation.y = cq[1]
            ep.right_end_effector_pose.orientation.z = cq[2]
            ep.right_end_effector_pose.orientation.w = cq[3]

        robot.end_effector_pose_control(ep)
        nt = _rate_sleep(nt, period)

    if ep:
        for _ in range(max(1, int(0.3 * SERVO_HZ))):
            robot.end_effector_pose_control(ep)
            nt = _rate_sleep(nt, period)

    ee = EE_L if arm == "left" else EE_R
    fp, _ = read_ee(tf_obj, ee)
    err = math.sqrt(sum((a-b)**2 for a, b in zip(fp, target_pos))) * 100
    print(f"    [伺服] 到达({fp[0]:.3f},{fp[1]:.3f},{fp[2]:.3f}) 误差={err:.1f}cm")
    return err


def _adaptive_servo_duration(tf_obj, target_pos, arm, carrying=False, min_dur=None, max_dur=None):
    """
    v44：按距离自动计算伺服时长。
    - 空手：更快
    - 夹料：稍慢，避免甩料
    """
    if not ADAPTIVE_SERVO_ENABLE:
        return None

    try:
        ee = EE_L if arm == "left" else EE_R
        cur_pos, _ = read_ee(tf_obj, ee)
        dist = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(cur_pos, target_pos)))
    except Exception:
        return None

    if carrying:
        dur = ADAPT_CARRY_BASE + dist / max(0.01, ADAPT_CARRY_SPEED)
        dur = _clamp(dur, min_dur or ADAPT_MIN_DUR, max_dur or ADAPT_MAX_DUR_CARRY)
    else:
        dur = ADAPT_EMPTY_BASE + dist / max(0.01, ADAPT_EMPTY_SPEED)
        dur = _clamp(dur, min_dur or ADAPT_MIN_DUR, max_dur or ADAPT_MAX_DUR_EMPTY)
    return float(dur)


def smooth_servo_auto(robot, tf_obj, target_pos, target_quat, arm, carrying=False, min_dur=None, max_dur=None, fallback_dur=1.0):
    dur = _adaptive_servo_duration(tf_obj, target_pos, arm, carrying=carrying, min_dur=min_dur, max_dur=max_dur)
    if dur is None:
        dur = fallback_dur
    return smooth_servo_to(robot, tf_obj, target_pos, target_quat, arm, dur=dur)


def vertical_lift_locked(robot, tf_obj, arm, lift_height, dur=3.0):
    """
    严格垂直上抬：
    锁定当前X/Y和当前姿态，只允许Z上升。
    用于夹住铝型条后脱钩，避免往前漂撞到料架。
    """
    period = 1.0 / SERVO_HZ
    steps = max(1, int(dur * SERVO_HZ))

    grp = getattr(agibot_gdk, "EndEffectorControlGroup", None)
    if arm == "left":
        group = 4 if grp is None else getattr(grp, "kLeftArm", 4)
        ee = EE_L
    else:
        group = 8 if grp is None else getattr(grp, "kRightArm", 8)
        ee = EE_R

    lp, lq = read_ee(tf_obj, EE_L)
    rp, rq = read_ee(tf_obj, EE_R)

    if arm == "left":
        start_pos = lp[:]
        start_quat = lq[:]
    else:
        start_pos = rp[:]
        start_quat = rq[:]

    lock_x = start_pos[0]
    lock_y = start_pos[1]
    start_z = start_pos[2]
    target_z = start_z + lift_height

    print(f"    [严格上抬] 锁定X={lock_x:.3f} Y={lock_y:.3f}，Z {start_z:.3f}->{target_z:.3f}")

    nt = time.monotonic()
    ep = None

    for i in range(steps):
        t = _s_curve((i + 1) / steps)
        z = start_z + lift_height * t

        ep = agibot_gdk.EndEffectorPose()
        ep.life_time = float(SERVO_LIFE)
        ep.group = int(group)

        if arm == "left":
            ep.left_end_effector_pose.position.x = lock_x
            ep.left_end_effector_pose.position.y = lock_y
            ep.left_end_effector_pose.position.z = z
            ep.left_end_effector_pose.orientation.x = start_quat[0]
            ep.left_end_effector_pose.orientation.y = start_quat[1]
            ep.left_end_effector_pose.orientation.z = start_quat[2]
            ep.left_end_effector_pose.orientation.w = start_quat[3]

            ep.right_end_effector_pose.position.x = rp[0]
            ep.right_end_effector_pose.position.y = rp[1]
            ep.right_end_effector_pose.position.z = rp[2]
            ep.right_end_effector_pose.orientation.x = rq[0]
            ep.right_end_effector_pose.orientation.y = rq[1]
            ep.right_end_effector_pose.orientation.z = rq[2]
            ep.right_end_effector_pose.orientation.w = rq[3]
        else:
            ep.left_end_effector_pose.position.x = lp[0]
            ep.left_end_effector_pose.position.y = lp[1]
            ep.left_end_effector_pose.position.z = lp[2]
            ep.left_end_effector_pose.orientation.x = lq[0]
            ep.left_end_effector_pose.orientation.y = lq[1]
            ep.left_end_effector_pose.orientation.z = lq[2]
            ep.left_end_effector_pose.orientation.w = lq[3]

            ep.right_end_effector_pose.position.x = lock_x
            ep.right_end_effector_pose.position.y = lock_y
            ep.right_end_effector_pose.position.z = z
            ep.right_end_effector_pose.orientation.x = start_quat[0]
            ep.right_end_effector_pose.orientation.y = start_quat[1]
            ep.right_end_effector_pose.orientation.z = start_quat[2]
            ep.right_end_effector_pose.orientation.w = start_quat[3]

        robot.end_effector_pose_control(ep)
        nt = _rate_sleep(nt, period)

    if ep:
        for _ in range(max(1, int(0.5 * SERVO_HZ))):
            robot.end_effector_pose_control(ep)
            nt = _rate_sleep(nt, period)

    end_pos, _ = read_ee(tf_obj, ee)
    drift_x = (end_pos[0] - lock_x) * 100
    drift_y = (end_pos[1] - lock_y) * 100
    lift_real = (end_pos[2] - start_z) * 100

    print(f"    [严格上抬] 实际上抬={lift_real:.1f}cm，X漂移={drift_x:.1f}cm，Y漂移={drift_y:.1f}cm")
    return lift_real


def get_drop_pose_for_arm(arm):
    if arm == "left":
        q = DROP_POSE_L_QUAT[:]

        if LEFT_DROP_ROTATE_90:
            q = rotate_quat_local_axis(q, LEFT_DROP_ROTATE_AXIS, LEFT_DROP_ROTATE_DEG)
            print(
                f"    [放料姿态] 左手末端额外绕自身{LEFT_DROP_ROTATE_AXIS.upper()}轴"
                f"横向旋转 {LEFT_DROP_ROTATE_DEG:.1f} 度"
            )

        pos = DROP_POSE_L_POS[:]
        pos[0] += DROP_OFFSET_L[0]
        pos[1] += DROP_OFFSET_L[1]
        pos[2] += DROP_OFFSET_L[2]
        print(
            f"    [放料规划] 左手放料点偏移 "
            f"X={DROP_OFFSET_L[0]*100:.1f}cm Y={DROP_OFFSET_L[1]*100:.1f}cm Z={DROP_OFFSET_L[2]*100:.1f}cm "
            f"-> pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f})"
        )
        return pos, q

    q = DROP_POSE_R_QUAT[:]
    if RIGHT_DROP_ROTATE_90:
        q = rotate_quat_local_axis(q, RIGHT_DROP_ROTATE_AXIS, RIGHT_DROP_ROTATE_DEG)
        print(
            f"    [放料姿态] 右手末端额外绕自身{RIGHT_DROP_ROTATE_AXIS.upper()}轴"
            f"横向旋转 {RIGHT_DROP_ROTATE_DEG:.1f} 度，像左手一样横过来放"
        )

    pos = DROP_POSE_R_POS[:]
    pos[0] += DROP_OFFSET_R[0]
    pos[1] += DROP_OFFSET_R[1]
    pos[2] += DROP_OFFSET_R[2]
    print(
        f"    [放料规划] 右手放料点偏移 "
        f"X={DROP_OFFSET_R[0]*100:.1f}cm Y={DROP_OFFSET_R[1]*100:.1f}cm Z={DROP_OFFSET_R[2]*100:.1f}cm "
        f"-> pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f})"
    )
    return pos, q


def shake_arm_after_release(robot, tf_obj, arm, shake_count=3):
    """
    V4.14 松开夹爪后，快速斜向甩料。

    不是简单上下抖：
      - 先快速斜向下/向前甩一下，末端姿态也略微变“低头”
      - 再快速回到略高位置
      - 重复 5 次

    目的：让铝型条脱离夹爪和箱边，避免被挂住。
    """
    ee = EE_L if arm == "left" else EE_R

    try:
        base_pos, base_quat = read_ee(tf_obj, ee)
    except Exception as e:
        print(f"    [5.5] 斜向甩料前读取末端失败，跳过: {e}")
        return

    print(f"    [5.5] 松夹后快速斜向甩料 {shake_count} 次，防止铝型条挂住")

    # 让左右手的斜向 X 方向一致：都略向机器人前方/箱内方向甩。
    # 如果现场发现方向反了，只需要把 SHAKE_SLANT_X 改成负数。
    slant_x = SHAKE_SLANT_X

    # 姿态也做一个“低头/下压”的偏置。
    # 这里不做复杂欧拉角转换，直接在四元数 x/y 上小幅加偏后归一化，形成更明显的斜甩姿态。
    if arm == "left":
        slant_quat = _qnorm([
            base_quat[0] + 0.10,
            base_quat[1] - 0.06,
            base_quat[2],
            base_quat[3],
        ])
    else:
        slant_quat = _qnorm([
            base_quat[0] - 0.10,
            base_quat[1] - 0.06,
            base_quat[2],
            base_quat[3],
        ])

    for i in range(shake_count):
        slant_down_pos = [
            base_pos[0] + slant_x,
            base_pos[1],
            base_pos[2] + SHAKE_SLANT_Z,
        ]
        rebound_pos = [
            base_pos[0],
            base_pos[1],
            base_pos[2] + SHAKE_UP_Z,
        ]

        print(f"      斜甩 {i+1}/{shake_count}: 快速斜向下")
        smooth_servo_to(
            robot,
            tf_obj,
            slant_down_pos,
            slant_quat,
            arm,
            dur=SHAKE_FAST_DUR,
        )

        print(f"      斜甩 {i+1}/{shake_count}: 快速回弹")
        smooth_servo_to(
            robot,
            tf_obj,
            rebound_pos,
            base_quat,
            arm,
            dur=SHAKE_FAST_DUR,
        )

    print("      斜甩结束，回到放料中心高度")
    smooth_servo_to(robot, tf_obj, base_pos, base_quat, arm, dur=0.25)

def _fmt_cm(v):
    return "None" if v is None else f"{v:.1f}cm"


def _servo_failed(err_cm, limit_cm):
    return err_cm is None or err_cm > limit_cm


def choose_target_with_valid_depth(detections, target_det, camera):
    """
    v11 目标深度筛选：
      - target_det 优先试
      - 深度失败：换下一个
      - 上排 depth < 0.50m：认为是边缘/挂钩/反光，换下一个
      - 不再因为第一个假点失败就整轮跳过
    """
    if not detections:
        return None

    ordered = []
    if target_det is not None:
        ordered.append(target_det)
    for d in detections:
        if target_det is None or d.get("cx") != target_det.get("cx") or d.get("cy") != target_det.get("cy"):
            ordered.append(d)

    for det in ordered:
        cx, cy = det["cx"], det["cy"]
        depth = get_valid_depth(cx, cy, camera)

        if depth is None:
            print(f"  候选 像素({cx},{cy}) 深度采样失败，试下一个")
            continue

        if cy < 180 and depth < 0.50:
            print(
                f"  上排候选 像素({cx},{cy}) depth={depth:.3f}m 过小，"
                f"疑似边缘/挂钩/反光，试下一个"
            )
            continue

        return det, depth

    return None

def _target_key_from_det(det, grid=18):
    """
    把像素目标映射到粗网格，用于记录“本次运行中反复到不了的目标”。
    grid 不宜太小，避免同一根铝型条因为像素抖动被当成新目标。
    """
    try:
        return (int(round(float(det["cx"]) / grid)), int(round(float(det["cy"]) / grid)))
    except Exception:
        return None


def abort_pick_and_return_ready(robot, tf_obj, arm, reason=""):
    try:
        run._last_return_ok = False
    except Exception:
        pass
    """
    V4.17 抓取失败回退：
      - 不进入放料流程
      - 打开夹爪
      - 尽量用关节控制把当前手回到 RETRACT
      - 不再强制走末端待机点，避免末端伺服失败后反复卡住
    """
    print(f"    [抓取中止] {reason}")
    print("    [抓取中止] 不放料、不计数，打开夹爪，当前手回RETRACT")

    try:
        gripper_ctrl(robot, arm, 0.0)
        time.sleep(0.3)
    except Exception as e:
        print(f"    [抓取中止] 打开夹爪失败: {e}")

    try:
        ee = EE_L if arm == "left" else EE_R
        cur_pos, cur_quat = read_ee(tf_obj, ee)
        safe_up = [cur_pos[0], cur_pos[1], cur_pos[2] + 0.06]
        # 这里只做小幅上抬，误差不作为继续条件，避免卡死。
        smooth_servo_to(robot, tf_obj, safe_up, cur_quat, arm, dur=0.8)
    except Exception as e:
        print(f"    [抓取中止] 当前手上抬退出失败，继续关节回位: {e}")

    try:
        if arm == "left":
            joint_move(robot, "left", RETRACT_L, speed=0.25, wait=WAIT_JOINT_RETURN, retry=2)
        else:
            joint_move(robot, "right", RETRACT_R, speed=0.25, wait=WAIT_JOINT_RETURN, retry=2)
    except Exception as e:
        print(f"    [抓取中止] 当前手关节回RETRACT失败: {e}")

    try:
        robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
        time.sleep(0.5)
    except Exception as e:
        print(f"    [抓取中止] 头部回正失败: {e}")

def move_to_pick_standby_pose(robot, tf_obj):
    """
    v24 回到下一轮抓料待机点。
    - 普通模式：左右臂回 RETRACT，腰部回弯腰抓料待机点
    - 上排清理模式：左右臂回 RETRACT，腰部保持/回到直腰上排待机点，避免下一轮再弯腰-直腰
    """
    print("    [6.3] 回到抓料待机点：左右臂用关节控制回RETRACT，避免大跨度末端伺服")

    print("    [6.3.1] 左臂关节回RETRACT")
    joint_move(robot, "left", RETRACT_L, speed=0.30, wait=WAIT_JOINT_RETURN, retry=2)

    print("    [6.3.2] 右臂关节回RETRACT")
    joint_move(robot, "right", RETRACT_R, speed=0.30, wait=WAIT_JOINT_RETURN, retry=2)

    if bool(getattr(run, "_upper_only_mode", False)):
        print("    [6.3.3] 上排清理模式：腰部回到直腰上排待机点")
        body_joint_move(
            robot,
            UPPER_PICK_BODY_POS,
            speed=BODY_SPEED_FAST_EMPTY,
            wait=WAIT_BODY_UPRIGHT,
            name="上排清理-腰部"
        )
    else:
        print("    [6.3.3] 腰部回到弯腰抓料待机点")
        body_joint_move(
            robot,
            PICK_STANDBY_BODY_POS,
            speed=BODY_SPEED_FAST_EMPTY,
            wait=WAIT_BODY_STANDBY,
            name="抓料待机-腰部"
        )


def return_from_box_to_pick_ready(robot, tf_obj, arm):
    """
    放完料后，从箱子位置返回下一轮抓取准备姿态。
    顺序：
      1. 当前抓取手先从箱子里上抬退出
      2. 腰部从转腰姿态回到直腰姿态
      3. 左右手回到 RETRACT
      4. 头部回正
    """
    print("\n  [6] 放料后原路返回，准备下一轮")

    ee = EE_L if arm == "left" else EE_R

    # 1. 先让放料手向上退出，避免从箱子里横向刮出来
    try:
        cur_pos, cur_quat = read_ee(tf_obj, ee)
        safe_up = [cur_pos[0], cur_pos[1], cur_pos[2] + 0.08]
        print("    [6.1] 手臂从箱子中上抬退出")
        smooth_servo_auto(robot, tf_obj, safe_up, cur_quat, arm, carrying=False, fallback_dur=DUR_EXIT_BOX_UP, max_dur=max(DUR_EXIT_BOX_UP, 0.55))
    except Exception as e:
        print(f"    [6.1] 手臂上抬退出失败，继续执行腰部返回: {e}")

    # 2. 腰部从转腰姿态回到直腰姿态，只动腰
    print("    [6.2] 腰部从放料方向转回直腰点")
    body_joint_move(
        robot,
        UPRIGHT_BODY_POS,
        speed=BODY_SPEED_CARRY,
        wait=WAIT_BODY_RETURN,
        name="腰部转回"
    )

    # 3. 回到抓料待机点：腰部 + 左右手
    move_to_pick_standby_pose(robot, tf_obj)

    # 4. 头部预置到下一轮检测姿态，减少“回正再低头”的顿挫。
    try:
        if HEAD_NEXT_DETECT_POSE_ENABLE:
            if bool(getattr(run, "_upper_only_mode", False)):
                print("    [6.4] 上排清理模式：头部预置到下一轮上排检测姿态")
                robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
            else:
                print("    [6.4] 头部预置到下一轮下排检测姿态")
                robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
            time.sleep(0.15)
        else:
            print("    [6.4] 头部回正")
            robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
            time.sleep(0.25)
    except Exception as e:
        print(f"    [6.4] 头部姿态预置失败: {e}")

    try:
        run._last_return_ok = True
    except Exception:
        pass
    print("    [6] 已回到下一轮抓取准备状态")


def place_in_box_v4(robot, tf_obj, arm, row_name=None, confirm=False, camera=None, pick_id=None):
    """
    V4.14 放箱流程：
      第1点：直起腰，只动腰
      第2点：只转腰，只动腰，手臂不动
      第3点：当前抓取手移动到箱子放料点
      松爪
      返回下一轮准备姿态
    """
    print(f"\n  [5] 直起腰 / 只转腰 / 放入箱子")

    print("    [5.1] 第1点：直起腰，只控制腰部")
    body_joint_move(
        robot,
        UPRIGHT_BODY_POS,
        speed=BODY_SPEED_CARRY,
        wait=WAIT_BODY_UPRIGHT,
        name="直起腰"
    )

    print("    [5.2] 第2点：只转腰，只控制腰部，手臂不动")
    body_joint_move(
        robot,
        TURN_WAIST_BODY_POS,
        speed=BODY_SPEED_TURN_CARRY,
        wait=WAIT_BODY_TURN_FAST,
        name="只转腰-提速"
    )

    print("    [5.3] 第3点：先对齐放料高度，再水平直线去箱子放料位置")
    drop_pos, drop_quat = get_drop_pose_for_arm(arm)

    # 5.3.1 转腰后，先把当前抓取手升到比最终放料点高 5cm 的过箱高度。
    # 只改 Z，不改 X/Y，避免斜着扫向箱子。
    ee = EE_L if arm == "left" else EE_R
    cur_pos, _ = read_ee(tf_obj, ee)
    approach_z = drop_pos[2] + DROP_APPROACH_EXTRA_Z

    # v40：下排抓取后末端很低，如果直接去过箱高度会出现 40cm/0.5s 的大跨度。
    # 工业场景先垂直预抬，再去过箱高度，动作更稳、更像产线节拍。
    if row_name == "下排" and cur_pos[2] + LOWER_DROP_PRELIFT_Z < approach_z:
        prelift_z = cur_pos[2] + LOWER_DROP_PRELIFT_Z
        prelift_pos = [cur_pos[0], cur_pos[1], prelift_z]
        print(
            f"    [5.3.0] 下排夹料低位预抬: 当前Z={cur_pos[2]:.3f} "
            f"-> 预抬Z={prelift_z:.3f}"
        )
        smooth_servo_to(
            robot,
            tf_obj,
            prelift_pos,
            drop_quat,
            arm,
            dur=DUR_LOWER_DROP_PRELIFT
        )
        try:
            cur_pos, _ = read_ee(tf_obj, ee)
        except Exception:
            cur_pos = prelift_pos

    above_drop_pos = [drop_pos[0], drop_pos[1], approach_z]

    if row_name == "下排" and LOWER_ARC_ENABLE:
        # v44：下排夹料后走平滑弧线，不再“原地猛抬再横移”。
        mid_xy = [
            cur_pos[0] + (drop_pos[0] - cur_pos[0]) * LOWER_ARC_XY_RATIO,
            cur_pos[1] + (drop_pos[1] - cur_pos[1]) * LOWER_ARC_XY_RATIO,
        ]
        mid_z = max(cur_pos[2], approach_z - LOWER_ARC_Z_BELOW_APPROACH)
        mid_pos = [mid_xy[0], mid_xy[1], mid_z]
        print(
            f"    [5.3.1] 下排弧线搬运中间点: "
            f"({mid_pos[0]:.3f},{mid_pos[1]:.3f},{mid_pos[2]:.3f})"
        )
        smooth_servo_auto(
            robot,
            tf_obj,
            mid_pos,
            drop_quat,
            arm,
            carrying=True,
            fallback_dur=DUR_LOWER_ARC_MID,
            min_dur=0.50,
            max_dur=DUR_DROP_HEIGHT_ALIGN_LOWER,
        )

        print("    [5.3.2] 下排弧线到箱子上方")
        smooth_servo_auto(
            robot,
            tf_obj,
            above_drop_pos,
            drop_quat,
            arm,
            carrying=True,
            fallback_dur=DUR_LOWER_ARC_ABOVE,
            min_dur=0.55,
            max_dur=max(DUR_DROP_HEIGHT_ALIGN_LOWER, DUR_LOWER_ARC_ABOVE),
        )
    else:
        height_align_pos = [cur_pos[0], cur_pos[1], approach_z]
        dur_height = DUR_DROP_HEIGHT_ALIGN

        print(
            f"    [5.3.1] 先抬到过箱高度: 当前Z={cur_pos[2]:.3f} "
            f"-> 过箱Z={approach_z:.3f}（放料Z+{DROP_APPROACH_EXTRA_Z*100:.0f}cm, dur={dur_height:.2f}s）"
        )
        smooth_servo_auto(
            robot,
            tf_obj,
            height_align_pos,
            drop_quat,
            arm,
            carrying=True,
            fallback_dur=dur_height,
            max_dur=max(dur_height, 0.65),
        )

        # 5.3.2 高度抬够后，保持过箱高度，水平直线移动到箱子上方。
        print("    [5.3.2] 保持过箱高度，水平直线移动到箱子上方")
        smooth_servo_auto(
            robot,
            tf_obj,
            above_drop_pos,
            drop_quat,
            arm,
            carrying=True,
            fallback_dur=DUR_DROP_HORIZONTAL,
            max_dur=max(DUR_DROP_HORIZONTAL, 0.85),
        )

    # 5.3.3 到箱子上方后，再垂直下降到最终放料高度。
    print("    [5.3.3] 到箱子上方后，垂直下降到放料高度")
    smooth_servo_auto(
        robot,
        tf_obj,
        drop_pos,
        drop_quat,
        arm,
        carrying=True,
        fallback_dur=DUR_DROP_VERTICAL,
        max_dur=max(DUR_DROP_VERTICAL, 0.45),
    )

    if confirm:
        input("    铝型条到箱子放料位置了吗？回车松开...")

    print("    [5.4] 松开夹爪，放入箱子")
    gripper_ctrl(robot, arm, 0.0)
    time.sleep(0.5)

    if camera is not None and pick_id is not None:
        drop_img = save_drop_debug_image(camera, pick_id, row_name, arm, status="after_release")
        if drop_img:
            run._last_drop_debug_img = str(drop_img)
            # drop_debug_capture_v88
            run._drop_debug_saved_count = int(getattr(run, "_drop_debug_saved_count", 0)) + 1

    # v39：工业节拍版取消全部抖料。
    # 之前上排仍抖3下，单件会多出约0.7~1.0s，且动作观感不够工业化。
    # 现在松夹后短暂停顿，直接垂直退出；若现场再次出现挂料，再只给特定料型加一次轻触发。
    try:
        dashboard_publish_multicam(camera)
    except Exception:
        pass

    dashboard_update(
        state="running",
        step="drop_complete",
        flow_step="drop",
        message="Part released into box. Returning to ready pose.",
        row=_row_en(row_name),
        arm=arm,
        drop_image="latest_drop.jpg",
        safety_mode="AUTO",
    )
    print("    [5.5] 工业节拍：取消抖料，短暂停顿后直接退出")
    time.sleep(RELEASE_SETTLE_WAIT)

    return_from_box_to_pick_ready(robot, tf_obj, arm)


# ════════════════════════════════════════
#  视觉
# ════════════════════════════════════════


def safe_release_to_box_after_verify_fail(robot, tf_obj, arm, row_name, reason=""):
    """
    v33：闭爪、上抬、后缩之后，如果抓后验证疑似失败，不能在料架附近打开夹爪。
    因为此时夹爪可能真的夹着料；原地松爪会把料扔到地上。
    这里走安全送箱路径：到箱子上方再松爪。默认不计数，由主流程决定。
    """
    print(f"\n  [安全释放] {reason}")
    print("  [安全释放] 已闭爪并上抬/后缩，禁止原地松爪；先送到箱子上方再释放")
    try:
        place_in_box_v4(robot, tf_obj, arm, row_name=row_name, confirm=False)
        print("  [安全释放] 已送到箱子区域释放；本轮标记为疑似，不直接计数")
        return True
    except Exception as e:
        print(f"  [安全释放] 送箱释放失败: {e}")
        print("  [安全释放] 为避免夹着料乱动，尝试在当前位置上抬后保持夹爪闭合，请人工处理")
        try:
            ee = EE_L if arm == "left" else EE_R
            cur_pos, cur_quat = read_ee(tf_obj, ee)
            safe_up = [cur_pos[0], cur_pos[1], cur_pos[2] + 0.08]
            smooth_servo_to(robot, tf_obj, safe_up, cur_quat, arm, dur=0.8)
        except Exception as ee:
            print(f"  [安全释放] 应急上抬失败: {ee}")
        return False



def decode_color(img):
    if img is None or img.data is None or len(img.data) == 0:
        return None

    if img.encoding == agibot_gdk.Encoding.JPEG:
        return cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)

    if img.encoding == agibot_gdk.Encoding.PNG:
        return cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)

    if img.encoding == agibot_gdk.Encoding.UNCOMPRESSED:
        try:
            if img.color_format == agibot_gdk.ColorFormat.RGB:
                arr = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if img.color_format == agibot_gdk.ColorFormat.BGR:
                return np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)
            if img.color_format == agibot_gdk.ColorFormat.GRAY8:
                arr = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width)
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        except Exception as e:
            print(f"    [图像] UNCOMPRESSED 解码失败: {e}")
            return None

    return None


def decode_depth(img):
    if img is None or img.data is None or len(img.data) == 0:
        return None

    try:
        if img.bit_depth == 16:
            return (
                np.frombuffer(img.data, dtype=np.uint16)
                .reshape(img.height, img.width)
                .astype(np.float32) / 1000.0
            )
        return np.frombuffer(img.data, dtype=np.float32).reshape(img.height, img.width)
    except Exception as e:
        print(f"    [深度] 解码失败: {e}")
        return None


_yolo_model = None


def _enhance_bgr_for_yolo(bgr):
    """
    当前现场背景复杂、铝型条反光明显。
    这里做轻量增强：CLAHE 提升局部对比度 + 锐化。
    """
    try:
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, bb = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        lab2 = cv2.merge((l2, a, bb))
        enhanced = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

        blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
        sharp = cv2.addWeighted(enhanced, 1.45, blur, -0.45, 0)
        return sharp
    except Exception as e:
        print(f"    [YOLO增强] 图像增强失败，使用原图: {e}")
        return bgr


def _iou_bbox(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def _dedupe_detections(dets):
    """
    合并原图/增强图/ROI 产生的重复框。
    保留置信度更高的框。
    """
    if not dets:
        return []

    dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
    kept = []

    for d in dets:
        duplicate = False
        for k in kept:
            close_center = abs(d["cx"] - k["cx"]) < 24 and abs(d["cy"] - k["cy"]) < 24
            overlap = _iou_bbox(d["bbox"], k["bbox"]) > 0.25
            if close_center or overlap:
                duplicate = True
                break

        if not duplicate:
            kept.append(d)

    kept.sort(key=lambda d: d["cx"])
    return kept


def _run_yolo_view(view_bgr, conf, min_area, x_offset=0, y_offset=0, scale=1.0, tag="full"):
    """
    在某个 view 上跑 YOLO，并把框映射回原图坐标。
    view 可能是 ROI 放大后的图。
    """
    global _yolo_model

    results = []
    for r in _yolo_model(view_bgr, conf=conf, verbose=False):
        for box in r.boxes:
            cn = r.names[int(box.cls[0])]
            if cn != YOLO_CLASS_NAME:
                continue

            cf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

            # 映射回原图
            ox1 = x_offset + float(x1) / scale
            oy1 = y_offset + float(y1) / scale
            ox2 = x_offset + float(x2) / scale
            oy2 = y_offset + float(y2) / scale

            w = int(ox2 - ox1)
            h = int(oy2 - oy1)
            area = w * h

            if area < min_area:
                print(f"    [YOLO] 跳过 {tag}（面积{area} < {min_area}，可能是挂钩）")
                continue

            cx = int((ox1 + ox2) / 2)
            cy = int(oy1 + 0.50 * (oy2 - oy1))

            det = {
                "cx": cx,
                "cy": cy,
                "w": w,
                "h": h,
                "conf": cf,
                "bbox": [int(ox1), int(oy1), int(ox2), int(oy2)],
                "source": tag,
            }
            results.append(det)
            print(f"    [YOLO] {cn} conf={cf:.2f} cx={cx} cy={cy} source={tag}")

    return results


def _enhanced_detect_aluminum(bgr, conf):
    """
    V4.14：增强检测兜底。
    对多个 ROI 裁剪放大 + 原图增强后推理，提高当前环境下最后一根召回。
    """
    if not YOLO_ENHANCED_DETECT:
        return []

    H, W = bgr.shape[:2]
    all_dets = []

    # 1. 全图增强再跑一次
    enhanced_full = _enhance_bgr_for_yolo(bgr)
    all_dets.extend(
        _run_yolo_view(
            enhanced_full,
            conf=max(0.18, conf - 0.05),
            min_area=YOLO_ENHANCED_MIN_AREA,
            x_offset=0,
            y_offset=0,
            scale=1.0,
            tag="enhanced_full",
        )
    )

    # 2. ROI 裁剪放大跑
    for rx1, ry1, rx2, ry2, scale, name in YOLO_ENHANCED_ROIS:
        x1 = int(max(0, min(W - 1, rx1 * W)))
        y1 = int(max(0, min(H - 1, ry1 * H)))
        x2 = int(max(1, min(W, rx2 * W)))
        y2 = int(max(1, min(H, ry2 * H)))

        if x2 <= x1 + 10 or y2 <= y1 + 10:
            continue

        crop = bgr[y1:y2, x1:x2]
        crop = _enhance_bgr_for_yolo(crop)

        if scale != 1.0:
            crop_infer = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        else:
            crop_infer = crop

        all_dets.extend(
            _run_yolo_view(
                crop_infer,
                conf=max(0.16, conf - 0.06),
                min_area=YOLO_ENHANCED_MIN_AREA,
                x_offset=x1,
                y_offset=y1,
                scale=scale,
                tag=f"roi_{name}",
            )
        )

    merged = _dedupe_detections(all_dets)
    print(f"    [YOLO增强] 增强检测合并后 {len(merged)} 个候选")
    return merged


def detect_aluminum(bgr, conf=None, min_area=None):
    global _yolo_model

    if conf is None:
        conf = YOLO_CONFIDENCE
    if min_area is None:
        min_area = YOLO_MIN_AREA

    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO(YOLO_MODEL_PATH)
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _yolo_model(dummy, verbose=False)
        print("    [YOLO] 模型已加载并预热")

    results = []

    # 先跑正常原图，避免一开始就引入太多误检。
    results.extend(
        _run_yolo_view(
            bgr,
            conf=conf,
            min_area=min_area,
            x_offset=0,
            y_offset=0,
            scale=1.0,
            tag="full",
        )
    )

    results = _dedupe_detections(results)

    # 今日临时策略：
    # 正常没检测到，或者低阈值搜索时，都启用增强检测。
    # 这样能救最后一根/边缘/反光导致的漏检。
    need_enhanced = (len(results) == 0) or (conf <= YOLO_ENHANCED_CONF_TRIGGER)

    if need_enhanced:
        print("    [YOLO增强] 启用 ROI裁剪/放大/增强 兜底检测")
        enhanced = _enhanced_detect_aluminum(bgr, conf=conf)
        results = _dedupe_detections(results + enhanced)

    results.sort(key=lambda d: d["cx"])
    print(f"    [YOLO] conf阈值={conf:.2f} 共检测到 {len(results)} 根铝型条")
    try:
        best_conf = max([float(d.get("conf", 0.0)) for d in results], default=0.0)
        trace_event("YOLO", f"detected={len(results)} best_conf={best_conf:.2f} class=aluminum-profile", level="INFO", detected=len(results), best_conf=best_conf)
    except Exception:
        pass
    dashboard_save_camera_view(bgr, results, label=f"detect conf={conf:.2f}")
    return results



def get_valid_depth(cx, cy, camera):
    """
    多次采样深度，取有效值中位数。
    v38 保留原中心采样入口，但内部使用更大的多半径窗口，减少反光/空洞导致的失败。
    """
    for _try in range(20):
        try:
            di = safe_get_latest_image(camera, DEPTH_CAM, retries=1, sleep_s=0.05, name="head_depth")
            da = decode_depth(di)
        except Exception:
            time.sleep(0.12)
            continue

        if da is None:
            time.sleep(0.12)
            continue

        dh, dw = da.shape
        values = []
        for r in DEPTH_PATCH_RADII if ENHANCED_DEPTH_ENABLE else [5]:
            patch = da[max(0, cy-r):min(dh, cy+r+1), max(0, cx-r):min(dw, cx+r+1)]
            v = patch[(patch > 0.05) & (patch < 1.2)]
            if len(v) > 0:
                values.extend([float(x) for x in v.reshape(-1)])

        if len(values) >= DEPTH_MIN_VALID_PIXELS:
            d = float(np.median(values))
            print(f"    [深度] 第{_try+1}次采样成功: {d:.3f}m")
            return d

        time.sleep(0.12)

    print("    [深度] 20次采样均失败")
    return None


def _det_sample_points(det):
    """v38：在检测框内部多点采样，不只取中心点。"""
    try:
        x1, y1, x2, y2 = [int(v) for v in det.get("bbox", [det["cx"], det["cy"], det["cx"], det["cy"]])]
        cx, cy = int(det["cx"]), int(det["cy"])
        w = max(4, x2 - x1)
        h = max(4, y2 - y1)
        pts = [
            (cx, cy),
            (int(x1 + 0.35 * w), int(y1 + 0.50 * h)),
            (int(x1 + 0.65 * w), int(y1 + 0.50 * h)),
            (int(x1 + 0.50 * w), int(y1 + 0.35 * h)),
            (int(x1 + 0.50 * w), int(y1 + 0.65 * h)),
            (int(x1 + 0.25 * w), int(y1 + 0.50 * h)),
            (int(x1 + 0.75 * w), int(y1 + 0.50 * h)),
        ]
        # 去重，避免小框重复采样
        out = []
        seen = set()
        for p in pts:
            if p not in seen:
                out.append(p)
                seen.add(p)
        return out
    except Exception:
        return [(int(det["cx"]), int(det["cy"]))]


def get_valid_depth_for_det(det, camera, row_hint=None):
    """
    v38：检测框多点增强深度采样。
    row_hint:
      upper: 优先取 0.50~0.95m 的上排可信深度
      lower: 优先取 0.70~1.15m 的下排可信深度
      None : 取 0.05~1.20m 的通用深度
    """
    if not ENHANCED_DEPTH_ENABLE:
        return get_valid_depth(int(det["cx"]), int(det["cy"]), camera)

    points = _det_sample_points(det)

    if row_hint == "upper":
        dmin, dmax = 0.50, 0.95
    elif row_hint == "lower":
        dmin, dmax = 0.70, 1.15
    else:
        dmin, dmax = 0.05, 1.20

    all_values = []
    for attempt in range(DEPTH_MULTI_ATTEMPTS):
        try:
            di = safe_get_latest_image(camera, DEPTH_CAM, retries=1, sleep_s=0.05, name="head_depth/enhanced")
            da = decode_depth(di)
        except Exception:
            time.sleep(0.10)
            continue

        if da is None:
            time.sleep(0.10)
            continue

        dh, dw = da.shape
        values = []
        for px, py in points:
            for r in DEPTH_PATCH_RADII:
                patch = da[max(0, py-r):min(dh, py+r+1), max(0, px-r):min(dw, px+r+1)]
                v = patch[(patch >= dmin) & (patch <= dmax)]
                if len(v) > 0:
                    # 每个小窗口只贡献中位数，避免大窗口像素数量压倒其他采样点
                    values.append(float(np.median(v)))

        if len(values) >= DEPTH_MIN_VALID_PIXELS:
            all_values.extend(values)
            # 两次有数据就可以稳定取中位数，不必等满全部尝试
            if len(all_values) >= DEPTH_MIN_VALID_PIXELS * 2:
                d = float(np.median(all_values))
                print(
                    f"    [深度增强] 第{attempt+1}次成功: {d:.3f}m "
                    f"points={len(points)} samples={len(all_values)} hint={row_hint}"
                )
                return d

        time.sleep(0.10)

    if all_values:
        d = float(np.median(all_values))
        print(f"    [深度增强] 少量有效样本，保守取中位数: {d:.3f}m samples={len(all_values)} hint={row_hint}")
        return d

    print(f"    [深度增强] 多点采样失败 hint={row_hint}")
    return None

def compute_base_pos(cx, cy, depth, tf_obj, intr, offset):
    """
    像素+深度 -> base_link 坐标。
    继续沿用 v3 已调通的 head_link3 经验转换。
    """
    fx, fy, cx0, cy0 = intr["fx"], intr["fy"], intr["cx"], intr["cy"]
    c3 = [(cx - cx0) * depth / fx, (cy - cy0) * depth / fy, depth]

    try:
        t = tf_obj.get_tf_from_base_link("head_link3")
        qx, qy, qz, qw = t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w

        R = np.array([
            [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz),     2*(qx*qz + qw*qy)],
            [2*(qx*qy + qw*qz),     1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
            [2*(qx*qz - qw*qy),     2*(qy*qz + qw*qx),     1 - 2*(qx**2 + qy**2)],
        ])

        br = R @ np.array([c3[2], -c3[0], -c3[1]]) + np.array([
            t.translation.x,
            t.translation.y,
            t.translation.z,
        ])

    except Exception as e:
        print(f"    [TF] 变换失败: {e}")
        return None

    return [br[i] + offset[i] for i in range(3)]


def visualize_detections(bgr, detections, save_path=None):
    vis = bgr.copy()

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        cx, cy = det["cx"], det["cy"]

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 100), 2)
        cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)
        cv2.putText(
            vis,
            f"#{i} {det['conf']:.2f}",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 100),
            2,
        )

    if save_path:
        cv2.imwrite(save_path, vis)

    return vis



def safe_get_latest_image(camera, cam_type, timeout=CAM_TIMEOUT, retries=5, sleep_s=0.20, name="camera"):
    """
    GDK 相机偶发 LatestImage failed / Frame is null 时不要让主流程直接崩。
    连续重试，全部失败才返回 None。
    """
    # v82：手部Depth不可用后本轮不再主动读取，避免日志刷屏/占用GDK。
    try:
        if HAND_DEPTH_DISABLE_AFTER_FIRST_FAIL and ("Hand Depth" in str(name) or "hand_" in str(name).lower()) and bool(getattr(run, "_hand_depth_disabled", False)):
            return None
    except Exception:
        pass
    # hand_depth_hard_disable_v82
    # v87：默认禁用手部Depth，不进入GDK取图接口
    try:
        if HAND_DEPTH_DISABLED_BY_DEFAULT and bool(getattr(run, "_hand_depth_disabled", False)) and ("Hand Depth" in str(name) or "hand_" in str(name).lower()):
            return None
    except Exception:
        pass
    # show_hand_depth_v87
    last_err = None
    for i in range(retries):
        try:
            img = camera.get_latest_image(cam_type, timeout)
            if img is not None and getattr(img, "data", None) is not None and len(img.data) > 0:
                return img
            last_err = "image is None or empty"
        except Exception as e:
            last_err = e
            print(f"    [相机] {name} 取图失败 {i+1}/{retries}: {e}")
        time.sleep(sleep_s)

    try:
        if HAND_DEPTH_DISABLE_AFTER_FIRST_FAIL and ("Hand Depth" in str(name) or "hand_" in str(name).lower()):
            run._hand_depth_disabled = True
            print(f"    [相机] {name} 已标记为 Not Available，本轮不再重复读取")
        else:
            print(f"    [相机] {name} 连续取图失败，最后错误: {last_err}")
    except Exception:
        print(f"    [相机] {name} 连续取图失败，最后错误: {last_err}")
    return None


def flush_camera_frames(camera, n=3, sleep_s=0.08):
    """丢弃旧帧，避免拿到头部上一个角度的缓存画面；取图失败只记录，不中断。"""
    for _ in range(n):
        safe_get_latest_image(camera, COLOR_CAM, retries=1, sleep_s=0.01, name="head_color/flush")
        safe_get_latest_image(camera, DEPTH_CAM, retries=1, sleep_s=0.01, name="head_depth/flush")
        time.sleep(sleep_s)

def refine_target_by_vision(camera, tf_obj, intr, offset, old_bp):
    """
    二次视觉修正：
    手臂慢速接近前，再拍一张图，重新识别铝型条，
    选择离旧目标最近的一根，重新计算 base_link 坐标。
    """
    print("    [视觉修正] 重新看一次料架位置...")

    try:
        flush_camera_frames(camera, n=3, sleep_s=0.08)

        img = safe_get_latest_image(camera, COLOR_CAM, retries=5, sleep_s=0.20, name="head_color/refine")
        bgr = decode_color(img)

        if bgr is None:
            print("    [视觉修正] 取图失败，沿用旧坐标")
            return None

        detections = detect_aluminum(bgr)

        os.makedirs(SAVE_DIR, exist_ok=True)
        save_path = f"{SAVE_DIR}/refine_{int(time.time())}.jpg"
        visualize_detections(bgr, detections, save_path)

        if not detections:
            print("    [视觉修正] 没检测到铝型条，沿用旧坐标")
            return None

        best = None
        best_score = 999.0

        for det in detections:
            d = get_valid_depth(det["cx"], det["cy"], camera)
            if d is None:
                continue

            bp = compute_base_pos(det["cx"], det["cy"], d, tf_obj, intr, offset)
            if bp is None:
                continue

            bx2, by2, bz2 = bp

            if bx2 > SAFE_X_MAX or bx2 < SAFE_X_MIN or bz2 < SAFE_Z_MIN or bz2 > SAFE_Z_MAX:
                continue

            dx = abs(bx2 - old_bp[0])
            dy = abs(by2 - old_bp[1])
            dz = abs(bz2 - old_bp[2])

            old_upper = old_bp[2] > 1.0
            new_upper = bz2 > 1.0
            row_penalty = 0.0 if old_upper == new_upper else 0.30

            score = dx + dy * 2.0 + dz * 1.5 + row_penalty

            if score < best_score:
                best_score = score
                best = (bp, d, det)

        if best is None:
            print("    [视觉修正] 没有合适目标，沿用旧坐标")
            return None

        bp2, d2, det2 = best
        print(f"    [视觉修正] 新坐标=({bp2[0]:.3f},{bp2[1]:.3f},{bp2[2]:.3f}) 深度={d2:.3f}")
        return best

    except Exception as e:
        print(f"    [视觉修正] 异常: {e}，沿用旧坐标")
        return None



def choose_valid_upper_target_after_straight(detections, camera, tf_obj, intr, offset):
    """
    直腰后选择上排目标：
      - 不再直接取最左侧/第一个框
      - 对所有上排候选逐个采深度、算 base_link
      - 跳过 depth 过小(挂钩/反光/边缘) 或坐标不合理的候选
      - 优先选择真实可抓的上排铝型条

    现场日志中 cx=199/200 深度约0.34m，是假边缘；
    cx=258/259 深度约0.68m，才是真上排目标。
    """
    if not detections:
        return None

    candidates = []
    # 先只保留上排像素候选；按置信度优先，不再按最左侧优先
    upper = [d for d in detections if d.get("cy", 999) < 180]
    upper.sort(key=lambda d: float(d.get("conf", 0.0)), reverse=True)

    for det in upper:
        if not _upper_conf_allowed_for_pick(det, context="upper_straight_redetect"):
            continue
        cx, cy = int(det["cx"]), int(det["cy"])
        d = get_valid_depth(cx, cy, camera)
        if d is None:
            print(f"  上排候选 像素({cx},{cy}) 深度采样失败，试下一个")
            continue

        # 上排真实铝型条通常在0.55~0.90m左右；0.34m这种多半是挂钩/边缘/反光
        if d < 0.50:
            print(f"  上排候选 像素({cx},{cy}) depth={d:.3f}m 过小，疑似边缘/挂钩/反光，跳过")
            continue

        bp = compute_base_pos(cx, cy, d, tf_obj, intr, offset)
        if bp is None:
            print(f"  上排候选 像素({cx},{cy}) TF计算失败，试下一个")
            continue

        bx, by, bz = bp
        if bx < SAFE_X_MIN or bx > SAFE_X_MAX or bz < 1.00 or bz > SAFE_Z_MAX:
            print(
                f"  上排候选 像素({cx},{cy}) base=({bx:.3f},{by:.3f},{bz:.3f}) "
                f"不在上排安全范围，跳过"
            )
            continue

        candidates.append((det, d, bp))

    if not candidates:
        print("  直腰后没有有效上排候选")
        return None

    # 优先抓左侧可达目标；如果想优先置信度，可改为按 conf
    candidates.sort(key=lambda x: x[0]["cx"])
    det, d, bp = candidates[0]
    print(
        f"  [上排目标筛选] 选择有效目标: conf={det['conf']:.2f} "
        f"像素({det['cx']},{det['cy']}) depth={d:.3f} "
        f"base=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f})"
    )
    return det, d, bp

def scan_detect_multi_angle(robot, camera, pick_count, scan_heads, conf, tag):
    """
    多角度扫描检测。
    返回: (detections, bgr, active_head)
    找到后保持当前头部角度，不回 HEAD_DOWN，保证像素和 TF 姿态一致。
    """
    for hi, hp in enumerate(scan_heads):
        print(f"    [{tag}] 头部角度 {hi+1}/{len(scan_heads)}: {hp} conf={conf:.2f}")
        robot.move_head_joint(hp, HEAD_VEL)
        time.sleep(1.0)

        flush_camera_frames(camera, n=4, sleep_s=0.08)

        img = safe_get_latest_image(camera, COLOR_CAM, retries=5, sleep_s=0.20, name=f"head_color/{tag}")
        bgr = decode_color(img)
        if bgr is None:
            print(f"    [{tag}] 取图失败")
            continue

        detections = detect_aluminum(bgr, conf=conf, min_area=YOLO_MIN_AREA)
        save_path = f"{SAVE_DIR}/{tag}_{pick_count+1}_{hi}_{int(time.time())}.jpg"
        visualize_detections(bgr, detections, save_path)

        if detections:
            print(f"    [{tag}] 找到 {len(detections)} 根，保持当前头部角度用于坐标计算: {hp}")
            return detections, bgr, hp[:]

    return [], None, None



# ════════════════════════════════════════
#  主流程
# ════════════════════════════════════════

def _assign_arm_with_deadzone(by):
    """
    普通左右手分配。
    中线区域返回 None，但 v18 不会丢弃目标，会进入中线抓取模式。
    """
    if by <= -HAND_Y_DEAD_ZONE:
        return "right"
    if by >= HAND_Y_DEAD_ZONE:
        return "left"
    return None


def _preferred_arm_for_center(by):
    """中线目标优先手：Y>=0 先左手，Y<0 先右手。"""
    return "left" if by >= 0 else "right"


def _other_arm(arm):
    return "right" if arm == "left" else "left"


def _is_target_blocked(det, round_idx):
    key = _target_key_from_det(det)
    blocks = getattr(run, "_blocked_targets", {})
    until = int(blocks.get(key, -1))
    if round_idx <= until:
        print(f"  [目标跳过] 像素({det.get('cx')},{det.get('cy')}) key={key} 临时跳过到第{until}轮")
        return True
    return False


def _pixel_dist_det(det_a, det_b):
    try:
        ax, ay = float(det_a.get("cx", 9999)), float(det_a.get("cy", 9999))
        bx, by = float(det_b.get("cx", -9999)), float(det_b.get("cy", -9999))
        return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    except Exception:
        return 99999.0


def _base_dist(bp_a, bp_b):
    try:
        return (
            (float(bp_a[0]) - float(bp_b[0])) ** 2
            + (float(bp_a[1]) - float(bp_b[1])) ** 2
            + (float(bp_a[2]) - float(bp_b[2])) ** 2
        ) ** 0.5
    except Exception:
        return 99999.0


def _cleanup_done_targets(round_idx):
    done = []
    for item in list(getattr(run, "_done_targets", [])):
        try:
            if int(item.get("until_round", -1)) >= int(round_idx):
                done.append(item)
        except Exception:
            pass
    run._done_targets = done


def _target_done_match_info(det, bp, round_idx):
    """
    返回与 done_targets 的最近匹配信息。
    None 表示没有命中冷却区。
    """
    _cleanup_done_targets(round_idx)
    best = None
    for item in list(getattr(run, "_done_targets", [])):
        old_det = item.get("det", {})
        old_bp = item.get("bp", None)
        p_dist = _pixel_dist_det(det, old_det)
        b_dist = _base_dist(bp, old_bp) if old_bp is not None else 99999.0
        hit = p_dist <= DONE_PIXEL_RADIUS or b_dist <= DONE_BASE_RADIUS
        if hit:
            info = {
                "item": item,
                "pixel_dist": p_dist,
                "base_dist": b_dist,
                "until_round": item.get("until_round"),
                "status": item.get("status"),
            }
            if best is None or min(p_dist / max(1, DONE_PIXEL_RADIUS), b_dist / max(1e-6, DONE_BASE_RADIUS)) < min(
                best["pixel_dist"] / max(1, DONE_PIXEL_RADIUS),
                best["base_dist"] / max(1e-6, DONE_BASE_RADIUS),
            ):
                best = info
    return best



def _should_regrab_lower_done(info, round_idx, context=""):
    """
    v63：下排最后一根防卡死。
    如果一个下排候选命中的是 probable_success / verified_with_neighbors 等软成功区域，
    说明它可能是最后一根或相邻料，不能无限冷却挡住。
    """
    if not LOWER_DONE_REGRAB_ENABLE or info is None:
        return False

    try:
        status = str(info.get("status", ""))
        if status not in LOWER_DONE_REGRAB_STATUSES:
            return False

        item = info.get("item", {}) or {}
        created_round = int(item.get("created_round", int(info.get("until_round", round_idx)) - DONE_SKIP_ROUNDS))
        age = int(round_idx) - created_round

        if age < int(LOWER_DONE_REGRAB_MIN_AGE_ROUNDS):
            return False

        # 单轮最多破例几次，避免一个坏框反复抢流程。
        key = int(round_idx)
        d = getattr(run, "_lower_done_regrab_round_counts", {})
        cnt = int(d.get(key, 0))
        if cnt >= int(LOWER_DONE_REGRAB_COUNT_LIMIT_PER_ROUND):
            return False
        d[key] = cnt + 1
        run._lower_done_regrab_round_counts = d

        run._lower_done_regrab_count = int(getattr(run, "_lower_done_regrab_count", 0)) + 1
        print(
            f"  [下排冷却解锁v63] 允许重抓软成功/邻近区域: "
            f"context={context} status={status} age={age}轮 "
            f"pixel_dist={float(info.get('pixel_dist', 0.0)):.1f}px "
            f"base_dist={float(info.get('base_dist', 0.0))*100:.1f}cm"
        )
        dashboard_update(
            state="running",
            step="lower_cooldown_regrab",
            flow_step="scan",
            message=f"下排冷却解锁：重新抓取疑似最后一根 ({status})",
            safety_mode="AUTO",
        )
        return True
    except Exception as e:
        print(f"  [下排冷却解锁v63] 判断异常: {e}")
        return False


def _is_target_done(det, bp, round_idx, allow_last_chance=False, row_name=None):
    """
    v45：success/suspected_success 后的区域冷却。
    - 半径比 v43/v44 更小，避免相邻料被误挡
    - 下排允许“距离足够远”的冷却候选破例抓
    """
    if allow_last_chance:
        return False

    info = _target_done_match_info(det, bp, round_idx)
    if info is None:
        return False

    p_dist = float(info["pixel_dist"])
    b_dist = float(info["base_dist"])

    if row_name == "下排":
        # v45：下排密集排布，相邻料距离可能只有 3~6cm。
        # 若距离已经超过更小的破例阈值，说明更像旁边另一根，不应被冷却挡掉。
        if p_dist >= DONE_LOWER_OVERRIDE_PIXEL_RADIUS and b_dist >= DONE_LOWER_OVERRIDE_BASE_RADIUS:
            run._done_override_count = int(getattr(run, "_done_override_count", 0)) + 1
            print(
                f"  [已处理冷却-破例] 下排候选距已处理区较远，允许抓取: "
                f"pixel_dist={p_dist:.1f}px base_dist={b_dist*100:.1f}cm "
                f"原status={info.get('status')}"
            )
            return False

        # v63：probable_success / with_neighbors 软成功区域再次出现时，允许重抓，
        # 避免“下排未知 -> 不抓下排也不抓上排”的死循环。
        if _should_regrab_lower_done(info, round_idx, context="normal_lower_select"):
            return False

    run._done_skip_count = int(getattr(run, "_done_skip_count", 0)) + 1
    if row_name == "下排":
        run._lower_done_blocked_count = int(getattr(run, "_lower_done_blocked_count", 0)) + 1
        run._last_lower_done_blocked_round = int(round_idx)

    print(
        f"  [已处理冷却] 跳过疑似已处理目标: "
        f"pixel_dist={p_dist:.1f}px base_dist={b_dist*100:.1f}cm "
        f"冷却到第{info.get('until_round')}轮 status={info.get('status')}"
    )
    return True


def _mark_done_target(det, bp, round_idx, status):
    try:
        # v63：probable_success 是软成功，只用于统计和短暂防重复，不应挡住下一轮下排最后一根。
        if str(status) == "probable_success":
            skip_rounds = int(DONE_PROBABLE_SKIP_ROUNDS)
        else:
            skip_rounds = int(DONE_SKIP_ROUNDS)

        item = {
            "det": dict(det) if det is not None else {},
            "bp": list(bp) if bp is not None else None,
            "created_round": int(round_idx),
            "until_round": int(round_idx) + skip_rounds,
            "status": status,
        }
        run._done_targets.append(item)
        print(
            f"  [已处理冷却] 记录目标 pixel=({item['det'].get('cx')},{item['det'].get('cy')}) "
            f"base={tuple(round(float(x), 3) for x in item['bp']) if item['bp'] else None} "
            f"status={status} 冷却{skip_rounds}轮，到第{item['until_round']}轮"
        )
    except Exception as e:
        print(f"  [已处理冷却] 记录失败: {e}")



def _inventory_slot_id(row_name, det, bp=None):
    """
    v64：粗粒度库存槽位ID。
    不是精确工装槽位，而是把 row + 像素/空间区域量化，用于发现重复计数、补料后复位和清空审计。
    """
    try:
        cx = int(det.get("cx", 0)) if det is not None else 0
        cy = int(det.get("cy", 0)) if det is not None else 0
        # 下排/上排在图像中左右顺序最稳定，先按 cx 分槽；baseY 作为辅助。
        px_slot = int(round(cx / max(1, INVENTORY_SLOT_GRID_PX)))
        if bp is not None:
            by = float(bp[1])
            y_slot = int(round(by / max(1e-6, INVENTORY_SLOT_BASE_Y_GRID_M)))
        else:
            y_slot = 0
        return f"{_row_en(row_name)}:px{px_slot}:y{y_slot}"
    except Exception:
        return f"{_row_en(row_name)}:unknown"


def _inventory_update_on_pick(row_name, det, bp, status, pick_idx):
    """
    v64：每次完成放箱后更新库存地图。
    目标：不再只靠 pick_count 当产量；记录每个区域被处理次数，发现同区重复计数风险。
    """
    if not INVENTORY_MAP_ENABLE:
        return None

    try:
        if not hasattr(run, "_inventory_slots"):
            run._inventory_slots = {}

        sid = _inventory_slot_id(row_name, det, bp)
        slot = run._inventory_slots.get(sid, {
            "row": row_name,
            "slot_id": sid,
            "attempts": 0,
            "success_like": 0,
            "last_status": "",
            "last_pick": 0,
            "last_pixel": None,
            "last_base": None,
            "history": [],
            "batch_id": int(getattr(run, "_batch_id", 1)),
        })

        slot["attempts"] = int(slot.get("attempts", 0)) + 1
        if status in ("success", "verified_success", "verified_success_with_neighbors", "probable_success", "suspected_success"):
            slot["success_like"] = int(slot.get("success_like", 0)) + 1
        slot["last_status"] = str(status)
        slot["batch_id"] = int(getattr(run, "_batch_id", 1))
        slot["last_pick"] = int(pick_idx)
        try:
            slot["last_pixel"] = [int(det.get("cx", -1)), int(det.get("cy", -1))]
        except Exception:
            slot["last_pixel"] = None
        try:
            slot["last_base"] = [round(float(bp[0]), 3), round(float(bp[1]), 3), round(float(bp[2]), 3)] if bp is not None else None
        except Exception:
            slot["last_base"] = None

        hist = list(slot.get("history", []))
        hist.append({
            "pick": int(pick_idx),
            "batch_id": int(getattr(run, "_batch_id", 1)),
            "status": str(status),
            "pixel": slot["last_pixel"],
            "base": slot["last_base"],
        })
        slot["history"] = hist[-8:]
        run._inventory_slots[sid] = slot

        repeat = int(slot["success_like"])
        if repeat >= INVENTORY_REPEAT_WARN_COUNT:
            run._inventory_repeat_warn_count = int(getattr(run, "_inventory_repeat_warn_count", 0)) + 1
            level = "硬警告" if repeat >= INVENTORY_REPEAT_HARD_WARN_COUNT else "提醒"
            print(
                f"  [库存地图v64-{level}] 同一槽位重复成功类计数: slot={sid} "
                f"success_like={repeat} attempts={slot['attempts']} last_status={status} "
                f"pixel={slot['last_pixel']} base={slot['last_base']}"
            )
            dashboard_update(
                state="running",
                step="inventory_repeat_warning",
                flow_step="verify",
                message=f"库存地图提醒：同一区域已处理 {repeat} 次，请关注是否补料或重复计数",
                inventory_warning={"slot": sid, "repeat": repeat, "status": status},
                safety_mode="AUTO",
            )
        elif INVENTORY_PRINT_EACH_PICK:
            print(f"  [库存地图v64] 更新 slot={sid} status={status} success_like={repeat}")

        return sid
    except Exception as e:
        print(f"  [库存地图v64] 更新失败: {e}")
        return None



def _inventory_is_slot_locked(row_name, det, bp, context="select"):
    """
    v72：库存地图参与决策。
    同一 batch 内同一槽位成功类次数 >= 阈值时，默认锁定，不再直接抓，避免重复计数。
    """
    if not INVENTORY_MAP_ENABLE or not INVENTORY_SLOT_LOCK_ENABLE:
        return False
    try:
        sid = _inventory_slot_id(row_name, det, bp)
        slot = (getattr(run, "_inventory_slots", {}) or {}).get(sid)
        if not slot:
            return False
        if int(slot.get("batch_id", getattr(run, "_batch_id", 1))) != int(getattr(run, "_batch_id", 1)):
            return False
        success_like = int(slot.get("success_like", 0))
        last_status = str(slot.get("last_status", ""))

        if INVENTORY_SLOT_LOCK_CONFIRMED_IMMEDIATE and last_status in ("verified_success", "verified_success_with_neighbors", "success", "success_by_gripper"):
            lock_threshold = 1
        elif last_status == "probable_success":
            lock_threshold = int(INVENTORY_SLOT_LOCK_PROBABLE_AFTER)
        else:
            lock_threshold = int(INVENTORY_SLOT_LOCK_SUCCESS_LIKE)

        if success_like >= int(INVENTORY_HARD_LOCK_SUCCESS_LIKE):
            lock_threshold = int(INVENTORY_HARD_LOCK_SUCCESS_LIKE)
        if success_like < lock_threshold:
            return False

        # v88：粗slot命中后，再看base距离和上次状态，避免误挡相邻真实料。
        if not _inventory_same_slot_should_block_v88(slot, last_status, bp, context):
            return False

        # probable_success 属于待复核，允许在低次数下做一次复查；达到阈值仍锁定。
        run._inventory_slot_filter_count = int(getattr(run, "_inventory_slot_filter_count", 0)) + 1
        _note_inventory_locked_candidate(context)
        if _force_inventory_review_exit_v88(context):
            return True
        if str(context) in ("final_pre_grasp_guard", "select", "scan_takeover", "lower_select", "upper_select"):
            run._inventory_slot_hard_block_count = int(getattr(run, "_inventory_slot_hard_block_count", 0)) + 1
        run._inventory_slot_lock_count = int(getattr(run, "_inventory_slot_lock_count", 0)) + 1
        trace_event("INVENTORY", f"SLOT_LOCKED_RECHECK：{sid}", level="WARN", slot=sid, success_like=success_like, last_status=last_status)
        print(
            f"  [库存锁定v73] slot={sid} success_like={success_like} last_status={last_status} "
            f"context={context}：同批次重复区域，跳过自动抓取，需补料新批次/人工复核"
        )
        dashboard_update(
            state="running",
            step="slot_locked_recheck",
            flow_step="select",
            message=f"SLOT_LOCKED_RECHECK：{sid} 同批次已处理 {success_like} 次，跳过重复抓取",
            inventory_slot=sid,
            final_state=getattr(run, "_task_final_state", "RUNNING"),
            safety_mode="AUTO",
        )
        return True
    except Exception as e:
        print(f"  [库存锁定v72] 判断异常: {e}")
        return False


def _inventory_summary_text():
    try:
        slots = getattr(run, "_inventory_slots", {}) or {}
        total_slots = len(slots)
        repeat_slots = [s for s in slots.values() if int(s.get("success_like", 0)) >= INVENTORY_REPEAT_WARN_COUNT]
        by_row = {}
        for s in slots.values():
            row = s.get("row", "unknown")
            by_row[row] = by_row.get(row, 0) + int(s.get("success_like", 0))
        return {
            "total_slots": total_slots,
            "repeat_slots": len(repeat_slots),
            "by_row": by_row,
            "repeat_slot_ids": [s.get("slot_id") for s in repeat_slots[:10]],
        }
    except Exception:
        return {"total_slots": 0, "repeat_slots": 0, "by_row": {}, "repeat_slot_ids": []}


def _print_inventory_summary():
    if not INVENTORY_MAP_ENABLE:
        return
    try:
        info = _inventory_summary_text()
        print(
            f"  [库存地图v64] 槽位统计: slots={info['total_slots']} "
            f"repeat_slots={info['repeat_slots']} by_row={info['by_row']} "
            f"repeat_ids={info['repeat_slot_ids']}"
        )
    except Exception as e:
        print(f"  [库存地图v64] 汇总失败: {e}")


def _score_lower_candidate(det, depth, bp):
    bx, by, bz = bp
    conf = float(det.get("conf", 0.0))
    cy = float(det.get("cy", 0.0))

    score = conf * 100.0

    if cy >= LOWER_MIN_CY_GOOD:
        score += 40.0
    else:
        score -= 45.0

    if LOWER_MIN_DEPTH_GOOD <= depth <= LOWER_MAX_DEPTH_GOOD:
        score += 35.0
    else:
        score -= 55.0

    if bz <= LOWER_MAX_Z_GOOD:
        score += 35.0
    else:
        score -= 60.0

    if abs(by) >= HAND_Y_DEAD_ZONE:
        score += 30.0
    else:
        score -= 80.0

    if conf < LOWER_MIN_CONF_GOOD:
        score -= 45.0

    return score


def choose_best_lower_target(detections, camera, tf_obj, intr, round_idx, ignore_blocked=False):
    """
    v25 下排目标选择：
    - 普通下排和中线下排统一进入候选池，不再“普通永远优先”
    - depth / baseX / baseZ 明显异常的下排候选直接跳过
    - 选择综合分最高的可信下排目标
    返回: det, depth, bp, arm, mode
    """
    lower = [d for d in detections if d.get("cy", 0) >= 150]
    if not lower:
        return None

    candidates = []

    for det in lower:
        if (not ignore_blocked) and _is_target_blocked(det, round_idx):
            continue

        cx, cy = int(det["cx"]), int(det["cy"])
        depth = get_valid_depth_for_det(det, camera, row_hint="lower")
        if depth is None:
            print(f"  [下排筛选] 像素({cx},{cy}) 深度失败，跳过")
            continue

        bp = compute_base_pos(cx, cy, depth, tf_obj, intr, CALIBRATION_OFFSET_L)
        if bp is None:
            print(f"  [下排筛选] 像素({cx},{cy}) TF失败，跳过")
            continue

        bx, by, bz = bp

        # v25：下排可信过滤，避免选到 depth≈0.52 / X≈0.43 这种假近点。
        if not (LOWER_DEPTH_TRUST_MIN <= depth <= LOWER_DEPTH_TRUST_MAX):
            print(
                f"  [下排筛选] 像素({cx},{cy}) depth={depth:.3f} "
                f"超出可信范围[{LOWER_DEPTH_TRUST_MIN:.2f},{LOWER_DEPTH_TRUST_MAX:.2f}]，跳过"
            )
            continue

        if not (LOWER_X_TRUST_MIN <= bx <= LOWER_X_TRUST_MAX and LOWER_Z_TRUST_MIN <= bz <= LOWER_Z_TRUST_MAX):
            print(
                f"  [下排筛选] 像素({cx},{cy}) base=({bx:.3f},{by:.3f},{bz:.3f}) "
                f"超出下排可信范围，跳过"
            )
            continue

        if not (SAFE_X_MIN < bx < SAFE_X_MAX and SAFE_Z_MIN < bz < SAFE_Z_MAX):
            print(f"  [下排筛选] 像素({cx},{cy}) base=({bx:.3f},{by:.3f},{bz:.3f}) 安全范围外，跳过")
            continue

        if (not ignore_blocked) and _inventory_is_slot_locked("下排", det, bp, context="lower_select"):
            continue

        if (not ignore_blocked) and _is_target_done(det, bp, round_idx, row_name="下排"):
            continue

        # v42：工业Y边界。极边缘目标不能直接硬抓，避免把运动控制拖入异常。
        if abs(by) > SAFE_Y_ABS_MAX_HARD:
            print(
                f"  [下排边缘保护] baseY={by:.3f} 超过硬边界 ±{SAFE_Y_ABS_MAX_HARD:.2f}，"
                f"不执行抓取，请人工/底盘调整后处理"
            )
            continue
        if abs(by) > SAFE_Y_ABS_MAX_NORMAL:
            print(
                f"  [下排边缘保护] baseY={by:.3f} 超过普通工业边界 ±{SAFE_Y_ABS_MAX_NORMAL:.2f}，"
                f"本轮跳过，避免极限姿态抓取"
            )
            continue

        arm = _assign_arm_with_deadzone(by)
        if arm is None:
            # v42：下排中线按 Y 符号和实测可达性动态分手。
            # 现场日志显示 Y≈-0.12 时左手横向对齐 20cm+，右手横向对齐约6cm，因此偏右中线交给右手。
            if by < LOWER_CENTER_RIGHT_Y_TH:
                arm = "right"
                print(f"  [下排分手] 中线偏右 Y={by:.3f}，优先右手，减少大跨度横移")
            else:
                arm = "left"
                print(f"  [下排分手] 中线偏左/居中 Y={by:.3f}，优先左手")
            mode = "center"
        else:
            mode = "normal"

        # v42：轻微右侧近中线，如果超过阈值也改右手；否则保持左手。
        if arm == "right" and -0.18 < by < 0.0:
            if by < LOWER_CENTER_RIGHT_Y_TH:
                print(f"  [下排分手] Y={by:.3f} 右侧近中线，保持右手，避免左手横向大跨距")
                mode = "center"
            else:
                print(f"  [下排分手] Y={by:.3f} 轻微右侧但接近中心，改用左手")
                arm = "left"
                mode = "center"

        # 可信评分：置信度 + 可达性 + 深度/X/Z合理性
        score = float(det.get("conf", 0.0)) * 100.0
        score += min(abs(by), 0.25) * 20.0
        score -= abs(depth - 0.90) * 55.0
        score -= abs(bx - 0.78) * 45.0
        score -= abs(bz - 0.84) * 35.0

        # 中线不是坏目标，不能永远排在普通后；但普通略加分
        if mode == "normal":
            score += 6.0
        else:
            score += 3.0

        if GHOST_GUARD_EXTENDED_ENABLE and _is_main_ghost_target(det, depth, bp, row_name="下排"):
            _handle_main_ghost_target(det, depth, bp, row_name="下排", context="lower_select")
            continue

        candidates.append((score, det, depth, bp, arm, mode))

        print(
            f"  [下排候选] {'中线' if mode == 'center' else '普通'} "
            f"conf={det['conf']:.2f} 像素({cx},{cy}) depth={depth:.3f} "
            f"base=({bx:.3f},{by:.3f},{bz:.3f}) arm={arm} score={score:.1f}"
        )

    if not candidates:
        print("  [下排筛选] 没有可信下排候选")
    if _maybe_inventory_locked_review_stop("no_candidate_after_inventory_filter"):
        return None
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    score, det, depth, bp, arm, mode = candidates[0]

    print(
        f"  [下排筛选] 选择{'中线' if mode == 'center' else '普通'}下排: "
        f"conf={det['conf']:.2f} 像素({det['cx']},{det['cy']}) "
        f"depth={depth:.3f} base=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f}) "
        f"arm={arm} score={score:.1f}"
    )
    return det, depth, bp, arm, mode



def _upper_conf_allowed_for_pick(det, context="upper"):
    """v69：上排低置信目标不直接抓，避免清空阶段假框导致无效动作。"""
    try:
        conf = float(det.get("conf", 0.0))
    except Exception:
        conf = 0.0
    if conf >= float(UPPER_STRICT_PICK_CONF):
        return True
    run._low_conf_upper_seen = int(getattr(run, "_low_conf_upper_seen", 0)) + 1
    print(
        f"  [低置信过滤v72] 上排候选 conf={conf:.3f} < {UPPER_STRICT_PICK_CONF:.3f}，"
        f"context={context}，只作为疑似目标，不进入抓取"
    )
    dashboard_update(
        state="running",
        step="low_conf_upper_filtered",
        flow_step="select",
        message=f"上排疑似目标置信度 {conf:.3f} 低于阈值，不执行抓取",
        safety_mode="AUTO",
    )
    return False


def choose_best_upper_target(detections, camera, tf_obj, intr, round_idx):
    """
    v18 上排目标选择：
    - 普通上排优先
    - 中线上排不再跳过：普通上排没有时必须尝试中线上排
    返回: det, depth, bp, arm, mode
    """
    upper = [d for d in detections if d.get("cy", 999) < 180]
    upper.sort(key=lambda d: float(d.get("conf", 0.0)), reverse=True)

    normal_candidates = []
    center_candidates = []

    for det in upper:
        if _is_target_blocked(det, round_idx):
            continue
        if not _upper_conf_allowed_for_pick(det, context="upper_select"):
            continue

        cx, cy = int(det["cx"]), int(det["cy"])
        depth = get_valid_depth_for_det(det, camera, row_hint="upper")
        if depth is None:
            print(f"  [上排筛选] 像素({cx},{cy}) 深度失败，试下一个")
            continue

        if depth < 0.50:
            print(f"  [上排筛选] 像素({cx},{cy}) depth={depth:.3f}m 过小，疑似挂钩/反光，试下一个")
            continue

        bp = compute_base_pos(cx, cy, depth, tf_obj, intr, CALIBRATION_OFFSET_L)
        if bp is None:
            print(f"  [上排筛选] 像素({cx},{cy}) TF失败，试下一个")
            continue

        bx, by, bz = bp

        if not (SAFE_X_MIN < bx < SAFE_X_MAX and 1.00 < bz < SAFE_Z_MAX):
            print(f"  [上排筛选] 像素({cx},{cy}) base=({bx:.3f},{by:.3f},{bz:.3f}) 不像上排，跳过")
            continue

        if _inventory_is_slot_locked("上排", det, bp, context="upper_select"):
            continue

        if _is_target_done(det, bp, round_idx, row_name="上排"):
            continue

        arm = _assign_arm_with_deadzone(by)
        score = float(det.get("conf", 0.0)) * 100.0 + abs(by) * 50.0
        # v24：上排候选增加 depth/X 合理性评分，避免 depth太近、X太靠后的候选抢目标。
        score -= abs(depth - UPPER_SCORE_IDEAL_DEPTH) * 60.0
        score -= abs(bx - UPPER_SCORE_IDEAL_X) * 45.0
        if depth < 0.60:
            score -= 15.0
        if bx < 0.56:
            score -= 10.0

        if arm is None:
            pref = _preferred_arm_for_center(by)
            center_candidates.append((score + 50.0, det, depth, bp, pref))
            print(
                f"  [上排中线] conf={det['conf']:.2f} 像素({cx},{cy}) "
                f"depth={depth:.3f} base=({bx:.3f},{by:.3f},{bz:.3f}) "
                f"优先{pref}手 score={score+50.0:.1f}"
            )
            continue

        normal_candidates.append((score, det, depth, bp, arm))
        print(
            f"  [上排筛选] conf={det['conf']:.2f} 像素({cx},{cy}) "
            f"depth={depth:.3f} base=({bx:.3f},{by:.3f},{bz:.3f}) arm={arm} score={score:.1f}"
        )

    if normal_candidates:
        normal_candidates.sort(key=lambda x: x[0], reverse=True)
        score, det, depth, bp, arm = normal_candidates[0]
        print(
            f"  [上排筛选] 选择普通上排: conf={det['conf']:.2f} 像素({det['cx']},{det['cy']}) "
            f"depth={depth:.3f} base=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f}) arm={arm} score={score:.1f}"
        )
        return det, depth, bp, arm, "normal"

    if center_candidates:
        center_candidates.sort(key=lambda x: x[0], reverse=True)
        score, det, depth, bp, arm = center_candidates[0]
        print(
            f"  [上排中线] 没有普通上排，选择中线上排: conf={det['conf']:.2f} "
            f"像素({det['cx']},{det['cy']}) depth={depth:.3f} "
            f"base=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f}) 优先{arm}手 score={score:.1f}"
        )
        return det, depth, bp, arm, "center"

    print("  [上排筛选] 没有有效上排候选")
    return None





def _scan_candidate_is_edge(det):
    try:
        cx = int(det.get("cx", 0))
        return cx <= LAST_SEARCH_EDGE_X_MARGIN or cx >= (640 - LAST_SEARCH_EDGE_X_MARGIN)
    except Exception:
        return False


def _has_consistent_scan_support(pool, chosen_bp, chosen_row):
    support = 0
    for c in pool:
        try:
            _, _, _, bp2, _, _, row2, _ = c
            if row2 != chosen_row:
                continue
            if _base_dist(chosen_bp, bp2) <= LAST_SEARCH_BASE_SIM_THRESH:
                support += 1
        except Exception:
            pass
    return support >= LAST_SEARCH_ALLOW_IF_POOL_GE


def _scan_candidate_score(det, depth, bp, row_name, mode):
    """v23 扫描候选评分：稳定/合理优先，避免远点/异常深度抢目标。"""
    bx, by, bz = bp
    conf = float(det.get("conf", 0.0))
    # v70_upper_low_conf_penalty：上排低置信候选仅用于疑似提示，不应在扫描接管中抢目标。
    if SCAN_UPPER_LOW_CONF_FILTER_ENABLE and row_name == "上排" and conf < float(UPPER_STRICT_PICK_CONF):
        return -1e6
    score = conf * 100.0

    if mode == "normal":
        score += 10.0

    if row_name == "上排":
        score -= abs(depth - 0.70) * 80.0
        score -= max(0.0, bx - 0.72) * 120.0
        score -= abs(bz - 1.24) * 45.0
    else:
        score -= abs(depth - 0.92) * 45.0
        score -= abs(bz - 0.85) * 35.0

    score += min(abs(by), 0.25) * 15.0
    return score


def _classify_scan_candidate_by_base(det, depth, bp, prefer_upper=False):
    """
    v23：扫描候选按 base_link 坐标分类，不再用像素 cy 判上下排。
    返回 (row_name, arm, mode, score) 或 None。
    """
    bx, by, bz = bp

    if bz > 1.0:
        row_name = "上排"
        if not (SCAN_UPPER_DEPTH_MIN <= depth <= SCAN_UPPER_DEPTH_MAX):
            print(f"  [扫描筛选] 上排候选 depth={depth:.3f} 超出可信范围 [{SCAN_UPPER_DEPTH_MIN:.2f},{SCAN_UPPER_DEPTH_MAX:.2f}]，跳过")
            return None
        if not (SCAN_UPPER_X_MIN <= bx <= SCAN_UPPER_X_MAX and SCAN_UPPER_Z_MIN <= bz <= SCAN_UPPER_Z_MAX):
            print(f"  [扫描筛选] 上排候选 base=({bx:.3f},{by:.3f},{bz:.3f}) 超出可信范围，跳过")
            return None
    else:
        row_name = "下排"
        if prefer_upper:
            print(f"  [扫描筛选] prefer_upper=True，忽略下排候选 base=({bx:.3f},{by:.3f},{bz:.3f})")
            return None
        if not (SCAN_LOWER_DEPTH_MIN <= depth <= SCAN_LOWER_DEPTH_MAX):
            print(f"  [扫描筛选] 下排候选 depth={depth:.3f} 超出可信范围 [{SCAN_LOWER_DEPTH_MIN:.2f},{SCAN_LOWER_DEPTH_MAX:.2f}]，跳过")
            return None
        if not (SCAN_LOWER_X_MIN <= bx <= SCAN_LOWER_X_MAX and SCAN_LOWER_Z_MIN <= bz <= SCAN_LOWER_Z_MAX):
            print(f"  [扫描筛选] 下排候选 base=({bx:.3f},{by:.3f},{bz:.3f}) 超出可信范围，跳过")
            return None

    arm = _assign_arm_with_deadzone(by)
    if arm is None:
        arm = _preferred_arm_for_center(by)
        mode = "center"
    else:
        mode = "normal"

    score = _scan_candidate_score(det, depth, bp, row_name, mode)
    return row_name, arm, mode, score



def _maybe_fast_scan_angles(angles, round_idx):
    """v71：首轮开场提速。弱候选开场时最多扫3个角度，避免展示时第一根等待太久。"""
    try:
        if FIRST_ROUND_FAST_SCAN_ENABLE and int(round_idx) <= 1:
            max_n = int(FIRST_ROUND_MAX_SCAN_ANGLES)
            if len(angles) > max_n:
                print(f"  [首轮提速v71] 多角度复查 {len(angles)} -> {max_n} 个角度，避免开场等待过长")
                return list(angles)[:max_n]
    except Exception:
        pass
    return angles


def scan_head_for_best_target(robot, camera, tf_obj, intr, round_idx, prefer_upper=False):
    """
    v23 头部多角度复查：
      - 按当前头部角度立刻取深度/TF，得到 base_link
      - 按 base Z 分类上/下排，禁止用 cy 判上下排
      - prefer_upper=True 时只返回上排目标
      - 过滤 depth/X/Z 异常候选，避免选到 depth≈0.99、X≈0.90 的远点
      - 返回 det, depth, bp, arm, mode, row_name
    """
    if not ENABLE_HEAD_MULTI_SCAN:
        return None

    print("  [多角度复查] 启动头部小范围扫描，按base坐标筛选可信目标")
    dashboard_update(state="running", step="multi_angle_scan", flow_step="scan", message="多角度复查中：正在扫描料架可信目标", safety_mode="AUTO")

    candidates = []

    for i, pose in enumerate(SCAN_HEAD_POSES, 1):
        try:
            print(f"    [多角度复查] 头部角度 {i}/{len(SCAN_HEAD_POSES)}: {pose}")
            robot.move_head_joint(pose, HEAD_VEL)
            time.sleep(SCAN_HEAD_WAIT)

            img = safe_get_latest_image(camera, COLOR_CAM, CAM_TIMEOUT, name=f"head_scan_{i}")
            bgr = decode_color(img)
            dets = detect_aluminum(bgr)

            if not dets:
                print("    [多角度复查] 当前角度未检测到候选")
                continue

            dets = sorted(dets, key=lambda d: float(d.get("conf", 0.0)), reverse=True)[:SCAN_MAX_EXTRA_TARGETS]
            print(f"    [多角度复查] 当前角度候选 {len(dets)} 个，逐个做深度/TF可信筛选")

            for det in dets:
                key = _target_key_from_det(det)
                if _is_target_blocked(det, round_idx):
                    if prefer_upper or bool(getattr(run, "_upper_only_mode", False)):
                        print(f"  [多角度复查] key={key} 虽在临时跳过表，但当前为清理阶段，仍尝试评估")
                    else:
                        continue

                cx, cy = int(det["cx"]), int(det["cy"])
                depth = get_valid_depth_for_det(det, camera, row_hint="upper" if prefer_upper else None)
                if depth is None:
                    print(f"  [扫描筛选] 像素({cx},{cy}) 深度失败，跳过")
                    continue

                bp = compute_base_pos(cx, cy, depth, tf_obj, intr, CALIBRATION_OFFSET_L)
                if bp is None:
                    print(f"  [扫描筛选] 像素({cx},{cy}) TF失败，跳过")
                    continue

                cls = _classify_scan_candidate_by_base(det, depth, bp, prefer_upper=prefer_upper)
                if cls is None:
                    continue

                row_name, arm, mode, score = cls
                bx, by, bz = bp
                if _is_target_done(det, bp, round_idx, row_name=row_name):
                    continue
                if GHOST_GUARD_EXTENDED_ENABLE and _is_main_ghost_target(det, depth, bp, row_name=row_name):
                    _handle_main_ghost_target(det, depth, bp, row_name=row_name, context="scan_takeover")
                    continue
                candidates.append((score, det, depth, bp, arm, mode, row_name, i))

                print(
                    f"  [扫描候选] {row_name} {'中线' if mode == 'center' else '普通'} "
                    f"conf={det['conf']:.2f} 像素({cx},{cy}) depth={depth:.3f} "
                    f"base=({bx:.3f},{by:.3f},{bz:.3f}) arm={arm} score={score:.1f}"
                )

            # v39：工业节拍早停。
            # 扫描至少完成前3个角度后，如果已经有足够高分可信候选，就不再扫满7个角度。
            if SCAN_EARLY_STOP_ENABLE and i >= SCAN_EARLY_STOP_MIN_ANGLE and candidates:
                if prefer_upper or bool(getattr(run, "_upper_only_mode", False)):
                    early_pool = [c for c in candidates if c[6] == "上排"]
                else:
                    lower_pool = [c for c in candidates if c[6] == "下排"]
                    early_pool = lower_pool if lower_pool else [c for c in candidates if c[6] == "上排"]

                if early_pool:
                    best_score = max(c[0] for c in early_pool)
                    if len(early_pool) >= SCAN_EARLY_STOP_MIN_CANDIDATES and best_score >= SCAN_EARLY_STOP_MIN_SCORE:
                        print(
                            f"  [多角度复查] 已有{len(early_pool)}个可信候选，"
                            f"最高分{best_score:.1f}，提前结束扫描提升节拍"
                        )
                        break

        except Exception as e:
            print(f"    [多角度复查] 当前角度异常，继续下一个: {e}")

    if not candidates:
        print("  [多角度复查] 所有角度都没有找到可信目标")
        return None

    if prefer_upper or bool(getattr(run, "_upper_only_mode", False)):
        pool = [c for c in candidates if c[6] == "上排"]
    else:
        lower_pool = [c for c in candidates if c[6] == "下排"]
        pool = lower_pool if lower_pool else [c for c in candidates if c[6] == "上排"]

    if not pool:
        print("  [多角度复查] 有候选但没有符合当前模式的目标")
        return None

    pool.sort(key=lambda x: x[0], reverse=True)
    score, det, depth, bp, arm, mode, row_name, angle_idx = pool[0]

    # v44：最后一根/低置信/边缘目标不能盲抓。
    # 如果置信度低或在图像边缘，必须有多角度一致性支持；否则返回 None 触发清空确认/人工确认。
    conf = float(det.get("conf", 0.0))
    risky_last_target = LAST_SEARCH_ENABLE and (
        conf < LAST_SEARCH_LOW_CONF or _scan_candidate_is_edge(det) or len(pool) <= 1
    )
    if risky_last_target:
        has_support = _has_consistent_scan_support(pool, bp, row_name)
        if conf < LAST_SEARCH_MIN_ACCEPT_CONF or not has_support:
            print(
                f"  [最后一根确认] 候选风险较高，暂不自动抓取: "
                f"conf={conf:.2f} edge={_scan_candidate_is_edge(det)} "
                f"support={has_support} pool={len(pool)}，请继续全局复查或人工确认"
            )
            return None
        else:
            print(
                f"  [最后一根确认] 低置信/边缘候选通过多角度一致性检查: "
                f"conf={conf:.2f} pool={len(pool)}"
            )

    print(
        f"  [多角度复查] 最终选择{row_name}{'中线' if mode == 'center' else '普通'}目标: "
        f"angle={angle_idx}/{len(SCAN_HEAD_POSES)} conf={det['conf']:.2f} "
        f"像素({det['cx']},{det['cy']}) depth={depth:.3f} "
        f"base=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f}) arm={arm} score={score:.1f}"
    )
    return det, depth, bp, arm, mode, row_name




def apply_scan_choice_posture(robot, scan_row_name):
    """
    v21：扫描结果接管目标后，只接管目标/坐标，不跳过身体姿态。
    - 扫描到上排：必须先直腰到 UPPER_PICK_BODY_POS，再用扫描时算好的 base 坐标抓
    - 扫描到下排：保持/回到弯腰抓料姿态，再用扫描时算好的 base 坐标抓
    """
    if scan_row_name == "上排":
        print("  [扫描接管] 扫描目标属于上排：先直腰，不重新检测，直接用扫描base坐标抓取")
        body_joint_move(
            robot,
            UPPER_PICK_BODY_POS,
            speed=BODY_SPEED_FAST_EMPTY,
            wait=WAIT_BODY_UPRIGHT,
            name="扫描上排-直腰",
            retry=2,
        )
    else:
        print("  [扫描接管] 扫描目标属于下排：保持/回到弯腰姿态，不重新检测，直接用扫描base坐标抓取")
        body_joint_move(
            robot,
            PICK_STANDBY_BODY_POS,
            speed=BODY_SPEED_FAST_EMPTY,
            wait=WAIT_BODY_STANDBY,
            name="扫描下排-弯腰",
            retry=2,
        )




def _bbox_area(b):
    try:
        x1, y1, x2, y2 = [float(v) for v in b]
        return max(1.0, (x2 - x1) * (y2 - y1))
    except Exception:
        return 1.0


def _center_distance_det(a, b):
    try:
        ax, ay = float(a.get("cx", -9999)), float(a.get("cy", -9999))
        bx, by = float(b.get("cx", 9999)), float(b.get("cy", 9999))
        return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
    except Exception:
        return 99999.0





def voice_say(text, level="info", force=False):
    """
    v54：语音提醒。优先使用 spd-say/espeak；没有语音工具时只打印日志。
    异步播放，不阻塞主动作链路。
    """
    try:
        if not bool(getattr(run, "_voice_enable", VOICE_ENABLE_DEFAULT)):
            print(f"  [语音关闭] {text}")
            return False

        now = time.time()
        last_t = float(getattr(run, "_last_voice_ts", 0.0))
        if (not force) and (now - last_t < VOICE_COOLDOWN_SEC):
            print(f"  [语音冷却] {text}")
            return False
        run._last_voice_ts = now

        print(f"  [语音提醒] {text}")

        import subprocess
        safe_text = str(text).replace('"', '\\"').replace("`", "")
        cmd = (
            f'if command -v spd-say >/dev/null 2>&1; then '
            f'  spd-say "{safe_text}"; '
            f'elif command -v espeak >/dev/null 2>&1; then '
            f'  espeak "{safe_text}"; '
            f'else '
            f'  exit 0; '
            f'fi'
        )
        subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception as e:
        print(f"  [语音提醒] 播放失败: {e}")
        return False


def _open_grippers_safe(robot):
    try:
        gripper_ctrl(robot, "left", 0.0)
        time.sleep(0.15)
    except Exception as e:
        print(f"  [补料安全] 左夹爪张开失败: {e}")
    try:
        gripper_ctrl(robot, "right", 0.0)
        time.sleep(0.15)
    except Exception as e:
        print(f"  [补料安全] 右夹爪张开失败: {e}")


def move_to_refill_safe_pose(robot):
    """
    v72：补料安全位闭环。
    - 修复旧版右臂回收变量未定义问题，统一使用 RETRACT_L / RETRACT_R。
    - 返回 SAFE_POSE_OK / SAFE_POSE_PARTIAL，补料完成按钮必须等 SAFE_POSE_OK 后才能生效。
    """
    print("  [补料安全v72] 进入补料安全位：双臂回收、腰部直腰、夹爪张开、头部回正")
    voice_say("机器人暂停，正在回安全位置，请勿靠近。", force=True)

    ok_left = ok_right = ok_body = ok_head = True

    try:
        ok_left = bool(joint_move(robot, "left", RETRACT_L, speed=REFILL_SAFE_ARM_SPEED, wait=WAIT_JOINT_RETURN, name="left补料安全回收", retry=2))
    except TypeError:
        # 兼容旧版 joint_move 签名不带 name
        try:
            ok_left = bool(joint_move(robot, "left", RETRACT_L, speed=REFILL_SAFE_ARM_SPEED, wait=WAIT_JOINT_RETURN, retry=2))
        except Exception as e:
            ok_left = False
            print(f"  [补料安全v72] 左臂回收异常: {e}")
    except Exception as e:
        ok_left = False
        print(f"  [补料安全v72] 左臂回收异常: {e}")

    try:
        ok_right = bool(joint_move(robot, "right", RETRACT_R, speed=REFILL_SAFE_ARM_SPEED, wait=WAIT_JOINT_RETURN, name="right补料安全回收", retry=2))
    except TypeError:
        try:
            ok_right = bool(joint_move(robot, "right", RETRACT_R, speed=REFILL_SAFE_ARM_SPEED, wait=WAIT_JOINT_RETURN, retry=2))
        except Exception as e:
            ok_right = False
            print(f"  [补料安全v72] 右臂回收异常: {e}")
    except Exception as e:
        ok_right = False
        print(f"  [补料安全v72] 右臂回收异常: {e}")

    try:
        ok_body = bool(body_joint_move(robot, UPRIGHT_BODY_POS, speed=BODY_SPEED_FAST_EMPTY, wait=WAIT_BODY_UPRIGHT, name="补料安全-直腰", retry=2))
    except Exception as e:
        ok_body = False
        print(f"  [补料安全v72] 腰部直腰异常: {e}")

    _open_grippers_safe(robot)

    try:
        robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
        time.sleep(0.2)
        ok_head = True
    except Exception as e:
        ok_head = False
        print(f"  [补料安全v72] 头部回正异常: {e}")

    safe_pose_ok = bool(ok_body and ok_head and (ok_left and ok_right if SAFE_POSE_REQUIRE_BOTH_ARMS else (ok_left or ok_right)))
    run._safe_pose_ok = safe_pose_ok
    run._safe_pose_detail = {
        "left": bool(ok_left),
        "right": bool(ok_right),
        "body": bool(ok_body),
        "head": bool(ok_head),
    }

    if safe_pose_ok:
        run._refill_state = "SAFE_TO_REFILL"
        print(f"  [补料安全v73] SAFE_POSE_OK：{run._safe_pose_detail}，可以补料")
        trace_event("SAFETY", "SAFE_POSE_OK：双臂/腰部/头部安全位确认", level="INFO", **run._safe_pose_detail)
        dashboard_update(
            state="paused",
            step="safe_pose_ok",
            flow_step="return",
            message="SAFE_POSE_OK：机器人已到安全补料位，可以人工补料",
            refill_state=run._refill_state,
            refill_can_done=True,
            safe_pose_ok=True,
            safe_pose_detail=run._safe_pose_detail,
            safety_mode="SAFE_TO_REFILL",
            force=True,
        )
        voice_say("设备已到安全补料位，可以补料。请不要触碰机器人本体。", force=True)
    else:
        run._refill_state = "SAFE_POSE_PARTIAL"
        print(f"  [补料安全v73] SAFE_POSE_PARTIAL：{run._safe_pose_detail}，禁止确认补料完成，请人工检查")
        alarm_event("SAFE_POSE_PARTIAL：安全位未完全到达，禁止补料完成", level="ALARM", module="SAFETY", **run._safe_pose_detail)
        dashboard_update(
            state="paused",
            step="safe_pose_partial",
            flow_step="return",
            message="SAFE_POSE_PARTIAL：安全位未完全到达，请人工检查，补料完成按钮已锁定",
            refill_state=run._refill_state,
            refill_can_done=False,
            safe_pose_ok=False,
            safe_pose_detail=run._safe_pose_detail,
            safety_mode="SAFE_POSE_PARTIAL",
            force=True,
        )
        voice_say("安全位置未完全到达，请人工检查。", force=True)

    return safe_pose_ok


def _ensure_refill_runtime():
    """v65：初始化补料/批次运行态。"""
    try:
        if not hasattr(run, "_batch_id"):
            run._batch_id = 1
        if not hasattr(run, "_refill_state"):
            run._refill_state = "AUTO"
        if not hasattr(run, "_refill_event_count"):
            run._refill_event_count = 0
        if not hasattr(run, "_refill_history"):
            run._refill_history = []
    except Exception:
        pass


def _write_flag_file(path, content="1"):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(str(content) + "\n")
        return True
    except Exception as e:
        print(f"  [补料API] 写入标志文件失败 {path}: {e}")
        return False


def _remove_flag_file(path):
    try:
        if os.path.exists(path):
            os.remove(path)
        return True
    except Exception as e:
        print(f"  [补料API] 删除标志文件失败 {path}: {e}")
        return False


def _archive_current_batch(reason="refill_done"):
    """v65：补料完成时归档当前批次库存地图和计数，便于复盘。"""
    if not REFILL_BATCH_ARCHIVE_ENABLE:
        return None
    try:
        os.makedirs(REFILL_ARCHIVE_DIR, exist_ok=True)
        _ensure_refill_runtime()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(REFILL_ARCHIVE_DIR, f"batch_{int(getattr(run, '_batch_id', 1)):03d}_{ts}.json")
        payload = {
            "script_version": SCRIPT_VERSION,
            "batch_id": int(getattr(run, "_batch_id", 1)),
            "reason": reason,
            "archived_at": datetime.now().isoformat(timespec="seconds"),
            "inventory": _inventory_summary_text(),
            "inventory_slots": getattr(run, "_inventory_slots", {}),
            "done_targets": getattr(run, "_done_targets", []),
            "blocked_targets": getattr(run, "_blocked_targets", {}),
            "success_count": int(getattr(run, "_success_count", 0)),
            "suspected_success_count": int(getattr(run, "_suspected_success_count", 0)),
            "fail_count": int(getattr(run, "_fail_count", 0)),
            "cycle_times": getattr(run, "_cycle_times", []),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"  [批次管理v65] 已归档当前批次: {path}")
        return path
    except Exception as e:
        print(f"  [批次管理v65] 归档失败: {e}")
        return None


def _reset_for_new_batch(reason="refill_done"):
    """
    v65：补料完成后开始新批次。
    清空库存地图、done冷却、临时失败目标、artifact计数，避免把新料当旧槽位重复抓。
    """
    try:
        _ensure_refill_runtime()
        old_batch = int(getattr(run, "_batch_id", 1))
        archive_path = _archive_current_batch(reason=reason)

        if REFILL_RESET_INVENTORY_ON_DONE:
            run._inventory_slots = {}
            run._inventory_repeat_warn_count = 0

        if REFILL_RESET_DONE_TARGETS_ON_DONE:
            run._done_targets = []
            run._blocked_targets = {}
            run._target_fail_counts = {}
            run._pending_target = None
            run._lower_done_regrab_round_counts = {}
            run._lower_done_regrab_count = 0
            run._lower_unknown_streak = 0

        if REFILL_RESET_ARTIFACTS_ON_DONE:
            run._artifact_depth_fail_counts = {}
            run._artifact_ignore_count = 0
            run._lower_inventory_artifact_counts = {}
            run._lower_inventory_artifact_ignore_count = 0

        run._clear_empty_rounds = 0
        run._uncertain_clear_rounds = 0
        run._clear_status_last = ""
        run._upper_only_mode = False
        run._no_lower_streak = 0
        run._upper_posture_checked_this_round = False
        run._last_return_ok = True

        run._batch_id = old_batch + 1
        run._refill_event_count = int(getattr(run, "_refill_event_count", 0)) + 1
        event = {
            "old_batch": old_batch,
            "new_batch": int(run._batch_id),
            "reason": reason,
            "archive": archive_path,
            "time": datetime.now().isoformat(timespec="seconds"),
        }
        hist = list(getattr(run, "_refill_history", []))
        hist.append(event)
        run._refill_history = hist[-20:]

        print(
            f"  [批次管理v65] 补料完成：batch {old_batch} -> {run._batch_id}，"
            "库存地图/冷却区/假框计数已重置"
        )
        dashboard_update(
            state="running",
            step="batch_started",
            flow_step="scan",
            message=f"补料完成，开始新批次 batch={run._batch_id}",
            batch_id=int(run._batch_id),
            refill_state="DONE_NEW_BATCH",
            refill_event=event,
            inventory=_inventory_summary_text(),
            safety_mode="AUTO",
            force=True,
        )
        return True
    except Exception as e:
        print(f"  [批次管理v65] 新批次重置失败: {e}")
        dashboard_update(state="fault", step="batch_reset_failed", message=f"批次重置失败: {e}", safety_mode="FAULT", force=True)
        return False


def _dashboard_refill_action(action):
    """
    v65：Dashboard补料按钮动作。
    用 GET API 即可，方便电视浏览器/触摸屏调用。
    """
    _ensure_refill_runtime()
    action = str(action or "").strip().lower()
    print(f"  [补料API] 收到请求 action={action}")

    if action in ("request", "pause"):
        if REFILL_TRANSACTION_ENABLE:
            rid = _create_refill_transaction("ui_api_request")
        else:
            rid = ""
            _write_flag_file(REFILL_PAUSE_FILE, f"requested_at={datetime.now().isoformat(timespec='seconds')}")
        run._refill_state = "REQUESTED"
        print(f"  [补料API] UI申请补料：已创建暂停文件，request_id={rid}，主循环将在安全点暂停")
        trace_event("SAFETY", "UI申请补料：当前动作完成后进入安全位", level="WARN")
        _latch_refill_request(f"ui_api_request:{rid}")
        dashboard_update(
            state="running",
            step="refill_requested",
            flow_step="return",
            message="UI已申请补料：机器人将在当前动作结束后进入安全补料位",
            refill_state=run._refill_state,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="REFILL_REQUESTED",
            force=True,
        )
        return {"ok": True, "action": action, "request_id": _current_refill_request_id(), "refill_state": run._refill_state, "safe_pose_ok": bool(getattr(run, "_safe_pose_ok", False)), "batch_id": int(getattr(run, "_batch_id", 1))}

    if action in ("done", "finish"):
        current_state = str(getattr(run, "_refill_state", "AUTO"))
        # v72：工业安全联锁。必须 SAFE_TO_REFILL 且 SAFE_POSE_OK 才允许确认补料完成。
        safe_pose_ok = bool(getattr(run, "_safe_pose_ok", False))
        if (REFILL_DONE_REQUIRES_SAFE_TO_REFILL and current_state != "SAFE_TO_REFILL") or (REFILL_DONE_REQUIRES_SAFE_POSE_OK and not safe_pose_ok):
            msg = f"补料完成被拒绝：当前状态={current_state} safe_pose_ok={safe_pose_ok}，必须等待 SAFE_POSE_OK / SAFE_TO_REFILL 后才能确认"
            print(f"  [补料API-联锁v83W] {msg}")
            if REFILL_DONE_REJECT_CLEARS_STALE_DONE:
                _remove_flag_file(REFILL_DONE_FILE)
                print("  [补料事务v84] 补料完成被拒绝，已清理非法/过早 REFILL_DONE 信号")
            alarm_event(msg, level="ALARM", module="SAFETY")
            dashboard_update(
                state="running" if current_state == "AUTO" else "paused",
                step="refill_done_rejected",
                flow_step="return",
                message=msg,
                refill_state=current_state,
                batch_id=int(getattr(run, "_batch_id", 1)),
                safety_mode="REFILL_INTERLOCK",
                force=True,
            )
            return {"ok": False, "action": action, "error": msg, "refill_state": current_state, "safe_pose_ok": bool(getattr(run, "_safe_pose_ok", False)), "batch_id": int(getattr(run, "_batch_id", 1))}

        _write_flag_file(REFILL_DONE_FILE, f"request_id={_current_refill_request_id()}\ndone_at={datetime.now().isoformat(timespec='seconds')}")
        # v69：由安全暂停等待循环统一删除 PAUSE_REFILL，避免提前恢复。
        run._refill_state = "DONE_SIGNAL"
        print("  [补料API] UI确认补料完成：已创建REFILL_DONE，等待安全流程恢复")
        trace_event("SAFETY", "UI确认补料完成：准备归档批次并恢复", level="INFO")
        dashboard_update(
            state="paused",
            step="refill_done_signal",
            flow_step="scan",
            message="UI已确认补料完成：系统将归档批次并恢复运行",
            refill_state=run._refill_state,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="REFILL_DONE",
            force=True,
        )
        return {"ok": True, "action": action, "refill_state": run._refill_state, "batch_id": int(getattr(run, "_batch_id", 1))}

    if action in ("retry_safe", "retry", "safe"):
        _write_flag_file(REFILL_RETRY_SAFE_FILE, f"retry_at={datetime.now().isoformat(timespec='seconds')}")
        run._refill_state = "RETRY_SAFE_REQUESTED"
        run._safe_pose_ok = False
        msg = "已请求重新进入安全位：系统将再次回收双臂、直腰、张开夹爪"
        print(f"  [补料API] {msg}")
        trace_event("SAFETY", msg, level="WARN")
        dashboard_update(
            state="paused",
            step="retry_safe_requested",
            flow_step="return",
            message=msg,
            refill_state=run._refill_state,
            refill_can_done=False,
            safe_pose_ok=False,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="RETRY_SAFE_REQUESTED",
            force=True,
        )
        return {"ok": True, "action": action, "refill_state": run._refill_state, "safe_pose_ok": False, "batch_id": int(getattr(run, "_batch_id", 1))}

    if action in ("resume",):
        # resume 作为兜底：如果现场已经确认安全，可删除暂停文件恢复。
        _remove_flag_file(REFILL_PAUSE_FILE)
        run._refill_state = "RESUME_SIGNAL"
        print("  [补料API] UI继续运行：已删除PAUSE_REFILL")
        dashboard_update(
            state="running",
            step="resume_signal",
            flow_step="scan",
            message="UI已请求继续运行",
            refill_state=run._refill_state,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="RESUME_SIGNAL",
            force=True,
        )
        return {"ok": True, "action": action, "refill_state": run._refill_state, "batch_id": int(getattr(run, "_batch_id", 1))}

    if action in ("cancel",):
        _remove_flag_file(REFILL_PAUSE_FILE)
        _remove_flag_file(REFILL_DONE_FILE)
        _write_flag_file(REFILL_CANCEL_FILE, f"cancel_at={datetime.now().isoformat(timespec='seconds')}")
        run._refill_state = "CANCELLED"
        print("  [补料API] UI取消补料请求")
        trace_event("SAFETY", "UI取消补料请求：不切换批次", level="WARN")
        dashboard_update(
            state="running",
            step="refill_cancelled",
            flow_step="scan",
            message="补料请求已取消",
            refill_state=run._refill_state,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="AUTO",
            force=True,
        )
        return {"ok": True, "action": action, "refill_state": run._refill_state, "batch_id": int(getattr(run, "_batch_id", 1))}

    return {"ok": False, "error": f"unknown action: {action}", "allowed": ["request", "done", "retry_safe", "resume", "cancel"]}


def handle_refill_pause_if_needed(robot, camera=None, force=False):
    if _force_clean_consumed_refill_signal("handle_refill_entry"):
        return False
    if _clean_unknown_or_consumed_pause_v89("handle_refill_entry"):
        return False

    """
    v54：补料安全暂停文件机制。
      touch /data/robot_test/PAUSE_REFILL   触发补料暂停
      rm -f /data/robot_test/PAUSE_REFILL   补料完成，倒计时恢复
    """
    try:
        enabled = bool(getattr(run, "_refill_safe_enable", REFILL_SAFE_ENABLE_DEFAULT))
    except Exception:
        enabled = REFILL_SAFE_ENABLE_DEFAULT

    if not enabled:
        return False

    if (not force) and (not os.path.exists(REFILL_PAUSE_FILE)):
        return False

    if REFILL_STALE_PAUSE_IGNORE_IF_CONSUMED and os.path.exists(REFILL_PAUSE_FILE) and _is_refill_request_consumed(_current_refill_request_id()):
        print("  [补料事务v84] 发现已消费 request_id 的残留 PAUSE_REFILL，直接清理，不再进入安全位")
        _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=False)
        _clear_refill_latch_after_resume()
        return False

    if _precheck_stale_refill_before_safe_move():
        return False

    _ensure_refill_runtime()
    run._refill_pause_count = int(getattr(run, "_refill_pause_count", 0)) + 1
    run._refill_state = "MOVING_TO_SAFE"

    print("\n" + "!" * 60)
    refill_pause_t0 = time.time()
    # refill_pause_t0_v81
    print("  [补料安全] 检测到补料暂停请求")
    print(f"  [补料安全] 暂停文件: {REFILL_PAUSE_FILE}")
    dashboard_update(
        state="paused",
        step="refill_safe_pause",
        flow_step="return",
        message="补料请求已收到：机器人正在进入安全补料位",
        refill_state=run._refill_state,
        batch_id=int(getattr(run, "_batch_id", 1)),
        safety_mode="PAUSE_FOR_REFILL",
        force=True,
    )
    print("!" * 60)

    safe_pose_ok = move_to_refill_safe_pose(robot)
    if safe_pose_ok:
        run._refill_state = "SAFE_TO_REFILL"
        dashboard_update(
            state="paused",
            step="safe_to_refill",
            flow_step="return",
            message="机器人已到安全位，可以补料。完成后请点击 UI 的“补料完成”。",
            refill_state=run._refill_state,
            refill_can_done=True,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="SAFE_TO_REFILL",
            force=True,
        )
        voice_say("机器人已进入安全补料位，可以补料。补料完成后请点击补料完成。", force=True)
    else:
        run._refill_state = "SAFE_POSE_PARTIAL"
        dashboard_update(
            state="paused",
            step="safe_pose_partial",
            flow_step="return",
            message="SAFE_POSE_PARTIAL：安全位未完全到达，请人工检查或取消补料",
            refill_state=run._refill_state,
            refill_can_done=False,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="SAFE_POSE_PARTIAL",
            force=True,
        )

    # v69：等待 UI 点击“补料完成”。进入安全位后只低频打印/语音，避免工业现场刷屏和频繁播报。
    wait_start_ts = time.time()
    last_wait_log_ts = 0.0
    last_wait_voice_ts = 0.0
    while os.path.exists(REFILL_PAUSE_FILE) and not os.path.exists(REFILL_DONE_FILE):
        now = time.time()

        if os.path.exists(REFILL_RETRY_SAFE_FILE):
            _remove_flag_file(REFILL_RETRY_SAFE_FILE)
            print("  [补料安全v73] 收到重新进入安全位请求")
            trace_event("SAFETY", "重新进入安全位：再次执行双臂回收/直腰/夹爪张开", level="WARN")
            safe_pose_ok = move_to_refill_safe_pose(robot)

        current_refill_state = str(getattr(run, "_refill_state", "AUTO"))
        current_safe_ok = bool(getattr(run, "_safe_pose_ok", False))

        if now - last_wait_log_ts >= float(REFILL_WAIT_LOG_INTERVAL_SEC):
            if current_safe_ok and current_refill_state == "SAFE_TO_REFILL":
                print(f"  [补料安全] SAFE_TO_REFILL 等待补料完成 {now-wait_start_ts:.1f}s。UI点击“补料完成”")
            else:
                print(f"  [补料安全v73] SAFE_POSE_PARTIAL 等待处理 {now-wait_start_ts:.1f}s。请点击“重新进入安全位”或“取消补料”")
            last_wait_log_ts = now

        if now - last_wait_voice_ts >= float(REFILL_WAIT_VOICE_INTERVAL_SEC):
            if current_safe_ok and current_refill_state == "SAFE_TO_REFILL":
                voice_say("设备已在安全补料位。补料完成后请点击补料完成。")
            else:
                voice_say("安全位置未完全到达，请检查机器人姿态，或点击重新进入安全位。")
            last_wait_voice_ts = now

        dashboard_update(
            state="paused",
            step="safe_to_refill" if current_safe_ok else "safe_pose_partial",
            flow_step="return",
            message="SAFE_TO_REFILL：等待人工补料完成确认" if current_safe_ok else "SAFE_POSE_PARTIAL：安全位未完成，请重新进入安全位或取消补料",
            refill_state=current_refill_state,
            refill_can_done=bool(current_safe_ok and current_refill_state == "SAFE_TO_REFILL"),
            safe_pose_ok=current_safe_ok,
            safe_pose_detail=getattr(run, "_safe_pose_detail", {}),
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="SAFE_TO_REFILL" if current_safe_ok else "SAFE_POSE_PARTIAL",
            force=True,
        )
        time.sleep(1.0)

    if os.path.exists(REFILL_CANCEL_FILE):
        print("  [补料安全v83W] 补料请求已取消：不归档、不切换batch，恢复自动运行")
        _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=True)
        run._refill_state = "AUTO"
        run._safe_pose_ok = False
        _clear_refill_latch_after_resume()
        dashboard_update(
            state="running",
            step="refill_cancelled_resume",
            flow_step="scan",
            message="补料请求已取消，未切换批次，恢复自动运行",
            refill_state=run._refill_state,
            refill_can_done=False,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="AUTO",
            force=True,
        )
        return True

    if not _accept_refill_done_signal():
        print("  [补料事务v84] 没有可消费的补料完成事务，清理残留并恢复")
        _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=False)
        _clear_refill_latch_after_resume()
        run._refill_state = "AUTO"
        run._safe_pose_ok = False
        return True

    rid = _current_refill_request_id()
    if not _batch_debounce_allows_refill():
        print(f"  [补料事务v84] 忽略重复补料完成 request_id={rid}")
        _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=False)
        _clear_refill_latch_after_resume()
        run._refill_state = "AUTO"
        run._safe_pose_ok = False
        return True

    print(f"  [补料安全] 收到补料完成信号 request_id={rid}，准备归档批次并恢复运行")
    voice_say("补料完成，请离开工作区域，机器人即将恢复运行。", force=True)
    _mark_refill_request_consumed(rid)

    # v84：先清掉 PAUSE/REFILL_DONE，再做批次归档，避免下一轮抢先看到旧 PAUSE_REFILL。
    if REFILL_CLEAN_BEFORE_BATCH_RESET:
        _clear_all_refill_files_final('before_batch_reset_after_consumed')
        print("  [补料事务v89] 已在批次归档前彻底清理 PAUSE/REFILL_DONE/JSON 残留")

    # 补料完成：归档旧批次、清空库存/冷却/假框，并开始新批次。
    _reset_for_new_batch(reason=f"ui_refill_done:{rid}")

    if REFILL_CLEAN_BEFORE_RESUME_COUNTDOWN:
        _clear_all_refill_files_final('before_resume_countdown')
        print("  [补料事务v89] 恢复倒计时前再次彻底清理补料事务")

    run._refill_state = "RESUME_COUNTDOWN"
    for n in range(int(REFILL_RESUME_COUNTDOWN), 0, -1):
        print(f"  [补料安全] 恢复倒计时 {n}")
        dashboard_update(
            state="paused",
            step="resume_countdown",
            flow_step="scan",
            message=f"补料完成，恢复倒计时 {n}",
            refill_state=run._refill_state,
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode="RESUME_COUNTDOWN",
            force=True,
        )
        voice_say(str(n), force=True)
        time.sleep(1.0)

    if REFILL_CLEAN_AFTER_RESUME_COUNTDOWN:
        _clear_all_refill_files_final('after_resume_countdown')
        print("  [补料事务v89] 恢复倒计时结束后彻底清理补料事务，防止下一轮误触发")
    run._refill_state = "AUTO"
    run._safe_pose_ok = False
    try:
        pause_dt = max(0.0, time.time() - refill_pause_t0)
        run._refill_pause_total_s = float(getattr(run, "_refill_pause_total_s", 0.0)) + pause_dt
        print(f"  [补料安全v81] 本次人工补料/暂停耗时 {pause_dt:.1f}s，累计 {run._refill_pause_total_s:.1f}s")
        trace_event("SAFETY", f"Refill pause time {pause_dt:.1f}s", level="INFO", pause_s=pause_dt)
    except Exception:
        pass
    print("  [补料安全] 恢复自动运行")
    dashboard_update(
        state="running",
        step="resume",
        flow_step="scan",
        message=f"机器人恢复自动运行，当前批次 batch={getattr(run, '_batch_id', 1)}",
        refill_state=run._refill_state,
        batch_id=int(getattr(run, "_batch_id", 1)),
        safety_mode="AUTO",
        force=True,
    )
    voice_say("机器人恢复自动运行，请注意安全。", force=True)

    try:
        run._pending_target = None
        run._upper_posture_checked_this_round = False
        run._last_return_ok = True
    except Exception:
        pass

    return True


def save_drop_debug_image(camera, pick_id, row_name, arm, status="after_drop"):
    """
    v54：放箱后保存图片，用于判断是否放进箱内/是否偏箱外。
    """
    if not DROP_DEBUG_SAVE_IMAGES:
        return None

    try:
        os.makedirs(DROP_DEBUG_DIR, exist_ok=True)
        img = safe_get_latest_image(camera, COLOR_CAM, retries=4, sleep_s=0.12, name="drop_debug")
        bgr = decode_color(img)
        if bgr is None:
            print("  [放箱调试图] 图像无效，未保存")
            return None

        canvas = bgr.copy()
        row_label = _row_en(row_name) if "row_name" else _safe_file_part(row_name)
        arm_label = _arm_en(arm) if "arm" else _safe_file_part(arm)

        label = f"{SCRIPT_VERSION} drop pick={pick_id} row={row_label} arm={arm_label} status={status}"
        _draw_label(canvas, label, (10, 24), (255, 255, 255), scale=0.55, thickness=1)
        _draw_label(canvas, "drop debug: check whether part is inside box", (10, 48), (255, 255, 255), scale=0.52, thickness=1)

        fname = f"{SCRIPT_VERSION}_pick{int(pick_id):03d}_{row_label}_{arm_label}_{_safe_file_part(status)}.jpg"
        path = os.path.join(DROP_DEBUG_DIR, fname)
        ok = cv2.imwrite(path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(VERIFY_DEBUG_JPEG_QUALITY)])
        if ok:
            dashboard_publish_image(path, "latest_drop.jpg")
            print(f"  [放箱调试图] 已保存: {path}")
            return path
        print(f"  [放箱调试图] 保存失败: {path}")
    except Exception as e:
        print(f"  [放箱调试图] 保存异常: {e}")
    return None



# ════════════════════════════════════════
#  v55 Dashboard / 大屏展示接口
# ════════════════════════════════════════

def _dashboard_enabled():
    try:
        return bool(getattr(run, "_dashboard_enable", DASHBOARD_ENABLE_DEFAULT))
    except Exception:
        return DASHBOARD_ENABLE_DEFAULT



def startup_self_check():
    """
    v56：启动自检。展示版不能等到第1轮才因为模型缺失崩溃。
    检查模型文件、Dashboard目录等关键资源。
    """
    ok = True
    messages = []

    try:
        model_path = os.path.abspath(YOLO_MODEL_PATH)
        if not os.path.exists(model_path):
            ok = False
            messages.append(f"MODEL_MISSING: {model_path}")
        else:
            size_mb = os.path.getsize(model_path) / 1024 / 1024
            if size_mb < 1.0:
                ok = False
                messages.append(f"MODEL_TOO_SMALL: {model_path} size={size_mb:.2f}MB")
            else:
                messages.append(f"MODEL_OK: {model_path} size={size_mb:.1f}MB")
    except Exception as e:
        ok = False
        messages.append(f"MODEL_CHECK_EXCEPTION: {e}")

    try:
        if DASHBOARD_ENABLE_DEFAULT:
            os.makedirs(DASHBOARD_DIR, exist_ok=True)
            test_path = os.path.join(DASHBOARD_DIR, ".write_test")
            with open(test_path, "w", encoding="utf-8") as f:
                f.write("ok")
            try:
                os.remove(test_path)
            except Exception:
                pass
            messages.append(f"DASHBOARD_DIR_OK: {DASHBOARD_DIR}")
    except Exception as e:
        ok = False
        messages.append(f"DASHBOARD_DIR_ERROR: {e}")

    if ok:
        print("  [启动自检] 通过")
        for m in messages:
            print(f"    [启动自检] {m}")
        try:
            dashboard_update(
                state="ready",
                step="self_check_ok",
                flow_step="scan",
                message="Startup self-check passed.",
                safety_mode="READY",
                self_check=messages,
                force=True,
            )
        except Exception:
            pass
    else:
        print("  [启动自检] 失败")
        for m in messages:
            print(f"    [启动自检] {m}")
        try:
            dashboard_update(
                state="fault",
                step="startup_self_check_failed",
                flow_step="scan",
                message="Startup self-check failed. " + " | ".join(messages),
                safety_mode="FAULT_MODEL_OR_CONFIG",
                self_check=messages,
                force=True,
            )
        except Exception:
            pass

    return ok, messages



def prepare_minth_logo_transparent():
    """
    v71：把上传的Logo深色/黑色底自动透明化。
    目标：大屏Header里只保留蓝色椭圆和白色线条，不再出现黑色矩形贴片。
    """
    try:
        if not LOGO_AUTO_TRANSPARENT_ENABLE:
            return MINTH_LOGO_DATA_URI

        import base64 as _b64
        try:
            from PIL import Image
        except Exception:
            # 没有PIL就退回原图，UI仍然可用。
            return MINTH_LOGO_DATA_URI

        src_bytes = None
        if str(MINTH_LOGO_DATA_URI).startswith("data:image"):
            src_bytes = _b64.b64decode(str(MINTH_LOGO_DATA_URI).split(",", 1)[1])
        else:
            return MINTH_LOGO_DATA_URI

        import io
        img = Image.open(io.BytesIO(src_bytes)).convert("RGBA")
        px = img.load()
        w, h = img.size
        thr = int(LOGO_DARK_ALPHA_THRESHOLD)

        for y in range(h):
            for x in range(w):
                r, g, b, a = px[x, y]
                # 把接近黑色/深灰的背景变透明，保留蓝色和白色标识。
                if a > 0 and max(r, g, b) <= thr:
                    px[x, y] = (r, g, b, 0)

        # 裁掉透明边缘，让Logo和标题更贴合。
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)

        os.makedirs(os.path.dirname(LOGO_TRANSPARENT_FILE), exist_ok=True)
        img.save(LOGO_TRANSPARENT_FILE, "PNG")

        buf = io.BytesIO()
        img.save(buf, "PNG")
        data = _b64.b64encode(buf.getvalue()).decode("ascii")
        print(f"  [Dashboard] Logo透明融合图已生成: {LOGO_TRANSPARENT_FILE}")
        return "data:image/png;base64," + data
    except Exception as e:
        print(f"  [Dashboard] Logo透明融合处理失败，使用原Logo: {e}")
        return MINTH_LOGO_DATA_URI


def dashboard_init_files():
    """创建 Dashboard 目录和默认页面。"""
    if not _dashboard_enabled():
        return
    try:
        os.makedirs(DASHBOARD_DIR, exist_ok=True)
        html_path = os.path.join(DASHBOARD_DIR, "index.html")
        if DASHBOARD_OVERWRITE_INDEX or (not os.path.exists(html_path)):
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(DASHBOARD_HTML.replace("__MINTH_LOGO__", prepare_minth_logo_transparent()))
        dashboard_update(
            state="initializing",
            step="system_boot",
            message="G2 industrial picking dashboard initializing",
            safety_mode="INIT",
            force=True,
        )
        print(f"  [Dashboard] 页面目录: {DASHBOARD_DIR}")
        print(f"  [Dashboard] 电视访问: http://机器人IP:{DASHBOARD_PORT}/")
        print(f"  [Dashboard] 实时状态API: http://机器人IP:{DASHBOARD_PORT}/api/status")
        print(f"  [Dashboard] 调试状态页: http://机器人IP:{DASHBOARD_PORT}/debug/status")
        print(f"  [Dashboard] 补料按钮API: /api/refill/request /api/refill/done /api/refill/resume /api/refill/cancel")
        print(f"  [Dashboard] 独立补料控制页: http://机器人IP:{DASHBOARD_PORT}/refill.html")
    except Exception as e:
        print(f"  [Dashboard] 初始化文件失败: {e}")


class _QuietDashboardHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def end_headers(self):
        if DASHBOARD_NO_STORE_HEADERS:
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        super().end_headers()

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def copyfile(self, source, outputfile):
        try:
            return super().copyfile(source, outputfile)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def do_GET(self):
        try:
            path = self.path.split("?", 1)[0]
            if path == "/api/status":
                return self._serve_api_status()
            if path == "/debug/status":
                return self._serve_debug_status()
            if path == "/refill.html":
                return self._serve_refill_page()
            if path.startswith("/api/clear/"):
                action = path.rsplit("/", 1)[-1]
                resp = _handle_clear_hmi_action(action)
                self._send_json(resp)
                return
            if path.startswith("/api/refill/"):
                action = path.split("/api/refill/", 1)[1].strip("/")
                return self._serve_refill_action(action)
            if path.startswith("/snapshot/"):
                name = path.split("/snapshot/", 1)[1].strip("/")
                return self._serve_snapshot(name)
            if path.startswith("/stream/"):
                name = path.split("/stream/", 1)[1].strip("/")
                return self._serve_mjpeg_stream(name)
            return super().do_GET()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as e:
            try:
                self.send_error(500, str(e))
            except Exception:
                pass

    def _get_live_status(self):
        try:
            state = dict(getattr(run, "_dashboard_state", {}) or {})
        except Exception:
            state = {}

        now = time.time()
        try:
            start_ts = float(getattr(run, "_task_start_ts", now))
        except Exception:
            start_ts = now
        try:
            cycle_ts = getattr(run, "_cycle_start_ts", None)
            cycle_elapsed = round(now - float(cycle_ts), 1) if cycle_ts else 0.0
        except Exception:
            cycle_elapsed = 0.0

        state["version"] = SCRIPT_VERSION
        state["served_at"] = datetime.now().isoformat(timespec="seconds")
        state["task_elapsed_s"] = round(now - start_ts, 1)
        state["cycle_elapsed_s"] = cycle_elapsed
        state["heartbeat"] = int(getattr(run, "_dashboard_heartbeat_count", state.get("heartbeat", 0) or 0))
        state["alive"] = True
        state.setdefault("state", "unknown")
        state.setdefault("step", "")
        state.setdefault("flow_step", state.get("step", ""))
        state.setdefault("message", "")
        state.setdefault("inventory_slot", getattr(run, "_last_inventory_slot", ""))
        state.setdefault("safety_mode", "AUTO")
        try:
            _ensure_refill_runtime()
            state["batch_id"] = int(getattr(run, "_batch_id", 1))
            state["refill_state"] = str(getattr(run, "_refill_state", "AUTO"))
            state["refill_count"] = int(getattr(run, "_refill_event_count", 0))
            state["safe_pose_ok"] = bool(getattr(run, "_safe_pose_ok", False))
            state["safe_pose_detail"] = getattr(run, "_safe_pose_detail", {})
            state["refill_can_done"] = (str(getattr(run, "_refill_state", "AUTO")) == "SAFE_TO_REFILL") and bool(getattr(run, "_safe_pose_ok", False))
            state["refill_pause_file"] = bool(os.path.exists(REFILL_PAUSE_FILE))
            state["refill_done_file"] = bool(os.path.exists(REFILL_DONE_FILE))
        except Exception:
            pass
        state.setdefault("ui_seq", int(getattr(run, "_ui_seq", 0)))
        state.setdefault("last_pick_summary", getattr(run, "_last_pick_summary", {}))
        state.setdefault("ai_trace", list(getattr(run, "_ai_trace", []))[-int(AI_TRACE_MAX_ITEMS):])
        state.setdefault("current_alarm", getattr(run, "_current_alarm", {}))
        state.setdefault("model_path", YOLO_MODEL_PATH)
        state.setdefault("camera_image", "latest_camera.jpg")
        state.setdefault("verify_image", "latest_verify.jpg")
        state.setdefault("drop_image", "latest_drop.jpg")
        return state

    def _serve_api_status(self):
        if not DASHBOARD_API_ENABLE:
            self.send_error(404, "api disabled")
            return
        payload = json.dumps(self._get_live_status(), ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _serve_debug_status(self):
        if not DASHBOARD_DEBUG_STATUS_ENABLE:
            self.send_error(404, "debug disabled")
            return
        s = self._get_live_status()
        lines = [
            "G2Minth Dashboard Debug Status",
            "=" * 40,
            f"version: {s.get('version')}",
            f"served_at: {s.get('served_at')}",
            f"updated_at: {s.get('updated_at')}",
            f"heartbeat: {s.get('heartbeat')}",
            f"state: {s.get('state')}",
            f"step: {s.get('step')}",
            f"flow_step: {s.get('flow_step')}",
            f"message: {s.get('message')}",
            f"safety_mode: {s.get('safety_mode')}",
            f"batch_id: {s.get('batch_id')}",
            f"refill_state: {s.get('refill_state')}",
            f"refill_count: {s.get('refill_count')}",
            f"picked: {s.get('picked')}",
            f"success: {s.get('success')}",
            f"task_elapsed_s: {s.get('task_elapsed_s')}",
            f"cycle_elapsed_s: {s.get('cycle_elapsed_s')}",
            f"model_path: {s.get('model_path')}",
            "",
            "camera_status:",
            json.dumps(s.get("camera_status", {}), ensure_ascii=False, indent=2),
        ]
        payload = ("\n".join(lines) + "\n").encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _serve_refill_page(self):
        """v66：独立补料控制页，避免主Dashboard布局裁切按钮。"""
        html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Minth G2 Refill Control</title>
<style>
body{{margin:0;min-height:100vh;background:#020714;color:#eaf5ff;font-family:Arial,'Noto Sans SC','Microsoft YaHei',sans-serif;display:flex;align-items:center;justify-content:center}}
.card{{width:min(920px,94vw);border:1px solid rgba(92,200,255,.35);border-radius:28px;padding:30px;background:linear-gradient(180deg,rgba(13,27,46,.96),rgba(6,16,31,.92));box-shadow:0 24px 60px rgba(0,0,0,.45)}}
.head{{display:flex;align-items:center;gap:18px;margin-bottom:24px}}
.logo{{width:116px;height:76px;object-fit:contain;background:transparent;border-radius:0;padding:0;filter:drop-shadow(0 0 10px rgba(126,229,255,.35));mix-blend-mode:screen}}
h1{{font-size:34px;margin:0}}
.sub{{color:#9fb8d6;margin-top:6px}}
.status{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:18px 0}}
.box{{padding:14px;border-radius:16px;background:rgba(2,11,26,.72);border:1px solid rgba(92,200,255,.18)}}
.k{{color:#8da8c7;font-size:13px}}
.v{{font-size:22px;font-weight:900;margin-top:4px}}
.buttons{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:20px}}
button{{border:0;border-radius:20px;padding:26px 12px;font-size:26px;font-weight:950;color:#fff;cursor:pointer}}
.pause{{background:#b27b17}}
.done{{background:#0b8f5b}}
.cancel{{background:#a72f4b}}
.log{{margin-top:18px;padding:14px;min-height:54px;border-radius:14px;background:#050d1a;color:#b7d3f3;white-space:pre-wrap}}
a{{color:#8bdcff}}
</style>
</head>
<body>
<div class="card">
  <div class="head">
    <img class="logo" src="{prepare_minth_logo_transparent()}">
    <div>
      <h1>Minth G2 补料控制台</h1>
      <div class="sub">安全补料流程：申请补料 → SAFE_TO_REFILL → 补料完成 → 倒计时恢复</div>
    </div>
  </div>
  <div class="status">
    <div class="box"><div class="k">Batch</div><div class="v" id="batch">--</div></div>
    <div class="box"><div class="k">Refill State</div><div class="v" id="refill">--</div></div>
    <div class="box"><div class="k">Robot Step</div><div class="v" id="step">--</div></div>
    <div class="box"><div class="k">Last Fetch</div><div class="v" id="fetch">--</div></div>
  </div>
  <div class="buttons">
    <button class="pause" onclick="refillAction('request')">申请补料</button>
    <button class="done" id="top_refill_done" id="mini_refill_done" onclick="refillAction('done')">补料完成</button>
    <button class="cancel" onclick="refillAction('cancel')">取消补料</button>
  </div>
  <div class="log" id="log">等待操作...</div>
  <p><a href="/">返回主Dashboard</a>　<a href="/debug/status">调试状态页</a></p>
</div>
<script>
async function refresh(){{
  try{{
    const r = await fetch('/api/status?ts='+Date.now(), {{cache:'no-store'}});
    const s = await r.json();
    document.getElementById('batch').textContent = s.batch_id ?? '--';
    document.getElementById('refill').textContent = s.refill_state || '--';
    document.getElementById('step').textContent = s.step || '--';
    document.getElementById('fetch').textContent = new Date().toLocaleTimeString();
  }}catch(e){{
    document.getElementById('fetch').textContent = 'ERR ' + e.message;
  }}
}}
async function refillAction(action){{
  const log = document.getElementById('log');
  log.textContent = '发送请求: ' + action;
  try{{
    const r = await fetch('/api/refill/' + action + '?ts=' + Date.now(), {{cache:'no-store'}});
    const s = await r.json();
    log.textContent = JSON.stringify(s, null, 2);
    refresh();
  }}catch(e){{
    log.textContent = 'ERR: ' + e.message;
  }}
}}
setInterval(refresh, 500);
refresh();
</script>
</body>
</html>"""
        payload = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _serve_refill_action(self, action):
        if not REFILL_UI_API_ENABLE:
            self.send_error(404, "refill api disabled")
            return
        result = _dashboard_refill_action(action)
        payload = json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(200 if result.get("ok") else 400)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _serve_snapshot(self, name):
        """
        v62：短连接图片接口。
        每次请求只返回一帧JPEG后立即结束，避免电视浏览器被多路MJPEG长连接占满。
        """
        if not DASHBOARD_SNAPSHOT_ENABLE:
            self.send_error(404, "snapshot disabled")
            return
        frame = dashboard_get_stream_frame(name)
        if frame is None:
            # 透明/空图不好构造，直接返回404，前端保留上一帧。
            self.send_error(404, "snapshot not ready")
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/jpeg")
        self.send_header("Content-Length", str(len(frame)))
        self.end_headers()
        self.wfile.write(frame)

    def _serve_mjpeg_stream(self, name):
        if not DASHBOARD_STREAM_ENABLE:
            self.send_error(404, "stream disabled")
            return

        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={DASHBOARD_STREAM_BOUNDARY}")
        self.end_headers()

        delay = max(0.05, 1.0 / max(1, int(DASHBOARD_STREAM_FPS)))
        while True:
            frame = dashboard_get_stream_frame(name)
            if frame is None:
                time.sleep(delay)
                continue
            self.wfile.write(bytes(f"--{DASHBOARD_STREAM_BOUNDARY}\r\n", "utf-8"))
            self.wfile.write(b"Content-Type: image/jpeg\r\n")
            self.wfile.write(bytes(f"Content-Length: {len(frame)}\r\n\r\n", "utf-8"))
            self.wfile.write(frame)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
            time.sleep(delay)

def start_dashboard_http_server():
    """用 Python 标准库启动一个轻量网页服务。"""
    if not _dashboard_enabled() or not DASHBOARD_START_HTTP_SERVER_DEFAULT:
        return
    try:
        if bool(getattr(run, "_dashboard_server_started", False)):
            return
        os.makedirs(DASHBOARD_DIR, exist_ok=True)

        def _serve():
            try:
                class ReuseTCPServer(socketserver.ThreadingTCPServer):
                    allow_reuse_address = True
                    daemon_threads = True
                handler = partial(_QuietDashboardHandler, directory=DASHBOARD_DIR)
                with ReuseTCPServer(("", int(DASHBOARD_PORT)), handler) as httpd:
                    httpd.serve_forever()
            except Exception as e:
                print(f"  [Dashboard] HTTP服务异常: {e}")

        t = threading.Thread(target=_serve, daemon=True)
        t.start()
        run._dashboard_server_started = True
        print(f"  [Dashboard] HTTP服务已启动: http://0.0.0.0:{DASHBOARD_PORT}/")
    except Exception as e:
        print(f"  [Dashboard] HTTP服务启动失败: {e}")


def _get_dashboard_write_lock():
    """v60：Dashboard多线程写 status.json 的全局锁。"""
    try:
        if not hasattr(run, "_dashboard_write_lock"):
            run._dashboard_write_lock = threading.RLock()
        return run._dashboard_write_lock
    except Exception:
        return None


def _atomic_write_text(path, text_data):
    """
    v60：原先所有线程共用 status.json.tmp，会发生 os.replace 竞争。
    这里改成：写锁 + 线程唯一 tmp 文件，彻底避免 tmp 被别的线程抢先替换。
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    lock = _get_dashboard_write_lock()
    if lock is None:
        class _NullLock:
            def __enter__(self): return None
            def __exit__(self, *args): return False
        lock = _NullLock()

    with lock:
        if DASHBOARD_ATOMIC_WRITE:
            tid = threading.get_ident()
            tmp = f"{path}.{os.getpid()}.{tid}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text_data)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except Exception:
                    pass
            os.replace(tmp, path)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text_data)


def dashboard_update(**kwargs):
    """
    v60：写 status.json 给大屏页面读取。
    修复点：
      1. 不再每次读 status.json 当旧状态，避免读写竞争；
      2. 以内存 run._dashboard_state 为准；
      3. 写文件由 _atomic_write_text 加锁和唯一 tmp 保证。
    """
    if not _dashboard_enabled():
        return
    try:
        os.makedirs(DASHBOARD_DIR, exist_ok=True)

        try:
            if not hasattr(run, "_dashboard_state") or not isinstance(run._dashboard_state, dict):
                run._dashboard_state = {}
            state = dict(run._dashboard_state)
        except Exception:
            state = {}

        # 外部新状态覆盖旧状态
        state.update(kwargs)

        state["version"] = SCRIPT_VERSION
        state["updated_at"] = datetime.now().isoformat(timespec="seconds")
        state.setdefault("state", "unknown")
        state.setdefault("step", "")
        state.setdefault("flow_step", state.get("step", ""))
        state.setdefault("message", "")
        state.setdefault("safety_mode", "AUTO")
        state.setdefault("script_dir", SCRIPT_DIR)
        state.setdefault("model_path", YOLO_MODEL_PATH)
        state.setdefault("cwd", os.getcwd())
        state.setdefault("camera_image", "latest_camera.jpg")
        state.setdefault("head_color_image", "latest_head_color.jpg")
        state.setdefault("head_depth_image", "latest_head_depth.jpg")
        state.setdefault("left_hand_image", "latest_hand_left.jpg")
        state.setdefault("right_hand_image", "latest_hand_right.jpg")
        state.setdefault("verify_image", "latest_verify.jpg")
        state.setdefault("drop_image", "latest_drop.jpg")

        state["picked"] = int(state.get("picked", int(getattr(run, "_success_count", 0)) + int(getattr(run, "_suspected_success_count", 0))))
        state["success"] = int(state.get("success", int(getattr(run, "_success_count", 0))))
        state["verified"] = int(state.get("verified", int(getattr(run, "_verified_success_count", 0))))
        state["verified_neighbors"] = int(state.get("verified_neighbors", int(getattr(run, "_verified_with_neighbors_count", 0))))
        state["probable"] = int(state.get("probable", int(getattr(run, "_probable_success_count", 0))))
        state["fail"] = int(state.get("fail", int(getattr(run, "_fail_count", 0))))
        state["confirmed_success"] = int(getattr(run, "_verified_success_count", 0)) + int(getattr(run, "_verified_with_neighbors_count", 0))
        state["review_success"] = int(getattr(run, "_probable_success_count", 0))
        state["production_failed"] = int(getattr(run, "_fail_count", 0))
        state["ai_trace"] = list(getattr(run, "_ai_trace", state.get("ai_trace", [])))[-int(AI_TRACE_MAX_ITEMS):]
        state["current_alarm"] = getattr(run, "_current_alarm", state.get("current_alarm", {}))
        state["slot_locked_pre_grasp"] = int(getattr(run, "_slot_locked_pre_grasp_count", 0))
        state["empty_ghost_rounds"] = int(getattr(run, "_empty_ghost_rounds", 0))
        state["empty_full_zero_scan_count"] = int(getattr(run, "_empty_full_zero_scan_count", 0))
        state["final_clear_scan_result"] = getattr(run, "_final_clear_scan_result", "")
        state["batch_summary"] = _batch_inventory_summary() if "_batch_inventory_summary" in globals() else {}
        state["refill_request_latched"] = bool(getattr(run, "_refill_request_latched", False))
        state["refill_latch_reason"] = getattr(run, "_refill_latch_reason", "")
        state["refill_request_id"] = _current_refill_request_id() if "_current_refill_request_id" in globals() else ""
        state["hand_depth_disabled"] = bool(getattr(run, "_hand_depth_disabled", False))
        state["slot_filter_count"] = int(getattr(run, "_inventory_slot_filter_count", 0))
        state["slot_hard_block_count"] = int(getattr(run, "_inventory_slot_hard_block_count", 0))
        state["inventory_locked_review_streak"] = int(getattr(run, "_inventory_locked_review_streak", 0))
        state["lower_unknown_review_streak"] = int(getattr(run, "_lower_unknown_review_streak", 0))
        state["same_slot_far_allow_count"] = int(getattr(run, "_inventory_same_slot_far_allow_count", 0))
        state["soft_lock_bypass_count"] = int(getattr(run, "_inventory_soft_lock_bypass_count", 0))
        state["run_integrity"] = _run_integrity_state() if "_run_integrity_state" in globals() else ""
        state["recipe_info"] = _recipe_info() if "_recipe_info" in globals() else {}
        state["quality_summary"] = _final_quality_summary() if "_final_quality_summary" in globals() else {}
        state["cycle_metrics"] = _industrial_cycle_metrics() if "_industrial_cycle_metrics" in globals() else {}
        state["oee"] = _simple_oee_metrics() if "_simple_oee_metrics" in globals() else {}
        state["final_version_label"] = FINAL_VERSION_LABEL
        state["dataset_recording"] = {
            "enabled": bool(getattr(run, "_record_demo", False)),
            "dataset_dir": getattr(run, "_dataset_dir", ""),
            "episode_count": int(getattr(run, "_dataset_episode_count", 0)),
            "keep_count": int(getattr(run, "_dataset_keep_count", 0)),
            "drop_count": int(getattr(run, "_dataset_drop_count", 0)),
                "step_count": int(getattr(run, "_dataset_step_count", 0)),
                "image_count": int(getattr(run, "_dataset_image_count", 0)),
                "image_direct_count": int(getattr(run, "_dataset_image_direct_count", 0)),
                "image_fallback_count": int(getattr(run, "_dataset_image_fallback_count", 0)),
                "wrist_image_count": int(getattr(run, "_dataset_wrist_image_count", 0)),
                "wrist_image_direct_count": int(getattr(run, "_dataset_wrist_image_direct_count", 0)),
                "action_nonzero_count": int(getattr(run, "_dataset_action_nonzero_count", 0)),
            "wrist_image_count": int(getattr(run, "_dataset_wrist_image_count", 0)),
            "wrist_image_direct_count": int(getattr(run, "_dataset_wrist_image_direct_count", 0)),
            "wrist_image_fallback_count": int(getattr(run, "_dataset_wrist_image_fallback_count", 0)),
            "evidence_image_count": int(getattr(run, "_dataset_evidence_image_count", 0)),
            "action_nonzero_count": int(getattr(run, "_dataset_action_nonzero_count", 0)),
            "image_direct_count": int(getattr(run, "_dataset_image_direct_count", 0)),
            "image_fallback_count": int(getattr(run, "_dataset_image_fallback_count", 0)),
        }
        state["last_alarm_code"] = getattr(run, "_last_alarm_code", {})
        state["clear_hmi_actions"] = {
            "confirm": "/api/clear/confirm",
            "rescan": "/api/clear/rescan",
            "continue": "/api/clear/continue",
        }
        state["ui_seq"] = int(getattr(run, "_ui_seq", 0))
        state["last_pick_summary"] = getattr(run, "_last_pick_summary", state.get("last_pick_summary", {}))

        try:
            times = getattr(run, "_cycle_times", [])
            state["avg_cycle_s"] = round(sum(times) / len(times), 2) if times else float(state.get("avg_cycle_s", 0.0) or 0.0)
        except Exception:
            state["avg_cycle_s"] = float(state.get("avg_cycle_s", 0.0) or 0.0)

        # v60：保存完整状态到内存，心跳线程从这里继续刷新。
        try:
            run._dashboard_state = dict(state)
        except Exception:
            pass

        path = os.path.join(DASHBOARD_DIR, DASHBOARD_STATUS_JSON)
        _atomic_write_text(path, json.dumps(state, ensure_ascii=False, indent=2))
    except Exception as e:
        # 降低日志污染，但保留明确错误。
        print(f"  [Dashboard] status.json 更新失败: {e}")



def trace_event(module, message, level="INFO", **data):
    """
    v73：AI Runtime Trace。
    用真实流程事件展示“YOLO视觉识别 + 示教轨迹策略 + 工业任务决策引擎”的运行过程。
    不虚标Diffusion/模仿学习模型；这里显示的是当前真实感知/策略/控制闭环。
    """
    if not AI_TRACE_ENABLE:
        return
    try:
        item = {
            "ts": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "module": str(module).upper()[:18],
            "level": str(level).upper()[:8],
            "message": str(message)[:180],
        }
        if data:
            safe_data = {}
            for k, v in data.items():
                try:
                    if isinstance(v, float):
                        safe_data[k] = round(v, 4)
                    elif isinstance(v, (int, str, bool)) or v is None:
                        safe_data[k] = v
                    else:
                        safe_data[k] = str(v)[:120]
                except Exception:
                    safe_data[k] = str(v)[:120]
            item["data"] = safe_data

        q = list(getattr(run, "_ai_trace", []))
        q.append(item)
        run._ai_trace = q[-int(AI_TRACE_MAX_ITEMS):]

        if ALARM_CENTER_ENABLE and item["level"] in ("WARN", "ALARM", "FAULT"):
            run._current_alarm = {
                "ts": item["ts"],
                "level": item["level"],
                "module": item["module"],
                "message": item["message"],
            }

        if AI_TRACE_PRINT_TO_STDOUT:
            print(f"  [TRACE-{item['level']}] {item['module']} | {item['message']}")

        # 尽量只更新内存态，不强依赖文件写入；下一次dashboard_update/heartbeat会带出去。
        try:
            if not hasattr(run, "_dashboard_state") or not isinstance(run._dashboard_state, dict):
                run._dashboard_state = {}
            run._dashboard_state["ai_trace"] = list(run._ai_trace)
            run._dashboard_state["current_alarm"] = getattr(run, "_current_alarm", {})
        except Exception:
            pass
    except Exception as e:
        print(f"  [AI Trace] 写入失败: {e}")


def alarm_event(message, level="ALARM", module="ALARM", **data):
    trace_event(module, message, level=level, **data)



def _next_ui_seq():
    """v75：状态序号，帮助电视端判断状态是否更新。"""
    try:
        run._ui_seq = int(getattr(run, "_ui_seq", 0)) + 1
        return run._ui_seq
    except Exception:
        return 0


def _is_main_ghost_target(det, depth, bp, row_name=""):
    """
    v75：主循环幽灵目标拦截。
    Empty Mode 不能只在严格清空确认里生效；普通抓取入口也要拦截 enhanced/roi 低质候选。
    """
    if not MAIN_GHOST_GUARD_ENABLE:
        return False
    try:
        conf = float(det.get("conf", 0.0))
        src = str(det.get("source", "")).lower()
        bx = float(bp[0]) if bp is not None else 999.0
        from_enhanced = any(k in src for k in EMPTY_MODE_GHOST_SOURCE_KEYWORDS)
        by = float(bp[1]) if bp is not None else 0.0
        suspicious_far = (
            (depth is not None and float(depth) >= float(MAIN_GHOST_DEPTH_MIN))
            or bx >= float(MAIN_GHOST_BASE_X_MIN)
            or abs(by) >= float(GHOST_EXT_ABS_Y_MIN)
        )
        low_conf = conf < float(MAIN_GHOST_CONF_MAX)
        if from_enhanced and low_conf and suspicious_far:
            return True
        return False
    except Exception:
        return False


def _handle_main_ghost_target(det, depth, bp, row_name="", context="main"):
    try:
        run._main_ghost_blocked_count = int(getattr(run, "_main_ghost_blocked_count", 0)) + 1
        conf = float(det.get("conf", 0.0))
        src = str(det.get("source", ""))
        bx, by, bz = bp if bp is not None else (0.0, 0.0, 0.0)
        msg = (
            f"GHOST_TARGET_BLOCKED：{row_name or 'unknown'} source={src} conf={conf:.2f} "
            f"depth={float(depth or 0):.3f} baseX={float(bx):.3f}，不进入抓取"
        )
        print(f"  [EmptyMode v75] {msg}")
        trace_event("EMPTY", msg, level="WARN", source=src, conf=conf, depth=float(depth or 0), bx=float(bx))
        dashboard_update(
            state="running",
            step="ghost_target_blocked",
            flow_step="scan",
            message=msg,
            verify_status="ghost_candidate",
            final_state=getattr(run, "_task_final_state", "RUNNING"),
            safety_mode="EMPTY_MODE",
            force=True,
        )
        if MAIN_GHOST_BLOCK_TO_EMPTY_MODE:
            run._uncertain_clear_rounds = int(getattr(run, "_uncertain_clear_rounds", 0)) + 1
    except Exception as e:
        print(f"  [EmptyMode v75] 幽灵目标处理异常: {e}")



def dashboard_publish_hq_image(src_path, hq_path=None):
    """
    v77：电视大屏高清主视觉图。
    只增强 UI 展示图，不给 YOLO 使用，避免影响识别稳定性。
    """
    if not DASHBOARD_HQ_MAIN_ENABLE:
        return None
    try:
        if not src_path or not os.path.exists(src_path):
            return None
        if hq_path is None:
            hq_path = DASHBOARD_HQ_HEAD_FILE
        try:
            from PIL import Image, ImageFilter, ImageEnhance
        except Exception:
            # 没有PIL时退化为原图复制
            try:
                shutil.copyfile(src_path, hq_path)
                return hq_path
            except Exception:
                return None

        img = Image.open(src_path).convert("RGB")
        scale = float(DASHBOARD_HQ_SCALE)
        if scale > 1.01:
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
        if DASHBOARD_HQ_SHARPEN:
            img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=145, threshold=3))
            img = ImageEnhance.Contrast(img).enhance(1.04)
        os.makedirs(os.path.dirname(hq_path), exist_ok=True)
        img.save(hq_path, "JPEG", quality=int(DASHBOARD_HQ_JPEG_QUALITY), optimize=True)
        return hq_path
    except Exception as e:
        print(f"  [Dashboard HQ] 生成高清主视觉失败: {e}")
        return None


def dashboard_publish_image(src_path, latest_name):
    """把最新调试图复制成固定文件名，便于电视网页刷新显示。"""
    if not _dashboard_enabled():
        return None
    try:
        if not src_path or not os.path.exists(src_path):
            return None
        os.makedirs(DASHBOARD_DIR, exist_ok=True)
        dst = os.path.join(DASHBOARD_DIR, latest_name)
        shutil.copyfile(src_path, dst)
        try:
            # v62：verify/drop也写入snapshot缓存，避免前端等待静态文件。
            name_map = {
                "latest_verify.jpg": "verify",
                "latest_drop.jpg": "drop",
                "latest_camera.jpg": "head",
            }
            stream_name = name_map.get(latest_name)
            if stream_name:
                with open(dst, "rb") as f:
                    if not hasattr(run, "_dashboard_stream_frames"):
                        run._dashboard_stream_frames = {}
                    run._dashboard_stream_frames[stream_name] = f.read()
        except Exception:
            pass
        if str(latest_name) in ("latest_head.jpg", "head.jpg", "latest_camera.jpg"):
            dashboard_publish_hq_image(dst, DASHBOARD_HQ_HEAD_FILE)
        return dst
    except Exception as e:
        print(f"  [Dashboard] 图片发布失败 {src_path} -> {latest_name}: {e}")
        return None

def _is_ghost_candidate(det):
    """v74：空料阶段的幽灵候选判断。ROI/增强兜底低置信框只做提示，不阻塞清空确认太久。"""
    try:
        conf = float(det.get("conf", 0.0))
        src = str(det.get("source", "")).lower()
        from_enhanced = any(k in src for k in EMPTY_MODE_GHOST_SOURCE_KEYWORDS)
        return bool(from_enhanced and conf <= float(EMPTY_MODE_GHOST_CONF_MAX))
    except Exception:
        return False


def _set_empty_mode_state(state_name, reason, level="WARN"):
    run._task_final_state = state_name
    run._clear_decision_reason = reason
    trace_event("EMPTY", f"{state_name}: {reason}", level=level)
    dashboard_update(
        state="paused" if state_name.endswith("UNCERTAIN") else "finished",
        step=state_name.lower(),
        flow_step="return",
        message=f"{state_name}：{reason}",
        final_state=state_name,
        clear_reason=reason,
        safety_mode=state_name,
        force=True,
    )


def move_to_empty_safe_standby(robot):
    """v74：清空/待复核后回安全待机，避免无料时继续弯腰扫料架。"""
    if not EMPTY_MODE_RETURN_SAFE_STANDBY:
        return
    try:
        print("  [EmptyMode v74] 回安全待机：双臂回收、直腰、头部回正")
        joint_move(robot, "left", RETRACT_L, speed=0.38, wait=WAIT_JOINT_RETURN)
        joint_move(robot, "right", RETRACT_R, speed=0.38, wait=WAIT_JOINT_RETURN)
        body_joint_move(robot, UPRIGHT_BODY_POS, speed=BODY_SPEED_FAST_EMPTY, wait=WAIT_BODY_UPRIGHT, name="EmptyMode安全待机-直腰", retry=2)
        robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
        trace_event("EMPTY", "回到安全待机位，停止无料扫描", level="INFO")
    except Exception as e:
        alarm_event(f"EMPTY_SAFE_STANDBY_FAILED: {e}", level="WARN", module="EMPTY")



def _batch_inventory_summary():
    """v79：按batch汇总库存槽位，避免跨batch重复被误读成同批次重复。"""
    try:
        slots = getattr(run, "_inventory_slots", {}) or {}
        by_batch = {}
        for s in slots.values():
            bid = str(s.get("batch_id", getattr(run, "_batch_id", 1)))
            row = str(s.get("row", "unknown"))
            by_batch.setdefault(bid, {"slots": 0, "success_like": 0, "by_row": {}})
            by_batch[bid]["slots"] += 1
            by_batch[bid]["success_like"] += int(s.get("success_like", 0))
            by_batch[bid]["by_row"][row] = by_batch[bid]["by_row"].get(row, 0) + int(s.get("success_like", 0))
        return by_batch
    except Exception:
        return {}


def _set_final_clear_result(result, max_pick=None):
    """v79：统一设置最终清空确认结果。"""
    run._final_clear_scan_result = str(result)
    if _defer_finish_due_to_refill(f"final_clear_result_{result}"):
        return
    if result == "empty":
        run._task_final_state = "CLEAR_CONFIRMED_BY_FINAL_SCAN"
        run._clear_decision_reason = "达到安全上限后最终全局复查无可信目标，确认清空"
        trace_event("CLEAR", "CLEAR_CONFIRMED_BY_FINAL_SCAN：最终复查无可信目标", level="INFO")
    elif result == "not_empty":
        auto_limit = int(getattr(run, "_auto_extend_clear_limit", 0) or 0)
        base_max = int(getattr(run, "_base_max_pick", max_pick or 0) or 0)
        effective_max = int(getattr(run, "_effective_max_pick", max_pick or 0) or 0)
        if auto_limit <= 0:
            run._task_final_state = REMAINING_TARGET_FOUND_STATE
            run._clear_decision_reason = (
                f"达到基础上限 max={base_max} 后，最终复查仍发现可信目标；"
                "请人工确认，或下次使用 --auto-extend-clear N 允许自动续抓剩余料"
            )
            alarm_event("REMAINING_TARGET_FOUND：最终复查仍发现可信目标，可人工确认继续清空", level="WARN", module="CLEAR")
            trace_event("CLEAR", "REMAINING_TARGET_FOUND：发现剩余可信目标", level="WARN")
        else:
            run._task_final_state = "NOT_CLEAR_SAFE_LIMIT"
            run._clear_decision_reason = f"达到有效安全上限 max={effective_max}（基础{base_max}+追加{auto_limit}），最终复查仍发现可信目标"
            alarm_event("NOT_CLEAR_SAFE_LIMIT：自动续抓额度用尽后仍发现可信目标，需要人工确认", level="WARN", module="CLEAR")
    else:
        if VISION_ARTIFACT_FORCE_ON_FINAL_UNCERTAIN and str(result) == "uncertain":
            run._task_final_state = VISION_ARTIFACT_REVIEW_STATE
            run._clear_decision_reason = (
                "最终清空复查未发现稳定可信可抓目标，但存在低可信ROI/深度不确定候选；"
                f"按视觉伪影复核处理。final_clear_result={result} max={max_pick}"
            )
            alarm_code_event(
                "A004",
                "最终清空复查存在视觉伪影/深度不确定候选",
                level="WARN",
                module="CLEAR",
                suggested_action="请人工确认料架是否已清空；若确认清空，请点击人工确认已清空。",
                result=str(result),
            )
        else:
            _set_clear_artifact_or_uncertain(f"final_clear_result_{result}")
            run._clear_decision_reason = f"{getattr(run, '_clear_decision_reason', '')}；final_clear_result={result} max={max_pick}"



def _quality_grade_from_status(status):
    """v89：质量门禁等级，便于工业报表/大屏表达。"""
    s = str(status or "")
    if s == "verified_success":
        return "OK"
    if s == "verified_success_with_neighbors":
        return "OK_WITH_NEIGHBORS"
    if s == "review_with_gripper_evidence":
        return QUALITY_REVIEW_WITH_GRIPPER_GRADE
    if s == "probable_success":
        return "REVIEW"
    if "fail" in s or "abort" in s or "error" in s:
        return "NG"
    return "UNKNOWN"


def export_run_report():
    """v74：运行报告导出，便于工业复盘/验收。"""
    if not RUN_REPORT_EXPORT_ENABLE:
        return
    try:
        os.makedirs(RUN_REPORT_DIR, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(RUN_REPORT_DIR, f"run_report_{ts}_{SCRIPT_VERSION}")
        data = {
            "version": SCRIPT_VERSION,
            "time": datetime.now().isoformat(timespec="seconds"),
            "final_state": getattr(run, "_task_final_state", ""),
            "clear_reason": getattr(run, "_clear_decision_reason", ""),
            "success": int(getattr(run, "_success_count", 0)),
            "verified": int(getattr(run, "_verified_success_count", 0)),
            "verified_neighbors": int(getattr(run, "_verified_with_neighbors_count", 0)),
            "probable": int(getattr(run, "_probable_success_count", 0)),
            "fail": int(getattr(run, "_fail_count", 0)),
            "avg_cycle_s": round(sum(getattr(run, "_cycle_times", []) or [0]) / max(1, len(getattr(run, "_cycle_times", []) or [])), 3) if getattr(run, "_cycle_times", []) else 0.0,
            "inventory": _inventory_summary_text() if "_inventory_summary_text" in globals() else {},
            "batch_summary": _batch_inventory_summary() if "_batch_inventory_summary" in globals() else {},
            "final_clear_scan_result": getattr(run, "_final_clear_scan_result", ""),
            "ai_trace": list(getattr(run, "_ai_trace", []))[-int(AI_TRACE_MAX_ITEMS):],
            "current_alarm": getattr(run, "_current_alarm", {}),
            "final_clear_scan_error": getattr(run, "_final_clear_scan_error", ""),
            "refill_pause_total_s": round(float(getattr(run, "_refill_pause_total_s", 0.0)), 3),
            "robot_active_avg_cycle_s": round(sum(getattr(run, "_robot_active_cycle_times", []) or [0]) / max(1, len(getattr(run, "_robot_active_cycle_times", []) or [])), 3) if getattr(run, "_robot_active_cycle_times", []) else 0.0,
            "refill_request_latched": bool(getattr(run, "_refill_request_latched", False)),
            "refill_request_id": _current_refill_request_id() if "_current_refill_request_id" in globals() else "",
            "refill_consumed_request_id": getattr(run, "_refill_consumed_request_id", ""),
            "hand_depth_disabled": bool(getattr(run, "_hand_depth_disabled", False)),
            "quality_summary": {
                "OK": int(getattr(run, "_verified_success_count", 0)),
                "OK_WITH_NEIGHBORS": int(getattr(run, "_verified_with_neighbors_count", 0)),
                "REVIEW": int(getattr(run, "_probable_success_count", 0)),
                "NG": int(getattr(run, "_fail_count", 0)) + int(getattr(run, "_verify_failed_count", 0)),
                "confirmed_total": int(getattr(run, "_verified_success_count", 0)) + int(getattr(run, "_verified_with_neighbors_count", 0)),
                "review_total": int(getattr(run, "_probable_success_count", 0)),
                "review_with_gripper_evidence": int(getattr(run, "_review_gripper_upgrade_count", 0)),
            },
            "last_pick_summary": getattr(run, "_last_pick_summary", {}),
            "main_ghost_blocked": int(getattr(run, "_main_ghost_blocked_count", 0)),
            "empty_full_zero_scan_count": int(getattr(run, "_empty_full_zero_scan_count", 0)),
            "slot_pre_guard": int(getattr(run, "_slot_locked_pre_grasp_count", 0)),
            "slot_filter_count": int(getattr(run, "_inventory_slot_filter_count", 0)),
            "slot_hard_block_count": int(getattr(run, "_inventory_slot_hard_block_count", 0)),
            "inventory_locked_review_streak": int(getattr(run, "_inventory_locked_review_streak", 0)),
            "lower_unknown_review_streak": int(getattr(run, "_lower_unknown_review_streak", 0)),
            "same_slot_far_allow_count": int(getattr(run, "_inventory_same_slot_far_allow_count", 0)),
            "soft_lock_bypass_count": int(getattr(run, "_inventory_soft_lock_bypass_count", 0)),
            "user_interrupted": str(getattr(run, "_task_final_state", "")) == USER_INTERRUPTED_STATE,
            "run_integrity": _run_integrity_state() if "_run_integrity_state" in globals() else "",
            "alarm_code_history": getattr(run, "_alarm_code_history", []),
            "last_alarm_code": getattr(run, "_last_alarm_code", {}),
            "recipe_info": _recipe_info() if "_recipe_info" in globals() else {},
            "quality_summary_final": _final_quality_summary() if "_final_quality_summary" in globals() else {},
            "cycle_metrics": _industrial_cycle_metrics() if "_industrial_cycle_metrics" in globals() else {},
            "oee": _simple_oee_metrics() if "_simple_oee_metrics" in globals() else {},
            "report_exported": bool(getattr(run, "_report_exported_marker", False)),
            "dataset_recording": {
                "enabled": bool(getattr(run, "_record_demo", False)),
                "dataset_dir": getattr(run, "_dataset_dir", ""),
                "episode_count": int(getattr(run, "_dataset_episode_count", 0)),
                "keep_count": int(getattr(run, "_dataset_keep_count", 0)),
                "drop_count": int(getattr(run, "_dataset_drop_count", 0)),
                "dataset_version": DATASET_VERSION_V99 if "DATASET_VERSION_V99" in globals() else DATASET_VERSION,
            },
        }
        _atomic_write_text(base + ".json", json.dumps(data, ensure_ascii=False, indent=2))
        # 轻量CSV：汇总级，不依赖额外库。
        csv_lines = [
            "version,time,final_state,final_clear_scan_result,success,verified,verified_neighbors,probable,fail,avg_cycle_s,avg_pick_cycle_s,final_clear_scan_s,refill_pause_s,clear_reason",
            f"{SCRIPT_VERSION},{data['time']},{data['final_state']},{data.get('final_clear_scan_result', '')},{data['success']},{data['verified']},{data['verified_neighbors']},{data['probable']},{data['fail']},{data['avg_cycle_s']},{data.get('cycle_metrics',{}).get('avg_pick_cycle_s',0)},{data.get('cycle_metrics',{}).get('final_clear_scan_s',0)},{data.get('cycle_metrics',{}).get('refill_pause_s',0)},{str(data['clear_reason']).replace(',', ' ')}",
        ]
        _atomic_write_text(base + ".csv", "\n".join(csv_lines) + "\n")
        run._report_exported_marker = True
        _run_marker("REPORT_EXPORTED", path=base)
        print(f"  [运行报告v89] 已导出: {base}.json / {base}.csv")
    except Exception as e:
        print(f"  [运行报告v74] 导出失败: {e}")




def dashboard_save_camera_view(bgr, detections=None, label="camera"):
    """保存最新头部相机画面到 dashboard/latest_camera.jpg。"""
    if not _dashboard_enabled():
        return None
    try:
        now = time.time()
        last = float(getattr(run, "_dashboard_last_camera_ts", 0.0))
        if now - last < DASHBOARD_CAMERA_SAVE_EVERY_SEC:
            return None
        run._dashboard_last_camera_ts = now

        if bgr is None:
            return None
        os.makedirs(DASHBOARD_DIR, exist_ok=True)
        canvas = bgr.copy()
        for d in detections or []:
            try:
                _draw_bbox(canvas, d.get("bbox", [0, 0, 0, 0]), (0, 220, 0), label=f"{d.get('conf', 0):.2f}", thickness=2)
            except Exception:
                pass

        _draw_label(canvas, f"{SCRIPT_VERSION} Head RGB · AI Detection: {label}", (10, 24), (255, 255, 255), scale=0.55, thickness=1)
        dashboard_set_stream_frame("head", canvas)
        path = os.path.join(DASHBOARD_DIR, "latest_camera.jpg")
        cv2.imwrite(path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(DASHBOARD_JPEG_QUALITY)])
        return path
    except Exception as e:
        print(f"  [Dashboard] live相机图保存失败: {e}")
        return None



def _decode_depth_to_bgr(img):
    """把 GDK 深度图转成伪彩色 BGR，用于大屏展示。"""
    try:
        if img is None:
            return None

        # 尽量复用示例中的思路：根据 data / width / height 解析深度。
        w = int(getattr(img, "width", 0) or 0)
        h = int(getattr(img, "height", 0) or 0)
        data = getattr(img, "data", None)
        if data is None:
            data = getattr(img, "image_data", None)
        if data is None:
            return None

        import numpy as np
        arr = np.frombuffer(data, dtype=np.uint16)
        if w > 0 and h > 0 and arr.size >= w * h:
            depth = arr[:w*h].reshape((h, w))
        else:
            # 回退：尽量按 VGA 宽度猜，不成功就失败。
            return None

        valid = depth[(depth > 0) & (depth < 5000)]
        if valid.size == 0:
            return None

        # 用分位数增强可视化，避免远近极值把画面压黑。
        lo = float(np.percentile(valid, 3))
        hi = float(np.percentile(valid, 97))
        if hi <= lo:
            hi = lo + 1.0
        norm = np.clip((depth.astype(np.float32) - lo) / (hi - lo), 0, 1)
        gray = (norm * 255).astype(np.uint8)
        color = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
        color[depth == 0] = (0, 0, 0)
        return color
    except Exception as e:
        print(f"  [Dashboard] 深度图转换失败: {e}")
        return None


def _save_dashboard_camera_image(camera, cam_type, filename, label, is_depth=False, stream_name=None):
    """低频保存某一路相机图像给 Dashboard，并写入 MJPEG 缓存。"""
    if not _camera_available(label):
        return None
    try:
        img = safe_get_latest_image(camera, cam_type, retries=1, sleep_s=0.03, name=label)
        bgr = _decode_depth_to_bgr(img) if is_depth else decode_color(img)
        if bgr is None:
            _record_camera_failure(label, "decode failed")
            return None
        _record_camera_success(label)
        os.makedirs(DASHBOARD_DIR, exist_ok=True)
        canvas = bgr.copy()
        _draw_label(canvas, f"{SCRIPT_VERSION} {label}", (10, 24), (255, 255, 255), scale=0.55, thickness=1)
        if stream_name:
            dashboard_set_stream_frame(stream_name, canvas)
            # v59：Head RGB worker 同时更新主画面，避免主视频只在YOLO检测时刷新。
            if stream_name == "head_color":
                dashboard_set_stream_frame("head", canvas)
        path = os.path.join(DASHBOARD_DIR, filename)
        cv2.imwrite(path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(DASHBOARD_JPEG_QUALITY)])
        return path
    except Exception as e:
        _record_camera_failure(label, e)
        return None

def dashboard_publish_multicam(camera, force=False):
    """
    v57：发布多相机低频快照。
    不参与抓取决策，只用于工厂大屏展示。
    """
    if not _dashboard_enabled() or not DASHBOARD_MULTICAM_ENABLE or camera is None:
        return

    try:
        now = time.time()
        last = float(getattr(run, "_dashboard_last_multicam_ts", 0.0))
        if (not force) and (now - last < DASHBOARD_MULTICAM_SAVE_EVERY_SEC):
            return
        run._dashboard_last_multicam_ts = now

        camera_status = {}

        # 头部 RGB 由 detect_aluminum 高频保存 latest_camera.jpg，这里另存一份语义更清楚的 head_color。
        p = _save_dashboard_camera_image(camera, COLOR_CAM, "latest_head_color.jpg", "Head RGB", is_depth=False, stream_name="head_color")
        camera_status["head_color"] = bool(p)

        if DASHBOARD_SHOW_DEPTH_CAMERAS:
            p = _save_dashboard_camera_image(camera, DEPTH_CAM, "latest_head_depth.jpg", "Head Depth", is_depth=True, stream_name="head_depth")
            camera_status["head_depth"] = bool(p)

        if DASHBOARD_SHOW_HAND_CAMERAS:
            # GDK 常见相机枚举；如果当前版本不支持，会被异常保护。
            try:
                p = _save_dashboard_camera_image(camera, agibot_gdk.CameraType.kHandLeftColor, "latest_hand_left.jpg", "Left Hand RGB", is_depth=False, stream_name="hand_left")
                camera_status["left_hand_color"] = bool(p)
            except Exception as e:
                camera_status["left_hand_color"] = False

            try:
                p = _save_dashboard_camera_image(camera, agibot_gdk.CameraType.kHandRightColor, "latest_hand_right.jpg", "Right Hand RGB", is_depth=False, stream_name="hand_right")
                camera_status["right_hand_color"] = bool(p)
            except Exception:
                camera_status["right_hand_color"] = False

            if DASHBOARD_SHOW_DEPTH_CAMERAS:
                if HAND_DEPTH_REMOVE_FROM_DASHBOARD_DEFAULT and bool(getattr(run, "_hand_depth_disabled", False)):
                    camera_status["left_hand_depth"] = "disabled"
                    camera_status["right_hand_depth"] = "disabled"
                else:
                    try:
                        p = _save_dashboard_camera_image(camera, agibot_gdk.CameraType.kHandLeftDepth, "latest_hand_left_depth.jpg", "Left Hand Depth", is_depth=True, stream_name="hand_left_depth")
                        camera_status["left_hand_depth"] = bool(p)
                    except Exception:
                        camera_status["left_hand_depth"] = False

                    try:
                        p = _save_dashboard_camera_image(camera, agibot_gdk.CameraType.kHandRightDepth, "latest_hand_right_depth.jpg", "Right Hand Depth", is_depth=True, stream_name="hand_right_depth")
                        camera_status["right_hand_depth"] = bool(p)
                    except Exception:
                        camera_status["right_hand_depth"] = False

        try:
            camera_status["disabled"] = list(getattr(run, "_dashboard_camera_disabled", set()))
        except Exception:
            pass
        dashboard_update(camera_status=camera_status)
    except Exception as e:
        print(f"  [Dashboard] 多相机发布异常: {e}")



def dashboard_set_stream_frame(name, bgr, label=None):
    """把 BGR 图像编码成 JPEG 放入内存缓存，供 MJPEG 流读取。"""
    if not _dashboard_enabled() or bgr is None:
        return False
    try:
        canvas = bgr.copy()
        if label:
            _draw_label(canvas, label, (10, 24), (255, 255, 255), scale=0.55, thickness=1)
        ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(DASHBOARD_JPEG_QUALITY)])
        if not ok:
            return False
        if not hasattr(run, "_dashboard_stream_frames"):
            run._dashboard_stream_frames = {}
        run._dashboard_stream_frames[name] = bytes(buf)
        return True
    except Exception as e:
        print(f"  [Dashboard] 视频流缓存失败 {name}: {e}")
        return False


def dashboard_get_stream_frame(name):
    if name == "head_hq":
        name = "head"  # v78 fallback: HQ route falls back to ordinary Head RGB frame
    try:
        frames = getattr(run, "_dashboard_stream_frames", {})
        frame = frames.get(name)
        if frame:
            return frame
        fallback_map = {
            "head": "latest_camera.jpg",
            "head_color": "latest_head_color.jpg",
            "head_depth": "latest_head_depth.jpg",
            "hand_left": "latest_hand_left.jpg",
            "hand_right": "latest_hand_right.jpg",
            "hand_left_depth": "latest_hand_left_depth.jpg",
            "hand_right_depth": "latest_hand_right_depth.jpg",
            "verify": "latest_verify.jpg",
            "drop": "latest_drop.jpg",
        }
        fn = fallback_map.get(name)
        if fn:
            p = os.path.join(DASHBOARD_DIR, fn)
            if os.path.exists(p):
                with open(p, "rb") as f:
                    return f.read()
    except Exception:
        pass
    return None


def _camera_key(label):
    return str(label).replace(" ", "_").replace("/", "_").lower()


def _camera_available(label):
    return _camera_key(label) not in getattr(run, "_dashboard_camera_disabled", set())


def _record_camera_failure(label, err=None):
    # v81：手部Depth不可用是可降级项，避免工业大屏/日志刷屏。
    try:
        if HAND_DEPTH_SILENCE_AFTER_UNAVAILABLE and ("Hand Depth" in str(label) or "hand_" in str(label).lower()):
            key = "hand_depth_silence_" + str(label)
            now = time.time()
            last = float(getattr(run, key, 0.0))
            if now - last < float(HAND_DEPTH_SILENCE_SEC):
                return
            setattr(run, key, now)
    except Exception:
        pass
    # hand_depth_silence_v81
    key = _camera_key(label)
    d = getattr(run, "_dashboard_camera_fail_counts", {})
    d[key] = int(d.get(key, 0)) + 1
    run._dashboard_camera_fail_counts = d
    if d[key] >= DASHBOARD_CAMERA_FAIL_DISABLE_AFTER:
        disabled = getattr(run, "_dashboard_camera_disabled", set())
        if key not in disabled:
            disabled.add(key)
            run._dashboard_camera_disabled = disabled
            print(f"  [Dashboard] 相机 {label} 连续失败，已自动降级为 Not Available")
        return True
    printed = getattr(run, "_dashboard_camera_fail_printed", set())
    if (not DASHBOARD_CAMERA_UNAVAILABLE_LOG_ONCE) or key not in printed:
        printed.add(key)
        run._dashboard_camera_fail_printed = printed
        print(f"  [Dashboard] 相机 {label} 暂不可用: {err}")
    return False


def _record_camera_success(label):
    key = _camera_key(label)
    d = getattr(run, "_dashboard_camera_fail_counts", {})
    d[key] = 0
    run._dashboard_camera_fail_counts = d



def dashboard_runtime_init():
    """v60：在启动心跳/相机线程前初始化 Dashboard 运行态，不能在中途被重置。"""
    try:
        if not hasattr(run, "_dashboard_write_lock"):
            run._dashboard_write_lock = threading.RLock()
        if not hasattr(run, "_dashboard_state") or not isinstance(run._dashboard_state, dict):
            run._dashboard_state = {}
        if not hasattr(run, "_dashboard_stream_frames"):
            run._dashboard_stream_frames = {}
        if not hasattr(run, "_dashboard_camera_fail_counts"):
            run._dashboard_camera_fail_counts = {}
        if not hasattr(run, "_dashboard_camera_disabled"):
            run._dashboard_camera_disabled = set()
        if not hasattr(run, "_dashboard_camera_fail_printed"):
            run._dashboard_camera_fail_printed = set()
        if not hasattr(run, "_dashboard_heartbeat_count"):
            run._dashboard_heartbeat_count = 0
        if not hasattr(run, "_task_start_ts"):
            run._task_start_ts = time.time()
    except Exception as e:
        print(f"  [Dashboard] runtime初始化异常: {e}")


def dashboard_heartbeat_loop():
    """v59：后台心跳。即使主流程在伺服/扫描，status.json 也持续刷新。"""
    if not _dashboard_enabled() or not DASHBOARD_HEARTBEAT_ENABLE:
        return
    print("  [Dashboard] 状态心跳线程已启动")
    while True:
        try:
            if not bool(getattr(run, "_dashboard_heartbeat_running", True)):
                break
            state = dict(getattr(run, "_dashboard_state", {}) or {})
            now = time.time()
            start_ts = float(getattr(run, "_task_start_ts", now))
            cycle_ts = getattr(run, "_cycle_start_ts", None)
            state.update({
                "heartbeat": int(getattr(run, "_dashboard_heartbeat_count", 0)) + 1,
                "task_elapsed_s": round(now - start_ts, 1),
                "cycle_elapsed_s": round(now - float(cycle_ts), 1) if cycle_ts else 0.0,
                "alive": True,
            })
            run._dashboard_heartbeat_count = state["heartbeat"]
            dashboard_update(**state)
        except Exception as e:
            print(f"  [Dashboard] 心跳更新异常: {e}")
        time.sleep(float(DASHBOARD_HEARTBEAT_SEC))


def start_dashboard_heartbeat():
    if not _dashboard_enabled() or not DASHBOARD_HEARTBEAT_ENABLE:
        return
    try:
        if bool(getattr(run, "_dashboard_heartbeat_started", False)):
            return
        run._dashboard_heartbeat_running = True
        t = threading.Thread(target=dashboard_heartbeat_loop, daemon=True)
        t.start()
        run._dashboard_heartbeat_started = True
    except Exception as e:
        print(f"  [Dashboard] 心跳线程启动失败: {e}")


def dashboard_camera_worker_loop(camera):
    """
    v59：后台相机Worker。
    低频刷新MJPEG缓存，网页视频流不再只是重复旧帧。
    """
    if not _dashboard_enabled() or not DASHBOARD_CAMERA_WORKER_ENABLE or camera is None:
        return
    print("  [Dashboard] 相机Worker线程已启动")
    while True:
        try:
            if not bool(getattr(run, "_dashboard_camera_worker_running", True)):
                break
            flow = ""
            try:
                flow = str((getattr(run, "_dashboard_state", {}) or {}).get("flow_step", ""))
            except Exception:
                pass
            interval = DASHBOARD_CAMERA_WORKER_GRASP_SEC if flow in ("grasp", "drop", "return") else DASHBOARD_CAMERA_WORKER_SEC
            dashboard_publish_multicam(camera, force=True)
            time.sleep(float(interval))
        except Exception as e:
            print(f"  [Dashboard] 相机Worker异常: {e}")
            time.sleep(float(DASHBOARD_CAMERA_WORKER_IDLE_SEC))


def start_dashboard_camera_worker(camera):
    if not _dashboard_enabled() or not DASHBOARD_CAMERA_WORKER_ENABLE or camera is None:
        return
    try:
        if bool(getattr(run, "_dashboard_camera_worker_started", False)):
            return
        run._dashboard_camera_worker_running = True
        t = threading.Thread(target=dashboard_camera_worker_loop, args=(camera,), daemon=True)
        t.start()
        run._dashboard_camera_worker_started = True
    except Exception as e:
        print(f"  [Dashboard] 相机Worker启动失败: {e}")



# v68：核心小工具提前定义，避免 UI 重构/代码合并时误删导致运行期 NameError。
def _row_en(row_name):
    if row_name == "下排":
        return "lower"
    if row_name == "上排":
        return "upper"
    try:
        return "".join(c if (str(c).isalnum() or c in "-_") else "_" for c in str(row_name))[:80]
    except Exception:
        return "unknown"

def _arm_en(arm):
    if arm == "left":
        return "left"
    if arm == "right":
        return "right"
    try:
        return "".join(c if (str(c).isalnum() or c in "-_") else "_" for c in str(arm))[:80]
    except Exception:
        return "unknown"

DASHBOARD_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Minth G2 Industrial Picking Dashboard</title>
<style>
:root{--bg:#020814;--panel:#071629;--line:#184262;--text:#eaf5ff;--muted:#8ca8c6;--cyan:#7ee5ff;--green:#3ff2a3;--yellow:#ffd166;--red:#ff5c7a}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(circle at 35% -10%,#113b61 0,#06111f 36%,#020814 100%);color:var(--text);font-family:Arial,"Noto Sans SC","Microsoft YaHei",sans-serif;overflow:hidden}
.header{height:78px;display:flex;align-items:center;justify-content:space-between;padding:10px 18px;border-bottom:1px solid rgba(92,200,255,.22);background:rgba(3,12,24,.94);backdrop-filter:blur(8px)}
.brand{display:flex;align-items:center;gap:14px;min-width:0}.logoImg{width:82px;height:54px;object-fit:contain;background:transparent;border-radius:0;padding:0;box-shadow:none;filter:drop-shadow(0 0 8px rgba(126,229,255,.38));mix-blend-mode:screen}
.title{font-size:30px;font-weight:950;letter-spacing:.4px;line-height:1;white-space:nowrap}.subtitle{font-size:13px;color:#9bb9d8;margin-top:7px;white-space:nowrap;opacity:.95}
.headerRight{display:flex;align-items:center;gap:10px}.headerControls{display:flex;align-items:center;gap:8px}.topBtn{border:1px solid rgba(92,200,255,.35);border-radius:999px;padding:10px 15px;color:#fff;font-weight:950;cursor:pointer;white-space:nowrap;font-size:14px}
.topBtn.pause{background:rgba(151,103,12,.98);border-color:#ffd166}.topBtn.done{background:rgba(8,117,75,.98);border-color:#3ff2a3}.topBtn.cancel{background:rgba(127,35,58,.98);border-color:#ff5c7a}.topBtn.retry{background:rgba(58,82,154,.98);border-color:#7ee5ff}.topBtn:disabled,.refillBtn:disabled{opacity:.35;filter:grayscale(1);cursor:not-allowed}
.miniLink{color:#9edcff;text-decoration:none;font-size:12px;white-space:nowrap}.clock{color:#c8def6;font-size:15px;min-width:70px;text-align:right}.badge{padding:9px 17px;border-radius:999px;background:rgba(12,120,80,.22);border:1px solid rgba(63,242,163,.55);color:#8dffc8;font-weight:950;min-width:74px;text-align:center}
.statusBar{height:48px;margin:10px 12px 0 12px;border:1px solid rgba(92,200,255,.24);border-radius:18px;background:linear-gradient(90deg,rgba(9,33,59,.96),rgba(4,16,31,.92));display:flex;align-items:center;justify-content:space-between;padding:0 18px;box-shadow:0 10px 26px rgba(0,0,0,.22)}
.bigState{font-size:23px;font-weight:950;color:#f1fbff;white-space:nowrap}.bigMsg{font-size:16px;color:#b8d2ef;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;margin-left:18px;flex:1}.safeToRefill{color:#3ff2a3;text-shadow:0 0 14px rgba(63,242,163,.35)}.warnState{color:#ffd166;text-shadow:0 0 14px rgba(255,209,102,.25)}.errState{color:#ff7b93;text-shadow:0 0 14px rgba(255,92,122,.25)}
.main{height:calc(100vh - 78px - 48px - 92px - 24px);min-height:540px;display:grid;grid-template-columns:55% 25% 20%;gap:10px;padding:10px 12px 0 12px}.panel{border:1px solid rgba(92,200,255,.22);border-radius:17px;background:rgba(7,22,41,.88);box-shadow:0 14px 36px rgba(0,0,0,.25);overflow:hidden;min-height:0}
.panelTitle{height:36px;display:flex;align-items:center;justify-content:space-between;padding:0 13px;color:#dff8ff;font-weight:950;font-size:15px;background:rgba(10,34,59,.82);border-bottom:1px solid rgba(92,200,255,.12)}.panelTitle small{color:#96b7d6;font-size:11px;font-weight:700}
.mainVision{display:grid;grid-template-rows:36px 1fr}.mainVision img{width:100%;height:100%;object-fit:contain;background:#000814;display:block}.midCol{display:grid;grid-template-rows:45% 55%;gap:10px;min-height:0}.stateCard{padding:13px;display:flex;flex-direction:column;height:100%;overflow:hidden}
.kv{display:grid;grid-template-columns:88px 1fr;gap:7px 9px;font-size:15px;line-height:1.24}.k{color:#91abc9}.v{font-weight:950;color:#f1fbff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.message{margin-top:10px;padding:10px;border-radius:13px;background:rgba(2,10,22,.68);border:1px solid rgba(92,200,255,.16);font-size:14px;line-height:1.35;min-height:50px;overflow:hidden}
.progressFlow{display:grid;grid-template-columns:repeat(7,1fr);gap:6px;margin-top:9px}.stage{border:1px solid rgba(92,200,255,.18);border-radius:11px;padding:7px 4px;text-align:center;color:#91abc9;background:rgba(16,45,76,.6);font-size:12px;font-weight:800}.stage.active{background:rgba(22,121,83,.72);border-color:#3ff2a3;color:#dfffea}
.refillMini{display:grid;grid-template-columns:repeat(4,1fr);gap:7px;margin-top:9px}.refillBtn{border:1px solid rgba(92,200,255,.32);border-radius:12px;padding:9px 6px;color:#fff;font-weight:950;font-size:13px;cursor:pointer}.refillBtn.pause{background:rgba(151,103,12,.95);border-color:#ffd166}.refillBtn.done{background:rgba(8,117,75,.95);border-color:#3ff2a3}.refillBtn.cancel{background:rgba(127,35,58,.95);border-color:#ff5c7a}.refillBtn.retry{background:rgba(58,82,154,.95);border-color:#7ee5ff}.refillBtn:disabled{opacity:.35;filter:grayscale(1);cursor:not-allowed}.refillAction{margin-top:7px;color:#9fb8d6;font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sensors{display:grid;grid-template-columns:1fr 1fr;grid-auto-rows:1fr;gap:8px;padding:10px;height:calc(100% - 36px)}.camCard{display:flex;flex-direction:column;min-height:0}.camCard .label{font-size:12px;color:#9fb8d6;font-weight:900;margin-bottom:5px}.camCard img{width:100%;height:100%;object-fit:cover;background:#000814;border:1px solid rgba(92,200,255,.2);border-radius:10px}
.rightCol{display:grid;grid-template-rows:34% 28% 38%;gap:10px;min-height:0}.traceLog{height:calc(100% - 36px);padding:10px;background:rgba(2,10,22,.72);overflow:hidden;font-family:Consolas,Monaco,monospace;font-size:11px;line-height:1.28}.traceItem{padding:3px 0;border-bottom:1px solid rgba(92,200,255,.08);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.traceINFO{color:#aee8ff}.traceWARN{color:#ffd166}.traceALARM,.traceFAULT{color:#ff7b93}.traceModule{display:inline-block;min-width:72px;color:#7ee5ff;font-weight:900}.alarmBox{margin-top:8px;padding:8px;border-radius:10px;background:rgba(87,35,18,.55);border:1px solid rgba(255,209,102,.28);color:#ffd166;font-size:12px;min-height:32px}.verifyPane{display:grid;grid-template-rows:36px 1fr;min-height:0}.verifyImg{width:100%;height:100%;object-fit:contain;background:#000814;display:block}.finalPane{padding:13px;height:100%;display:flex;flex-direction:column;overflow:hidden}
.finalState{padding:13px;border-radius:14px;background:rgba(3,14,28,.84);border:1px solid rgba(92,200,255,.18);font-size:21px;font-weight:950;color:#7ee5ff;min-height:58px}.finalState.warn{color:#ffd166;border-color:rgba(255,209,102,.45)}.finalState.err{color:#ff7b93;border-color:rgba(255,92,122,.45)}.finalSub{margin-top:9px;color:#9fb8d6;font-size:13px;line-height:1.35;overflow:hidden}.debugLinks{margin-top:auto;display:flex;gap:10px;flex-wrap:wrap}.debugLinks a{color:#8bdcff;text-decoration:none;font-size:12px}
.stats{height:92px;margin:10px 12px 12px 12px;display:grid;grid-template-columns:repeat(9,1fr);gap:8px}.stat{border:1px solid rgba(92,200,255,.2);border-radius:15px;background:rgba(9,28,50,.9);display:flex;flex-direction:column;align-items:center;justify-content:center;min-width:0}.num{font-size:26px;color:#7ee5ff;font-weight:950;line-height:1}.lbl{font-size:12px;color:#8ca8c6;margin-top:6px;white-space:nowrap}.hidden{display:none!important}
@media (max-width:1350px){.title{font-size:24px}.subtitle{font-size:12px}.topBtn{padding:8px 10px;font-size:12px}.main{grid-template-columns:52% 27% 21%}.num{font-size:22px}.lbl{font-size:10px}}
</style>
</head>
<body>
<div class="header"><div class="brand"><img class="logoImg" src="__MINTH_LOGO__"><div><div class="title">Minth G2 工业人形机器人智能拣选系统</div><div class="subtitle">AI视觉识别 · 深度感知 · 双臂协同抓取 · 安全补料流程 · Batch Inventory</div></div></div><div class="headerRight"><div class="headerControls"><button class="topBtn pause" onclick="refillAction('request')">申请补料</button><button class="topBtn done" onclick="refillAction('done')">补料完成</button><button class="topBtn cancel" onclick="refillAction('cancel')">取消补料</button></div><a class="miniLink" href="/refill.html">补料控制页</a><div class="clock" id="clock">--:--:--</div><div id="safety" class="badge">AUTO</div></div></div>
<div class="statusBar"><div class="bigState" id="big_state">WAITING</div><div class="bigMsg" id="big_msg">等待机器人状态...</div></div>
<div class="main">
  <div class="panel mainVision"><div class="panelTitle"><span>主视觉 Head RGB · AI Detection</span><small id="model_path">--</small></div><img id="cam" src="/snapshot/head?init=1"></div>
  <div class="midCol">
    <div class="panel"><div class="panelTitle"><span>机器人状态 / AI Decision Trace</span><small id="fetch_status">--</small></div><div class="stateCard">
      <div class="kv"><div class="k">State</div><div class="v" id="state">--</div><div class="k">Step</div><div class="v" id="step">--</div><div class="k">Target</div><div class="v" id="target">--</div><div class="k">Arm</div><div class="v" id="arm">--</div><div class="k">Verify</div><div class="v" id="verify">--</div><div class="k">Batch</div><div class="v" id="batch_status">--</div><div class="k">Refill</div><div class="v" id="refill_status">--</div><div class="k">Elapsed</div><div class="v" id="elapsed">--</div></div>
      <div class="message" id="message">--</div><div class="refillAction" id="stage_hint">流程状态：等待数据</div><div class="progressFlow seven"><div class="stage" id="st_scan">扫描</div><div class="stage" id="st_select">选择</div><div class="stage" id="st_depth">深度</div><div class="stage" id="st_grasp">抓取</div><div class="stage" id="st_verify">验证</div><div class="stage" id="st_drop">放箱</div><div class="stage" id="st_return">返回</div></div>
      <div class="refillMini"><button class="refillBtn pause" onclick="refillAction('request')">申请补料</button><button class="refillBtn done" onclick="refillAction('done')">补料完成</button><button class="refillBtn cancel" onclick="refillAction('cancel')">取消补料</button></div><div class="refillAction" id="refill_action_status">补料按钮：等待操作</div></div></div>
    <div class="panel"><div class="panelTitle"><span>实时多传感器 / Snapshot Streams</span><small id="camera_count">--</small></div><div class="sensors"><div class="camCard"><div class="label">Head RGB</div><img id="head_color" src="/snapshot/head_color?init=1"></div><div class="camCard"><div class="label">Head Depth</div><img id="head_depth" src="/snapshot/head_depth?init=1"></div><div class="camCard"><div class="label">Left Hand</div><img id="hand_left" src="/snapshot/hand_left?init=1"></div><div class="camCard"><div class="label">Right Hand</div><img id="hand_right" src="/snapshot/hand_right?init=1"></div><div class="camCard hidden"><div class="label">Hand Depth</div><img id="hand_depth" src="/snapshot/hand_left_depth?init=1"></div></div></div>
  </div>
  <div class="rightCol"><div class="panel verifyPane"><div class="panelTitle"><span>抓后验证</span><small>Verify</small></div><img class="verifyImg" id="verify_img" src="/snapshot/verify?init=1"></div><div class="panel"><div class="panelTitle"><span>最终状态 / 工业审计</span><small>Final State</small></div><div class="finalPane"><div class="finalState" id="final_state">RUNNING</div><div class="finalSub" id="final_sub">清空状态、库存地图、补料批次将在这里显示。</div><div class="alarmBox" id="alarm_box">Current Alarm: none</div><div class="alarmBox" id="last_pick_box">Last Pick: none</div><div style="height:8px"></div><img class="verifyImg" style="height:32%;border-radius:12px;border:1px solid rgba(92,200,255,.16)" id="drop_img" src="/snapshot/drop?init=1"><div class="debugLinks"><a href="/debug/status">调试状态</a><a href="/refill.html">独立补料页</a><a href="/api/status">API状态</a></div></div></div><div class="panel"><div class="panelTitle"><span>AI Runtime Trace</span><small>YOLO + Demo Policy</small></div><div class="traceLog" id="ai_trace"><div class="traceItem traceINFO"><span class="traceModule">SYSTEM</span>等待运行数据...</div></div></div></div>
</div>
<div class="stats"><div class="stat"><div class="num" id="picked">0</div><div class="lbl">Picked</div></div><div class="stat"><div class="num" id="success">0</div><div class="lbl">Success</div></div><div class="stat"><div class="num" id="verified">0</div><div class="lbl">Verified</div></div><div class="stat"><div class="num" id="neighbors">0</div><div class="lbl">Neighbors</div></div><div class="stat"><div class="num" id="probable">0</div><div class="lbl">待复核</div></div><div class="stat"><div class="num" id="avg">0</div><div class="lbl">Avg(s)</div></div><div class="stat"><div class="num" id="faults">0</div><div class="lbl">Faults</div></div><div class="stat"><div class="num" id="batch_num">1</div><div class="lbl">Batch</div></div><div class="stat"><div class="num" id="cameras">0/0</div><div class="lbl">Cameras</div></div></div>
<script>
const flowMap = {scan:"st_scan", select:"st_select", depth:"st_depth", compute_depth:"st_depth", grasp:"st_grasp", verify:"st_verify", drop:"st_drop", return:"st_return", ready:"st_return"};
function setText(id, value){ const el=document.getElementById(id); if(el) el.textContent = (value ?? "--"); }
function setActiveFlow(flow){["st_scan","st_select","st_depth","st_grasp","st_verify","st_drop","st_return"].forEach(id=>document.getElementById(id)?.classList.remove("active")); const id = flowMap[flow] || flowMap[String(flow||"").toLowerCase()]; if(id) document.getElementById(id)?.classList.add("active");}
function friendlyVerify(v){const m={verified_success:"目标已移除",verified_success_with_neighbors:"目标已移除，相邻料仍在",probable_success:"待复核成功",verify_failed:"验证未通过",lower_uncertain:"下排不确定，正在复查",failed:"失败"};return m[v]||v||"--";}
function updateBigState(s){const finalState=s.final_state||"";const refill=s.refill_state||"AUTO";let label=`${(s.state||"--").toUpperCase()} · Batch ${s.batch_id||1} · ${refill} · Picked ${s.picked||0}`;if(finalState&&finalState!=="RUNNING"){label+=" · "+finalState;}const big=document.getElementById("big_state");const msg=document.getElementById("big_msg");big.textContent=label;big.className="bigState";if(refill==="SAFE_TO_REFILL"){big.classList.add("safeToRefill");}if(finalState.includes("NOT_CLEAR")||finalState.includes("MANUAL")){big.classList.add("warnState");}if((s.state||"").includes("fault")){big.classList.add("errState");}msg.textContent=s.message||"";}
function renderTrace(s){const el=document.getElementById("ai_trace");if(el){const arr=(s.ai_trace||[]).slice(-34);if(arr.length===0){el.innerHTML='<div class="traceItem traceINFO"><span class="traceModule">SYSTEM</span>等待运行数据...</div>';}else{el.innerHTML=arr.map(x=>{const lvl=(x.level||'INFO');const mod=(x.module||'SYS');const ts=(x.ts||'');const msg=(x.message||'');return `<div class="traceItem trace${lvl}"><span>${ts}</span> <span class="traceModule">${mod}</span>${msg}</div>`;}).join('');el.scrollTop=el.scrollHeight;}}const ab=document.getElementById("alarm_box");if(ab){const a=s.current_alarm||{};ab.textContent=a.message?`Current Alarm: ${a.level||''} ${a.module||''} · ${a.message}`:'Current Alarm: none';}const lb=document.getElementById('last_pick_box');if(lb){const p=s.last_pick_summary||{};lb.textContent=p.pick?`Last Pick #${p.pick}: ${p.row||''} ${p.arm||''} · ${p.quality_grade||p.status||''} · ${p.cycle_s||''}s · effort ${p.gripper_effort||'--'} · ${p.slot||''}`:'Last Pick: none';}}function updateFinal(s){const fs=document.getElementById("final_state");const sub=document.getElementById("final_sub");const finalState=s.final_state||(s.state==="finished"?"FINISHED":"RUNNING");fs.textContent=finalState;fs.className="finalState";if(finalState.includes("NOT_CLEAR")||finalState.includes("MANUAL"))fs.classList.add("warn");if(finalState.includes("FAULT")||finalState.includes("FAIL"))fs.classList.add("err");const inv=s.inventory||{};const q=s.quality_summary||{}; const cm=s.cycle_metrics||{}; const o=s.oee||{}; sub.textContent=`Batch ${s.batch_id||1} · Picked ${s.picked||0} · Confirmed ${q.confirmed_total??s.confirmed_success??0} · ReviewEvidence ${q.REVIEW_WITH_GRIPPER_EVIDENCE??0} · NG ${q.NG??0} · AvgPick ${cm.avg_pick_cycle_s??s.avg_cycle_s??"--"}s · OEE A/P/Q ${o.availability??"--"}/${o.performance??"--"}/${o.quality??"--"} · ${s.clear_reason||""}`;}
async function refresh(){try{const r=await fetch("/api/status?ts="+Date.now(),{cache:"no-store"});if(!r.ok){throw new Error("HTTP "+r.status);}const s=await r.json();window.__lastStatusOK=new Date().toLocaleTimeString();setText("state",s.state);setText("step",s.step);setText("target",s.target_label||s.target||"--");setText("arm",s.arm||"--");setText("verify",friendlyVerify(s.verify_status||s.verify||s.status));setText("batch_status","batch="+(s.batch_id??1));setText("refill_status",s.refill_state||"AUTO");
    const canDone = !!s.refill_can_done || s.refill_state === "SAFE_TO_REFILL";
    const td = document.getElementById("top_refill_done"); if(td) td.disabled = !canDone;
    const md = document.getElementById("mini_refill_done"); if(md) md.disabled = !canDone;setText("elapsed",(s.cycle_elapsed_s!==undefined)?("C "+s.cycle_elapsed_s+"s / T "+(s.task_elapsed_s||0)+"s"):"--");setText("fetch_status","OK "+window.__lastStatusOK+" #"+(s.ui_seq??0));setText("message",s.message||"");setText("model_path",s.model_path?s.model_path.split("/").slice(-3).join("/"):"--");document.getElementById("safety").textContent=s.safety_mode||"AUTO";document.getElementById("clock").textContent=new Date().toLocaleTimeString();setText("picked",s.picked||0);setText("success",s.success||0);setText("verified",s.verified||0);setText("neighbors",s.verified_neighbors||0);setText("probable",s.probable||0);setText("avg",s.avg_cycle_s||0);setText("faults",s.fail||0);setText("batch_num",s.batch_id||1);const cs=s.camera_status||{};const disabled=cs.disabled||[];const online=cs.online_count??cs.online??"";const total=cs.total_count??cs.total??"";setText("camera_count",online&&total?`${online}/${total} Online`:"");setText("cameras",online&&total?`${online}/${total}`:(s.cameras||"--"));function hideIfUnavailable(id,key){const el=document.getElementById(id);if(!el)return;const card=el.closest(".camCard");if(disabled.includes(key)){if(card)card.classList.add("hidden");}else{if(card)card.classList.remove("hidden");}}hideIfUnavailable("hand_depth","left_hand_depth");hideIfUnavailable("hand_left","left_hand_rgb");hideIfUnavailable("hand_right","right_hand_rgb");setActiveFlow(s.flow_step||s.step);
    const hintMap={scan:"正在扫描识别目标",select:"正在选择目标和左右手",depth:"正在采集深度/TF坐标",compute_depth:"正在采集深度/TF坐标",grasp:"正在执行抓取动作",verify:"正在抓后验证",drop:"正在放入料箱",return:"正在返回待机位",ready:"已回到待机位"};
    setText("stage_hint","流程状态："+(hintMap[s.flow_step]||hintMap[s.step]||"自动运行中"));
    updateBigState(s);updateFinal(s);renderTrace(s);}catch(e){setText("fetch_status","ERR "+e.message);setText("message","Dashboard status fetch failed: "+e.message);}}
async function refillAction(action){const el=document.getElementById("refill_action_status");if(action==="done"){const b=document.getElementById("top_refill_done")||document.getElementById("mini_refill_done");if(b&&b.disabled){if(el)el.textContent="补料完成需等待 SAFE_POSE_OK / SAFE_TO_REFILL";return;}}if(el)el.textContent="发送中: "+action;try{const r=await fetch("/api/refill/"+action+"?ts="+Date.now(),{cache:"no-store"});const s=await r.json();if(!r.ok||!s.ok){throw new Error(s.error||("HTTP "+r.status));}if(el)el.textContent="OK: "+action+" batch="+(s.batch_id??"--")+" state="+(s.refill_state||"");refresh();}catch(e){if(el)el.textContent="ERR: "+e.message;}}
function refreshSnapshots(){const ts=Date.now();const setImg=(id,path)=>{const el=document.getElementById(id);if(el&&!el.closest(".hidden")){el.src=path+"?ts="+ts;}};setImg("cam","/snapshot/head_hq", "/snapshot/head");setImg("head_color","/snapshot/head_color");setImg("head_depth","/snapshot/head_depth");setImg("hand_left","/snapshot/hand_left");setImg("hand_right","/snapshot/hand_right");setImg("hand_depth","/snapshot/hand_left_depth");setImg("verify_img","/snapshot/verify");setImg("drop_img","/snapshot/drop");}
setInterval(refresh,500);setInterval(refreshSnapshots,900);refresh();refreshSnapshots();
</script>
</body>
</html>"""



def _row_en(row_name):
    if row_name == "下排":
        return "lower"
    if row_name == "上排":
        return "upper"
    return _safe_file_part(row_name)

def _arm_en(arm):
    if arm == "left":
        return "left"
    if arm == "right":
        return "right"
    return _safe_file_part(arm)


def _safe_file_part(s):
    try:
        return "".join(c if (str(c).isalnum() or c in "-_") else "_" for c in str(s))[:80]
    except Exception:
        return "unknown"


def _draw_label(img, text, org, color, scale=0.55, thickness=1):
    try:
        x, y = int(org[0]), int(org[1])
        cv2.putText(img, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
        cv2.putText(img, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    except Exception:
        pass


def _draw_bbox(img, bbox, color, label=None, thickness=2):
    try:
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        h, w = img.shape[:2]
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        if label:
            _draw_label(img, label, (x1, max(18, y1 - 6)), color, scale=0.48, thickness=1)
    except Exception:
        pass


def _save_verify_debug_image(
    bgr,
    target_det,
    dets,
    best_match,
    status,
    info,
    row_name,
    arm,
    pick_id=None,
):
    """
    v49：保存抓后验证调试图。
    红框：抓前原目标 bbox
    绿框：抓后所有 YOLO 框
    黄框：best match
    """
    if not VERIFY_DEBUG_SAVE_IMAGES:
        return None

    try:
        if bgr is None:
            return None

        os.makedirs(VERIFY_DEBUG_DIR, exist_ok=True)
        canvas = bgr.copy()

        # 抓后所有检测框：绿色
        if VERIFY_DEBUG_DRAW_ALL_DETS:
            for i, d in enumerate(dets or []):
                try:
                    # v50：绿色框只画框，不再给每个框写文字，避免画面太乱。
                    _draw_bbox(canvas, d.get("bbox", [0, 0, 0, 0]), (0, 180, 0), label=None, thickness=1)
                except Exception:
                    pass

        # 原目标：红色
        if target_det is not None and target_det.get("bbox") is not None:
            _draw_bbox(
                canvas,
                target_det.get("bbox"),
                (0, 0, 255),
                label=f"BEFORE target ({target_det.get('cx')},{target_det.get('cy')})",
                thickness=3,
            )

        # best match：黄色
        if best_match is not None and best_match.get("det") is not None:
            d = best_match.get("det")
            _draw_bbox(
                canvas,
                d.get("bbox", [0, 0, 0, 0]),
                (0, 255, 255),
                label=f"BEST IoU={best_match.get('iou', 0):.2f} dist={best_match.get('dist', 999):.1f}",
                thickness=3,
            )

        # 顶部文字
        row_label = _row_en(row_name)
        arm_label = _arm_en(arm)
        lines = [
            f"{SCRIPT_VERSION} verify pick={pick_id} row={row_label} arm={arm_label} status={status}",
            f"IoU={float(info.get('same_iou', 0.0)):.2f} dist={info.get('same_center_dist')} near={info.get('near_count', 0)} conf={float(info.get('best_conf', 0.0)):.2f}",
            f"reason={info.get('reason', '')}",
            "red=before target  green=after boxes  yellow=best match",
        ]

        y = 24
        for line in lines:
            _draw_label(canvas, line, (10, y), (255, 255, 255), scale=0.54, thickness=1)
            y += 23

        pid = f"{int(pick_id):03d}" if pick_id is not None else "xxx"
        fname = (
            f"{SCRIPT_VERSION}_pick{pid}_"
            f"{_row_en(row_name)}_{_arm_en(arm)}_{_safe_file_part(status)}.jpg"
        )
        path = os.path.join(VERIFY_DEBUG_DIR, fname)

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(VERIFY_DEBUG_JPEG_QUALITY)]
        ok = cv2.imwrite(path, canvas, encode_param)
        if ok:
            dashboard_publish_image(path, "latest_verify.jpg")
            print(f"  [验证图] 调试图已保存: {path}")
            return path

        print(f"  [验证图] 调试图保存失败: {path}")
        return None

    except Exception as e:
        print(f"  [验证图] 调试图保存异常: {e}")
        return None


def verify_target_removed_precise(camera, target_det, row_name, target_depth=None, pick_id=None, arm=None):
    """
    v48：抓后同目标验证。
    核心：判断“原来那一根是否还在”，不是简单看原位置附近有没有任意铝型条。

    返回:
      ("verified_success", info)  原目标消失/明显移动
      ("verified_success_with_neighbors", info)  原目标已离开，但附近还有其他料
      ("probable_success", info)  状态可接受但证据不足
      ("verify_failed", info)     原 bbox 高重合、中心接近，疑似空抓
      ("unknown", info)           图像/检测异常，不作为硬失败
    """
    info = {
        "same_iou": 0.0,
        "same_center_dist": None,
        "near_count": 0,
        "best_conf": 0.0,
        "reason": "",
        "debug_path": "",
    }

    try:
        if target_det is None:
            info["reason"] = "no_target_det"
            return "unknown", info

        old_cx = int(target_det.get("cx", -999))
        old_cy = int(target_det.get("cy", -999))
        old_bbox = target_det.get("bbox", None)
        if old_cx < 0 or old_cy < 0 or old_bbox is None:
            info["reason"] = "bad_target_snapshot"
            return "unknown", info

        old_area = _bbox_area(old_bbox)
        fail_center = POST_VERIFY_CENTER_FAIL_PX_UPPER if row_name == "上排" else POST_VERIFY_CENTER_FAIL_PX_LOWER
        near_warn = POST_VERIFY_NEAR_WARN_PX_UPPER if row_name == "上排" else POST_VERIFY_NEAR_WARN_PX_LOWER

        print("  [视觉验证] 复查原目标 bbox/中心，判断同一根是否仍在")
        img = safe_get_latest_image(camera, COLOR_CAM, retries=5, sleep_s=0.16, name="verify_precise_after_lift")
        bgr = decode_color(img)
        if bgr is None:
            info["reason"] = "image_decode_failed"
            print("  [视觉验证] 图像无效，状态 unknown")
            return "unknown", info

        dets = detect_aluminum(bgr)
        if not dets:
            status = "verified_success"
            info["reason"] = "no_detection_after_pick"
            info["debug_path"] = _save_verify_debug_image(
                bgr, target_det, dets, None, status, info, row_name, arm, pick_id=pick_id
            ) or ""
            print("  [视觉验证] 抓后未检测到铝型条，确认原目标已离开")
            return status, info

        best_same = None
        best_score = -1.0
        near_count = 0

        for d in dets:
            try:
                conf = float(d.get("conf", 0.0))
                if conf < POST_VERIFY_CONF_THRES:
                    continue

                dist = _center_distance_det(target_det, d)
                iou = _iou_bbox(old_bbox, d.get("bbox", old_bbox))
                area_ratio = _bbox_area(d.get("bbox", old_bbox)) / max(1.0, old_area)

                if dist <= near_warn:
                    near_count += 1

                same_size = POST_VERIFY_MIN_AREA_RATIO <= area_ratio <= POST_VERIFY_MAX_AREA_RATIO
                score = iou * 2.0 + max(0.0, (near_warn - dist) / max(1.0, near_warn)) + (0.25 if same_size else 0.0)

                if score > best_score:
                    best_score = score
                    best_same = {
                        "det": d,
                        "dist": dist,
                        "iou": iou,
                        "conf": conf,
                        "area_ratio": area_ratio,
                        "same_size": same_size,
                    }
            except Exception:
                continue

        info["near_count"] = near_count

        if best_same is None:
            status = "probable_success"
            info["reason"] = "no_valid_compare_detection"
            info["debug_path"] = _save_verify_debug_image(
                bgr, target_det, dets, None, status, info, row_name, arm, pick_id=pick_id
            ) or ""
            print("  [视觉验证] 抓后有框，但没有可比较的有效框，按 probable_success")
            return status, info

        info["same_iou"] = float(best_same["iou"])
        info["same_center_dist"] = float(best_same["dist"])
        info["best_conf"] = float(best_same["conf"])
        info["area_ratio"] = float(best_same["area_ratio"])

        is_same_target = (
            best_same["iou"] >= POST_VERIFY_IOU_FAIL
            and best_same["dist"] <= fail_center
            and bool(best_same["same_size"])
        )

        if is_same_target:
            status = "verify_failed"
            info["reason"] = "same_target_still_present"
            info["debug_path"] = _save_verify_debug_image(
                bgr, target_det, dets, best_same, status, info, row_name, arm, pick_id=pick_id
            ) or ""
            print(
                f"  [视觉验证] verify_failed：原目标高重合仍在 "
                f"iou={best_same['iou']:.2f} dist={best_same['dist']:.1f}px "
                f"conf={best_same['conf']:.2f} area_ratio={best_same['area_ratio']:.2f}"
            )
            return status, info

        if near_count > 0:
            # v50：如果 best match 与原目标 IoU低、中心距离足够远，
            # 说明原目标已经离开，只是旁边/上排还有料，不应再叫 probable。
            if best_same["iou"] < POST_VERIFY_NEIGHBOR_IOU_MAX and best_same["dist"] > POST_VERIFY_NEIGHBOR_DIST_MIN:
                status = "verified_success_with_neighbors"
                info["reason"] = "target_removed_neighbors_remain"
                msg_status = "verified_success_with_neighbors"
            else:
                status = "probable_success"
                info["reason"] = "nearby_detections_but_not_same"
                msg_status = "probable_success"

            info["debug_path"] = _save_verify_debug_image(
                bgr, target_det, dets, best_same, status, info, row_name, arm, pick_id=pick_id
            ) or ""
            print(
                f"  [AI判断] {msg_status}：附近还有料，但原目标不像还在 "
                f"best_iou={best_same['iou']:.2f} dist={best_same['dist']:.1f}px "
                f"near_count={near_count}"
            )
            return status, info

        status = "verified_success"
        info["reason"] = "target_area_clear"
        info["debug_path"] = _save_verify_debug_image(
            bgr, target_det, dets, best_same, status, info, row_name, arm, pick_id=pick_id
        ) or ""
        print(
            f"  [视觉验证] verified_success：原目标区域清空 "
            f"best_iou={best_same['iou']:.2f} dist={best_same['dist']:.1f}px"
        )
        return status, info

    except Exception as e:
        info["reason"] = f"exception:{e}"
        print(f"  [视觉验证] 验证异常：{e}；状态 unknown")
        return "unknown", info


def verify_pick_removed_after_lift(camera, target_det, row_name):
    """
    兼容旧接口：True 表示可计数，False 表示疑似空抓。
    v48 内部使用 verify_target_removed_precise。
    """
    status, _ = verify_target_removed_precise(camera, target_det, row_name)
    return status in ("verified_success", "verified_success_with_neighbors", "probable_success", "unknown")



def left_grasp_z_down_comp_for_row(bz):
    """v31：左手抓取点分排下移。"""
    return UPPER_LEFT_GRASP_Z_DOWN_COMP if bz > 1.0 else LOWER_LEFT_GRASP_Z_DOWN_COMP


def right_grasp_z_down_comp_for_row(bz):
    """v31：右手抓取点分排下移。上排5cm，下排6cm。"""
    return UPPER_RIGHT_GRASP_Z_DOWN_COMP if bz > 1.0 else LOWER_RIGHT_GRASP_Z_DOWN_COMP



def is_right_lower_corner_mode(row_name, arm, by):
    """v35：最右侧下排右手保守模式。"""
    try:
        return row_name == "下排" and arm == "right" and float(by) < RIGHT_LOWER_CORNER_Y_TH
    except Exception:
        return False




def _set_pending_target_from_choice(row_name, choice, source=""):
    """
    v51：严格清空复查发现可信目标后保存起来，下一轮直接抓，避免重新扫描时深度/角度变化导致目标丢失。
    choice:
      lower/upper choice = (det, depth, bp, arm, mode)
    """
    if not ENABLE_PENDING_TARGET_FROM_CLEAR or choice is None:
        return
    try:
        det, depth, bp, arm, mode = choice
        run._pending_target = {
            "row_name": row_name,
            "det": dict(det),
            "depth": float(depth),
            "bp": [float(bp[0]), float(bp[1]), float(bp[2])],
            "arm": arm,
            "mode": mode,
            "source": source,
            "created_at": time.time(),
        }
        run._pending_target_set_count = int(getattr(run, "_pending_target_set_count", 0)) + 1
        print(
            f"  [pending目标] 已保存{row_name}可信目标，下一轮直接接管: "
            f"source={source} conf={det.get('conf',0):.2f} pixel=({det.get('cx')},{det.get('cy')}) "
            f"depth={float(depth):.3f} base=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f}) arm={arm}"
        )
    except Exception as e:
        print(f"  [pending目标] 保存失败: {e}")


def _pop_pending_target():
    try:
        p = getattr(run, "_pending_target", None)
        if p is not None:
            run._pending_target = None
            run._pending_target_used_count = int(getattr(run, "_pending_target_used_count", 0)) + 1
        return p
    except Exception:
        return None


def _artifact_key_from_det(det):
    try:
        cx = int(det.get("cx", 0))
        cy = int(det.get("cy", 0))
        return (round(cx / ARTIFACT_KEY_GRID_PX), round(cy / ARTIFACT_KEY_GRID_PX))
    except Exception:
        return ("bad", "bad")


def _det_area(det):
    try:
        return _bbox_area(det.get("bbox", [0, 0, 0, 0]))
    except Exception:
        return 999999.0


def _record_artifact_depth_fail(det, context=""):
    """
    v51：重复小面积深度失败候选，大概率是挂钩/黑框/反光边缘。
    达到阈值后返回 True，表示本次可作为 artifact 忽略，不再阻塞清空确认。
    """
    if not ARTIFACT_IGNORE_ENABLE:
        return False
    try:
        k = _artifact_key_from_det(det)
        area = _det_area(det)
        d = getattr(run, "_artifact_depth_fail_counts", {})
        cnt = int(d.get(k, 0)) + 1
        d[k] = cnt
        run._artifact_depth_fail_counts = d
        if area <= ARTIFACT_SMALL_AREA and cnt >= ARTIFACT_DEPTH_FAIL_ROUNDS:
            run._artifact_ignore_count = int(getattr(run, "_artifact_ignore_count", 0)) + 1
            print(
                f"  [假框抑制] {context} 小面积候选连续深度失败，按artifact忽略: "
                f"key={k} area={area:.0f} cnt={cnt} pixel=({det.get('cx')},{det.get('cy')})"
            )
            return True
        else:
            print(
                f"  [假框记录] {context} 深度失败候选 key={k} area={area:.0f} cnt={cnt}/"
                f"{ARTIFACT_DEPTH_FAIL_ROUNDS}"
            )
    except Exception as e:
        print(f"  [假框记录] 异常: {e}")
    return False



def _enter_upper_only_now(reason=""):
    """v52：下排已确认清空时，立即进入上排清理模式。"""
    if not UPPER_ONLY_IMMEDIATE_AFTER_LOWER_EMPTY:
        return False
    try:
        run._upper_only_mode = True
        run._no_lower_streak = UPPER_ONLY_NO_LOWER_STREAK
        run._upper_only_no_trust_streak = 0
        print(f"  [任务状态] 下排已确认清空，立即进入上排清理模式：{reason}")
        voice_say("下排已确认清空，机器人切换到上排清理模式。请勿靠近。")
        return True
    except Exception as e:
        print(f"  [任务状态] 设置upper_only失败: {e}")
        return False


def ensure_upper_grasp_posture(robot, row_name):
    """
    v53：上排抓取前的姿态保险。
    同一轮只执行一次，避免重复直腰命令拖节拍。
    """
    if row_name != "上排" or not FORCE_UPPER_UPRIGHT_BEFORE_GRASP:
        return True

    try:
        if UPPER_POSTURE_GUARD_ONCE_PER_ROUND and bool(getattr(run, "_upper_posture_checked_this_round", False)):
            print("  [姿态安全] 本轮已确认过直腰上排姿态，跳过重复腰部命令")
            return True

        print("  [姿态安全] 上排抓取前强制确认直腰上排姿态，防止弯腰状态抓上排")
        ok = body_joint_move(
            robot,
            UPPER_PICK_BODY_POS,
            speed=BODY_SPEED_FAST_EMPTY,
            wait=WAIT_BODY_UPRIGHT,
            name="上排姿态保险-直腰",
            retry=2,
        )
        if ok:
            run._upper_posture_checked_this_round = True

        try:
            robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
            time.sleep(UPPER_GRASP_POSTURE_WAIT)
        except Exception:
            pass
        return bool(ok)
    except Exception as e:
        print(f"  [姿态安全] 异常: {e}")
        return False



def _record_lower_inventory_artifact(det, context="lower_inventory"):
    """
    v53：lower_inventory_scan 专用假框抑制。
    目的：下排清空后，料架挂钩/黑框/反光/上排投影框可能出现在 cy≈200~230，
    但深度连续失败。连续失败后不再阻塞进入上排。
    """
    if not LOWER_INVENTORY_ARTIFACT_ENABLE:
        return False

    try:
        cx = int(det.get("cx", 0))
        cy = int(det.get("cy", 0))
        area = _det_area(det)
        key = _artifact_key_from_det(det)

        # 只对中下部疑似下排区域做抑制；真正下排已经通过正式深度/base筛选抓取。
        if not (LOWER_INVENTORY_ARTIFACT_CY_MIN <= cy <= LOWER_INVENTORY_ARTIFACT_CY_MAX):
            return False

        # 面积过大不轻易忽略，避免把真实料误判 artifact。
        if area > LOWER_INVENTORY_ARTIFACT_AREA_MAX:
            print(
                f"  [下排库存artifact] 面积较大，不忽略: key={key} "
                f"pixel=({cx},{cy}) area={area:.0f}"
            )
            return False

        d = getattr(run, "_lower_inventory_artifact_counts", {})
        cnt = int(d.get(key, 0)) + 1
        d[key] = cnt
        run._lower_inventory_artifact_counts = d

        if cnt >= LOWER_INVENTORY_ARTIFACT_DEPTH_FAIL_ROUNDS:
            run._lower_inventory_artifact_ignore_count = int(
                getattr(run, "_lower_inventory_artifact_ignore_count", 0)
            ) + 1
            print(
                f"  [下排库存artifact抑制] {context} 连续深度失败，按假框处理: "
                f"key={key} pixel=({cx},{cy}) area={area:.0f} cnt={cnt}"
            )
            return True

        print(
            f"  [下排库存artifact记录] {context} 疑似假框深度失败: "
            f"key={key} pixel=({cx},{cy}) area={area:.0f} cnt={cnt}/"
            f"{LOWER_INVENTORY_ARTIFACT_DEPTH_FAIL_ROUNDS}"
        )
    except Exception as e:
        print(f"  [下排库存artifact记录] 异常: {e}")

    return False


def _has_raw_lower_hint(dets):
    """只看原始检测框是否疑似下排/料架下半区，不要求可抓。"""
    for d in dets or []:
        try:
            if float(d.get("conf", 0.0)) >= LOWER_INVENTORY_MIN_CONF and int(d.get("cy", 0)) >= 150:
                return True
        except Exception:
            pass
    return False


def lower_inventory_scan(robot, camera, tf_obj, intr, round_idx, reason=""):
    """
    v46：进入上排/确认清空前的下排库存复查。
    返回:
      ("found", lower_choice)    可直接抓下排
      ("uncertain", None)        看到疑似下排/深度异常/全部被done挡住，不允许抓上排或确认清空
      ("empty", None)            多角度没有任何下排迹象
    """
    print(f"  [下排库存复查] 开始：{reason}")
    dashboard_update(state="running", step="lower_inventory_check", flow_step="scan", message=f"下排库存复查中：{reason}", safety_mode="AUTO")
    raw_lower_seen = False
    done_blocked_seen = False
    depth_uncertain_seen = False
    artifact_only_seen = False
    artifact_blocked_count = 0
    saw_any_image = False

    # 确保腰部在下排观察姿态
    ok = body_joint_move(
        robot,
        PICK_STANDBY_BODY_POS,
        speed=BODY_SPEED_FAST_EMPTY,
        wait=WAIT_BODY_STANDBY,
        name="下排库存复查-弯腰",
        retry=2,
    )
    if not ok:
        print("  [下排库存复查] 弯腰失败，状态未知")
        return "uncertain", None

    for i, pose in enumerate(LOWER_INVENTORY_POSES, 1):
        try:
            print(f"    [下排库存复查] 头部角度 {i}/{len(LOWER_INVENTORY_POSES)}: {pose}")
            robot.move_head_joint(pose, HEAD_VEL)
            time.sleep(LOWER_CONFIRM_WAIT)
            flush_camera_frames(camera, n=1, sleep_s=0.08)

            img = safe_get_latest_image(camera, COLOR_CAM, retries=6, sleep_s=0.16, name=f"lower_inventory_{i}")
            bgr = decode_color(img)
            if bgr is None:
                print("    [下排库存复查] 当前角度图像无效")
                continue
            saw_any_image = True

            dets = detect_aluminum(bgr)
            if not dets:
                print("    [下排库存复查] 当前角度未检测到候选")
                continue

            if _has_raw_lower_hint(dets):
                # v53：raw pixel hint 只作提示，不能单独阻塞进入上排；
                # 是否阻塞由后续 depth/base 正式判断或非artifact深度失败决定。
                print("    [下排库存复查] 当前角度有raw下排像素提示，继续做深度/base确认")

            # 先尝试按正式下排选择器找可抓目标。
            choice = choose_best_lower_target(dets, camera, tf_obj, intr, round_idx, ignore_blocked=False)
            if choice is not None:
                det, depth, bp, arm, mode = choice
                try:
                    if GHOST_GUARD_EXTENDED_ENABLE and _is_main_ghost_target(det, depth, bp, row_name="下排"):
                        _handle_main_ghost_target(det, depth, bp, row_name="下排", context="lower_inventory")
                        continue
                except Exception:
                    pass
                print(
                    f"  [下排库存复查] 发现可信下排，可直接接管: "
                    f"conf={det['conf']:.2f} 像素({det['cx']},{det['cy']}) "
                    f"depth={depth:.3f} base=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f}) arm={arm}"
                )
                return "found", choice

            # v63：如果正式选择被 done_targets 冷却挡住，尝试忽略冷却再选一次。
            # 只对软成功/邻近成功区域解锁，避免最后一根下排卡死。
            override_choice = choose_best_lower_target(dets, camera, tf_obj, intr, round_idx, ignore_blocked=True)
            if override_choice is not None:
                odet, odepth, obp, oarm, omode = override_choice
                info = _target_done_match_info(odet, obp, round_idx)
                if info is not None and _should_regrab_lower_done(info, round_idx, context="lower_inventory_scan"):
                    print(
                        f"  [下排库存复查v63] 冷却解锁后发现可抓下排，直接接管: "
                        f"conf={odet['conf']:.2f} 像素({odet['cx']},{odet['cy']}) "
                        f"depth={odepth:.3f} base=({obp[0]:.3f},{obp[1]:.3f},{obp[2]:.3f}) arm={oarm}"
                    )
                    return "found", override_choice

            # 没有正式可抓目标时，判断是否存在“疑似下排但深度/几何/done 不确定”。
            for d in dets:
                try:
                    conf = float(d.get("conf", 0.0))
                    if conf < LOWER_INVENTORY_MIN_CONF:
                        continue

                    cx, cy = int(d.get("cx", 0)), int(d.get("cy", 0))
                    if cy < 130:
                        # 纯上排像素，不作为下排疑似
                        continue

                    depth = get_valid_depth_for_det(d, camera, row_hint="lower")
                    if depth is None:
                        if _record_lower_inventory_artifact(d, context="lower_inventory_depth"):
                            artifact_only_seen = True
                            artifact_blocked_count += 1
                            continue
                        depth_uncertain_seen = True
                        print(f"  [下排库存复查] 疑似下排像素({cx},{cy}) 深度失败，状态未知")
                        continue

                    bp = compute_base_pos(cx, cy, depth, tf_obj, intr, [0.0, 0.0, 0.0])
                    if bp is None:
                        if _record_lower_inventory_artifact(d, context="lower_inventory_tf"):
                            artifact_only_seen = True
                            artifact_blocked_count += 1
                            continue
                        depth_uncertain_seen = True
                        print(f"  [下排库存复查] 疑似下排像素({cx},{cy}) TF失败，状态未知")
                        continue

                    bx, by, bz = bp
                    if LOWER_INVENTORY_DEPTH_MIN <= depth <= LOWER_INVENTORY_DEPTH_MAX and bz <= LOWER_INVENTORY_BASE_Z_MAX:
                        raw_lower_seen = True
                        info = _target_done_match_info(d, bp, round_idx)
                        if info is not None:
                            done_blocked_seen = True
                            print(
                                f"  [下排库存复查] 看到下排候选但命中已处理冷却: "
                                f"pixel=({cx},{cy}) base=({bx:.3f},{by:.3f},{bz:.3f}) "
                                f"dist={info['base_dist']*100:.1f}cm，不能判空"
                            )
                        else:
                            depth_uncertain_seen = True
                            print(
                                f"  [下排库存复查] 看到下排几何候选但未通过正式筛选: "
                                f"pixel=({cx},{cy}) depth={depth:.3f} base=({bx:.3f},{by:.3f},{bz:.3f})，状态未知"
                            )
                except Exception as e:
                    print(f"  [下排库存复查] 候选分析异常: {e}")
                    depth_uncertain_seen = True

        except Exception as e:
            print(f"    [下排库存复查] 当前角度异常，继续下一个: {e}")

    if not saw_any_image:
        print("  [下排库存复查] 所有角度图像无效，状态未知")
        return "uncertain", None

    if done_blocked_seen:
        print("  [下排库存复查] 仍能看到已处理区域下排候选，不能确认下排清空")
        return "uncertain", None

    if depth_uncertain_seen or raw_lower_seen:
        # v53：如果只有被识别为artifact的深度失败框，不再阻塞进入上排。
        if (
            LOWER_INVENTORY_ARTIFACT_ALLOW_EMPTY_IF_ONLY_ARTIFACTS
            and artifact_only_seen
            and not depth_uncertain_seen
            and not raw_lower_seen
        ):
            print(
                f"  [下排库存复查] 仅剩 artifact 深度失败候选({artifact_blocked_count}个)，"
                "不再阻塞进入上排，确认下排为空"
            )
            return "empty", None

        print("  [下排库存复查] 看到疑似下排/深度不确定，不能进入上排或确认清空")
        return "uncertain", None

    if artifact_only_seen:
        print(
            f"  [下排库存复查] 多角度仅发现 artifact 候选({artifact_blocked_count}个)，确认下排为空"
        )
    else:
        print("  [下排库存复查] 多角度未发现任何下排迹象，确认下排为空")
    return "empty", None


def global_clear_confirm_scan(robot, camera, tf_obj, intr, round_idx):
    """
    v46：严格清空确认。
    done_targets 不能作为物理清空依据；只要 YOLO 仍看到疑似目标，就不累计 empty。
    返回:
      "empty"      可累计清空
      "not_empty"  找到可信目标
      "uncertain"  看到 done_visible / depth_uncertain / 低可信疑似，不能清空
    """
    print("  [严格清空确认] 全局复查开始")
    raw_det_count = 0
    done_visible = False
    depth_uncertain = False
    ghost_candidate_count = 0
    ghost_raw_count = 0

    # 先下排库存复查
    lower_status, lower_choice = lower_inventory_scan(robot, camera, tf_obj, intr, round_idx, reason="strict clear confirm")
    if lower_status == "found":
        _set_pending_target_from_choice("下排", lower_choice, source="strict_clear_lower")
        print("  [严格清空确认] 下排仍有可信目标，不能清空；已保存为pending目标")
        return "not_empty"
    if lower_status == "uncertain":
        print("  [严格清空确认] 下排状态未知，不能清空")
        return "uncertain"

    # 再直腰看上排
    ok = body_joint_move(
        robot,
        UPPER_PICK_BODY_POS,
        speed=BODY_SPEED_FAST_EMPTY,
        wait=WAIT_BODY_UPRIGHT,
        name="严格清空确认-直腰",
        retry=2,
    )
    if not ok:
        print("  [严格清空确认] 直腰失败，状态未知")
        return "uncertain"

    for i, pose in enumerate(SCAN_HEAD_POSES, 1):
        try:
            robot.move_head_joint(pose, HEAD_VEL)
            time.sleep(SCAN_WAIT)
            flush_camera_frames(camera, n=1, sleep_s=0.06)
            img = safe_get_latest_image(camera, COLOR_CAM, retries=5, sleep_s=0.12, name=f"clear_confirm_{i}")
            bgr = decode_color(img)
            if bgr is None:
                continue
            dets = detect_aluminum(bgr)
            raw_det_count += len(dets)
            if not dets:
                continue

            # 如果能选出可信上排，则 not_empty
            upper_choice = choose_best_upper_target(dets, camera, tf_obj, intr, round_idx)
            if upper_choice is not None:
                _set_pending_target_from_choice("上排", upper_choice, source=f"strict_clear_upper_angle_{i}")
                print("  [严格清空确认] 上排仍有可信目标，不能清空；已保存为pending目标")
                return "not_empty"

            # 若看到框但被done或深度挡掉，也不能当空
            for d in dets:
                try:
                    conf = float(d.get("conf", 0.0))
                    if conf < CONF_THRES:
                        continue
                    if EMPTY_MODE_ENABLE and _is_ghost_candidate(d):
                        ghost_candidate_count += 1
                        print(
                            f"  [EmptyMode v74] strict_clear ghost候选 source={d.get('source','')} "
                            f"conf={conf:.2f} pixel=({d.get('cx')},{d.get('cy')})，不阻塞清空确认"
                        )
                        trace_event("EMPTY", f"ghost_candidate ignored conf={conf:.2f}", level="WARN", source=d.get("source", ""), conf=conf)
                        continue
                    depth = get_valid_depth_for_det(d, camera, row_hint="upper")
                    if depth is None:
                        if _record_artifact_depth_fail(d, context="strict_clear_upper_depth"):
                            continue
                        depth_uncertain = True
                        continue
                    bp = compute_base_pos(int(d["cx"]), int(d["cy"]), depth, tf_obj, intr)
                    if bp is None:
                        if _record_artifact_depth_fail(d, context="strict_clear_upper_tf"):
                            continue
                        depth_uncertain = True
                        continue
                    info = _target_done_match_info(d, bp, round_idx)
                    if info is not None:
                        done_visible = True
                        print(
                            f"  [严格清空确认] 仍可见已处理区域候选 pixel=({d['cx']},{d['cy']})，不能直接判空"
                        )
                    else:
                        depth_uncertain = True
                        print(
                            f"  [严格清空确认] 仍可见低可信/几何不确定候选 pixel=({d['cx']},{d['cy']})，不能判空"
                        )
                except Exception:
                    depth_uncertain = True
        except Exception as e:
            print(f"  [严格清空确认] 角度{i}异常: {e}")
            depth_uncertain = True

    if raw_det_count <= CLEAR_RAW_DET_MAX_FOR_EMPTY and not depth_uncertain and not done_visible:
        print("  [严格清空确认] 全局无原始检测框/仅少量幽灵候选，允许累计清空")
        return "empty"

    if EMPTY_MODE_ENABLE and ghost_candidate_count > 0 and raw_det_count <= int(EMPTY_MODE_MAX_RAW_DET_FOR_EMPTY) and not done_visible:
        print(
            f"  [EmptyMode v74] 仅少量幽灵候选 raw={raw_det_count} ghost={ghost_candidate_count}，"
            "不再无限复查，允许累计空料"
        )
        run._empty_ghost_rounds = int(getattr(run, "_empty_ghost_rounds", 0)) + 1
        return "empty"

    if done_visible and CLEAR_DONE_VISIBLE_BLOCKS_EMPTY:
        print("  [严格清空确认] 仍有 done_visible，不能确认物理清空")
        return "uncertain"

    if depth_uncertain and CLEAR_DEPTH_UNCERTAIN_BLOCKS_EMPTY:
        print("  [严格清空确认] 仍有 depth_uncertain，不能确认物理清空")
        return "uncertain"

    print("  [严格清空确认] 未发现可信目标但仍有原始候选，状态未知")
    return "uncertain"


def confirm_lower_empty_before_upper_only(robot, camera, tf_obj, intr, round_idx):
    """
    v32：进入/维持上排清理模式前，弯腰确认下排是否为空。
    返回:

                try:
                    if GHOST_GUARD_EXTENDED_ENABLE and _is_main_ghost_target(d, depth, bp, row_name="下排"):
                        _handle_main_ghost_target(d, depth, bp, row_name="下排", context="lower_confirm")
                        continue
                except Exception:
                    pass
      ("found", lower_choice)  : 发现可信下排，主流程必须直接接管并抓下排
      ("empty", None)          : 多角度确认没有可信下排，可以进入/保持上排清理
      ("unknown", None)        : 确认动作或相机异常，不能贸然进入上排清理
    关键：确认阶段 ignore_blocked=True，v63 同时忽略 done_targets 冷却，避免最后一根下排被软成功冷却误挡。
    """
    if not ENABLE_LOWER_CONFIRM_BEFORE_UPPER_ONLY:
        return "empty", None

    print("  [下排确认] 弯腰多角度确认下排是否已清空")
    ok = body_joint_move(
        robot,
        PICK_STANDBY_BODY_POS,
        speed=BODY_SPEED_FAST_EMPTY,
        wait=WAIT_BODY_STANDBY,
        name="下排确认-弯腰",
        retry=2,
    )
    if not ok:
        print("  [下排确认] 弯腰确认失败，结果未知；保守退出上排清理")
        return "unknown", None

    saw_any_image = False
    saw_lower_candidate_without_depth = False

    for i, pose in enumerate(LOWER_CONFIRM_SCAN_POSES, 1):
        try:
            print(f"    [下排确认] 头部角度 {i}/{len(LOWER_CONFIRM_SCAN_POSES)}: {pose}")
            robot.move_head_joint(pose, HEAD_VEL)
            time.sleep(LOWER_CONFIRM_WAIT)
            flush_camera_frames(camera, n=1, sleep_s=0.08)

            img = safe_get_latest_image(camera, COLOR_CAM, retries=6, sleep_s=0.18, name=f"lower_confirm_{i}")
            bgr = decode_color(img)
            if bgr is None:
                print("    [下排确认] 当前角度图像无效")
                continue
            saw_any_image = True

            dets = detect_aluminum(bgr)
            if not dets:
                print("    [下排确认] 当前角度未检测到候选")
                continue

            lower_choice = choose_best_lower_target(
                dets, camera, tf_obj, intr, round_idx, ignore_blocked=True
            )
            if lower_choice is not None:
                det, depth, bp, arm, mode = lower_choice
                print(
                    f"  [下排确认] 发现可信下排，直接接管当前目标: "
                    f"conf={det['conf']:.2f} 像素({det['cx']},{det['cy']}) "
                    f"depth={depth:.3f} base=({bp[0]:.3f},{bp[1]:.3f},{bp[2]:.3f}) arm={arm}"
                )
                return "found", lower_choice

            # v36：YOLO看到下排候选但深度/TF没有通过，不能当作“下排已空”。
            for d in dets:
                try:
                    if int(d.get("cy", 0)) >= 150 and float(d.get("conf", 0.0)) >= DEPTH_FAIL_SEEN_CONF_THRES:
                        saw_lower_candidate_without_depth = True
                        print(
                            f"  [下排确认] 看到疑似下排但深度/坐标不可信: "
                            f"conf={d.get('conf', 0):.2f} 像素({d.get('cx')},{d.get('cy')})，不判空"
                        )
                except Exception:
                    pass

        except Exception as e:
            print(f"    [下排确认] 当前角度异常，继续下一个: {e}")

    if not saw_any_image:
        print("  [下排确认] 所有角度都没有有效图像，结果未知；保守退出上排清理")
        return "unknown", None

    if saw_lower_candidate_without_depth:
        print("  [下排确认] 多角度看到疑似下排但深度失败，结果未知；不能判定下排清空")
        return "unknown", None

    print("  [下排确认] 多角度未发现可信下排，允许进入/保持上排清理模式")
    return "empty", None




def _startup_dashboard_state(step, message, level="INFO", **extra):
    """v80：启动状态写入Dashboard，电视端能看到等待GDK/MotionControl的过程。"""
    try:
        trace_event("STARTUP", message, level=level, step=step)
    except Exception:
        pass
    try:
        dashboard_update(
            state="starting" if level != "FAULT" else "fault",
            step=step,
            flow_step="ready",
            message=message,
            final_state="GDK_STARTING" if level != "FAULT" else "GDK_NOT_READY",
            safety_mode=step,
            force=True,
            **extra,
        )
    except Exception:
        pass


def wait_motion_control_ready(robot):
    """
    v80：等待 MotionControlStatus DDS 就绪。
    解决启动刚完成时 get_motion_control_status().mode 偶发 nullptr / failed 导致脚本直接退出的问题。
    """
    if not STARTUP_READY_STATE_MACHINE_ENABLE:
        status = robot.get_motion_control_status()
        return int(status.mode)

    deadline = time.time() + float(MOTION_READY_TIMEOUT_SEC)
    last_err = None
    attempt = 0
    _startup_dashboard_state(
        "wait_motion_control",
        f"等待运动控制状态就绪，timeout={MOTION_READY_TIMEOUT_SEC:.1f}s",
        level="INFO",
    )

    while time.time() < deadline:
        attempt += 1
        try:
            status = robot.get_motion_control_status()
            mode = int(status.mode)
            print(f"  [启动就绪v80] MotionControlStatus ready: mode={mode} attempt={attempt}")
            _startup_dashboard_state(
                "motion_control_ready",
                f"MotionControlStatus ready: mode={mode}",
                level="INFO",
                motion_mode=mode,
            )
            return mode
        except Exception as e:
            last_err = e
            remain = max(0.0, deadline - time.time())
            print(
                f"  [启动就绪v80] 等待MotionControlStatus 第{attempt}次失败: {e} "
                f"剩余{remain:.1f}s"
            )
            _startup_dashboard_state(
                "wait_motion_control",
                f"等待运动控制状态中... 第{attempt}次失败，剩余{remain:.1f}s",
                level="WARN",
                last_error=str(e),
            )
            time.sleep(float(MOTION_READY_RETRY_INTERVAL_SEC))

    msg = f"MotionControlStatus未就绪，已等待{MOTION_READY_TIMEOUT_SEC:.1f}s，最后错误: {last_err}"
    print(f"  [启动就绪v80] GDK_NOT_READY: {msg}")
    try:
        alarm_event(msg, level="FAULT", module="STARTUP")
    except Exception:
        pass
    _startup_dashboard_state(
        "gdk_not_ready",
        "GDK_NOT_READY：运动控制状态未就绪，未进入抓取流程",
        level="FAULT",
        last_error=str(last_err),
    )
    raise RuntimeError(msg)


def _startup_graceful_stop_workers():
    """v80：启动失败时优雅停止Dashboard后台线程，避免退出时继续刷GDK请求。"""
    try:
        run._dashboard_camera_worker_running = False
        run._dashboard_heartbeat_running = False
    except Exception:
        pass



def _is_refill_requested():
    """v84：补料请求硬锁存判断；已消费事务的残留PAUSE不再触发。"""
    try:
        if REFILL_STALE_PAUSE_IGNORE_IF_CONSUMED and os.path.exists(REFILL_PAUSE_FILE) and _is_refill_request_consumed(_current_refill_request_id()):
            print("  [补料事务v84] _is_refill_requested发现已消费残留PAUSE，清理后忽略")
            _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=False)
            return False
        return bool(os.path.exists(REFILL_PAUSE_FILE)) or bool(getattr(run, "_refill_request_latched", False))
    except Exception:
        return False


def _latch_refill_request(reason=""):
    """v82：UI补料申请锁存，不允许被EmptyMode/最终清空抢先结束。"""
    if not REFILL_REQUEST_LATCH_ENABLE:
        return
    try:
        run._refill_request_latched = True
        run._refill_state = REFILL_REQUEST_LATCH_STATE
        run._refill_latch_reason = str(reason or "ui_request")
        trace_event("SAFETY", f"补料请求已锁存：{run._refill_latch_reason}", level="WARN")
        dashboard_update(
            state="running",
            step="refill_request_latched",
            flow_step="return",
            message="REFILL_REQUEST_LATCHED：补料请求已锁存，当前动作/扫描安全结束后将回安全补料位",
            refill_state=run._refill_state,
            refill_can_done=False,
            final_state=getattr(run, "_task_final_state", "RUNNING"),
            safety_mode=REFILL_REQUEST_LATCH_STATE,
            force=True,
        )
    except Exception as e:
        print(f"  [补料优先v82] 锁存补料请求失败: {e}")


def _defer_finish_due_to_refill(context=""):
    """
    v82：如果人工已经申请补料，禁止 EmptyMode / FinalClear 直接结束程序。
    返回 True 表示上层应该转入补料安全流程，不要继续判空/结束。
    """
    if not REFILL_REQUEST_PRIORITY_ENABLE:
        return False
    if not _is_refill_requested():
        return False
    _latch_refill_request(context)
    print(f"  [补料优先v82] 检测到补料请求，暂停 {context} 的结束判定，优先进入补料安全流程")
    try:
        dashboard_update(
            state="paused",
            step="refill_priority_preempt",
            flow_step="return",
            message=f"REFILL_PRIORITY：已申请补料，暂停 {context}，优先回安全补料位",
            refill_state=REFILL_REQUEST_PENDING_STATE,
            refill_can_done=False,
            safety_mode=REFILL_REQUEST_PENDING_STATE,
            force=True,
        )
    except Exception:
        pass
    return True


def _clear_refill_latch_after_resume():
    try:
        run._refill_request_latched = False
        run._refill_latch_reason = ""
    except Exception:
        pass



def _read_json_file_safe(path, default=None):
    try:
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {} if default is None else default


def _write_json_file_safe(path, data):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f"  [补料事务v84] 写JSON失败 {path}: {e}")
        return False


def _new_refill_request_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _get_refill_request_meta():
    return _read_json_file_safe(REFILL_REQUEST_META_FILE, default={})


def _get_refill_consumed_meta():
    return _read_json_file_safe(REFILL_CONSUMED_META_FILE, default={})


def _create_refill_transaction(source="ui"):
    """v83W：创建补料事务。每次申请补料生成唯一 request_id。"""
    rid = _new_refill_request_id()
    meta = {
        "request_id": rid,
        "source": str(source),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "batch_id": int(getattr(run, "_batch_id", 1)),
        "state": "REQUESTED",
        "consumed": False,
    }
    run._refill_request_id = rid
    run._refill_consumed_request_id = ""
    _write_json_file_safe(REFILL_REQUEST_META_FILE, meta)
    _write_flag_file(REFILL_PAUSE_FILE, f"request_id={rid}\nrequested_at={meta['created_at']}\nsource={source}\n")
    if REFILL_DEBUG_TRANSACTION_LOG:
        print(f"  [补料事务v84] 创建 request_id={rid} batch={meta['batch_id']} source={source}")
    try:
        trace_event("SAFETY", f"REFILL_TX_CREATED request_id={rid}", level="WARN", request_id=rid)
    except Exception:
        pass
    return rid


def _current_refill_request_id():
    try:
        rid = str(getattr(run, "_refill_request_id", "") or "")
        if rid:
            return rid
        meta = _get_refill_request_meta()
        rid = str(meta.get("request_id", "") or "")
        if rid:
            run._refill_request_id = rid
            return rid
    except Exception:
        pass
    return ""


def _is_refill_request_consumed(rid=None):
    rid = str(rid or _current_refill_request_id() or "")
    if not rid:
        return False
    try:
        if str(getattr(run, "_refill_consumed_request_id", "")) == rid:
            return True
        consumed = _get_refill_consumed_meta()
        return bool(consumed.get("consumed")) and str(consumed.get("request_id")) == rid
    except Exception:
        return False


def _mark_refill_request_consumed(rid=None):
    rid = str(rid or _current_refill_request_id() or "")
    meta = {
        "request_id": rid,
        "consumed": True,
        "consumed_at": datetime.now().isoformat(timespec="seconds"),
        "batch_id_before": int(getattr(run, "_batch_id", 1)),
    }
    run._refill_consumed_request_id = rid
    run._last_refill_batch_change_ts = time.time()
    _write_json_file_safe(REFILL_CONSUMED_META_FILE, meta)
    if REFILL_DEBUG_TRANSACTION_LOG:
        print(f"  [补料事务v84] 已消费 request_id={rid}")


def _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=False):
    """v83W：原子清理补料信号文件，避免旧信号重复消费。"""
    try:
        if clear_pause:
            _remove_flag_file(REFILL_PAUSE_FILE)
        if clear_done:
            _remove_flag_file(REFILL_DONE_FILE)
        if clear_cancel:
            _remove_flag_file(REFILL_CANCEL_FILE)
        if clear_retry:
            _remove_flag_file(REFILL_RETRY_SAFE_FILE)
        if clear_meta:
            _remove_flag_file(REFILL_REQUEST_META_FILE)
            _remove_flag_file(REFILL_CONSUMED_META_FILE)
    except Exception as e:
        print(f"  [补料事务v84] 清理事务文件异常: {e}")


def cleanup_stale_refill_flags_on_startup():
    """
    v83W：启动时清理残留补料文件。
    旧 PAUSE_REFILL / REFILL_DONE 不应自动触发新一轮补料事务。
    """
    if not REFILL_TRANSACTION_ENABLE:
        return
    stale = []
    for fp in [REFILL_PAUSE_FILE, REFILL_DONE_FILE, REFILL_CANCEL_FILE, REFILL_RETRY_SAFE_FILE, REFILL_REQUEST_META_FILE, REFILL_CONSUMED_META_FILE]:
        try:
            if os.path.exists(fp):
                stale.append(fp)
        except Exception:
            pass
    if not stale:
        return
    print("  [补料事务v84] 启动发现补料残留文件，自动清理，避免开机自动重复补料:")
    for fp in stale:
        print(f"    - {fp}")
    _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=True)
    try:
        dashboard_update(
            state="starting",
            step="refill_stale_flags_cleaned",
            flow_step="ready",
            message="启动时发现上次补料信号残留，已清理；如需补料请重新点击申请补料。",
            safety_mode="REFILL_STALE_CLEANED",
            force=True,
        )
        trace_event("SAFETY", "启动清理补料残留文件", level="WARN", stale=",".join(stale))
    except Exception:
        pass


def _accept_refill_done_signal():
    """
    v83W：判断补料完成信号是否允许消费。
    同一个 request_id 只能消费一次；非法/残留 done 会被清掉。
    """
    rid = _current_refill_request_id()
    if not rid:
        if os.path.exists(REFILL_DONE_FILE):
            print("  [补料事务v84] 发现 REFILL_DONE 但没有有效 request_id，按残留信号清理")
            _remove_flag_file(REFILL_DONE_FILE)
        return False
    if _is_refill_request_consumed(rid):
        print(f"  [补料事务v84] request_id={rid} 已消费过，忽略重复 REFILL_DONE")
        _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=False, clear_retry=True, clear_meta=False)
        return False
    return os.path.exists(REFILL_DONE_FILE)


def _batch_debounce_allows_refill():
    try:
        last_ts = float(getattr(run, "_last_refill_batch_change_ts", 0.0))
        if last_ts > 0 and (time.time() - last_ts) < float(REFILL_BATCH_DEBOUNCE_SEC):
            print(f"  [补料事务v84] batch防抖：距离上次batch切换 {time.time()-last_ts:.1f}s，拒绝重复归档")
            return False
    except Exception:
        pass
    return True



def _run_marker(name, **extra):
    """v86：工业日志完整性标记。"""
    if not RUN_COMPLETION_MARKERS_ENABLE:
        return
    try:
        payload = " ".join([f"{k}={v}" for k, v in extra.items()])
        print(f"[RUN_MARKER] {name} {payload}".rstrip())
        if str(name) == "RUN_END":
            run._run_end_marker = True
        if str(name) == "GDK_RELEASED":
            run._gdk_released_marker = True
        trace_event("RUN", f"{name} {payload}".strip(), level="INFO", marker=name)
    except Exception:
        pass


def _precheck_stale_refill_before_safe_move():
    """
    v86：补料安全流程前置清理。
    如果 PAUSE_REFILL 对应 request_id 已经消费过，不允许先回安全位再判断。
    """
    if not REFILL_STALE_PRECHECK_BEFORE_SAFE_MOVE:
        return False
    try:
        if os.path.exists(REFILL_PAUSE_FILE):
            rid = _current_refill_request_id() if "_current_refill_request_id" in globals() else ""
            if rid and _is_refill_request_consumed(rid):
                print(f"  [补料事务v86] 前置检查发现已消费 request_id={rid} 的残留 PAUSE_REFILL，直接清理，不进入安全位")
                _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=False)
                _clear_refill_latch_after_resume()
                dashboard_update(
                    state="running",
                    step="refill_stale_preclean",
                    flow_step="scan",
                    message=f"已清理已消费补料请求残留 request_id={rid}",
                    refill_state="AUTO",
                    safety_mode="REFILL_STALE_PRECLEAN",
                    force=True,
                )
                return True
    except Exception as e:
        print(f"  [补料事务v86] 前置清理异常: {e}")
    return False


def _note_inventory_locked_candidate(context=""):
    """v86：记录库存锁定导致无法继续抓取的次数。"""
    try:
        run._inventory_locked_review_streak = int(getattr(run, "_inventory_locked_review_streak", 0)) + 1
        print(
            f"  [库存锁定复核v86] {context} locked_streak="
            f"{run._inventory_locked_review_streak}/{INVENTORY_LOCKED_REVIEW_THRESHOLD}"
        )
        trace_event("QUALITY", f"Inventory locked review streak {run._inventory_locked_review_streak}", level="WARN", context=context)
    except Exception:
        pass


def _clear_inventory_locked_streak(reason=""):
    try:
        if int(getattr(run, "_inventory_locked_review_streak", 0)) > 0:
            print(f"  [库存锁定复核v86] 复核计数清零: {reason}")
        run._inventory_locked_review_streak = 0
    except Exception:
        pass


def _maybe_inventory_locked_review_stop(context=""):
    """v86：候选反复被库存锁定、无法继续抓也无法确认清空时，给出明确人工复核出口。"""
    if not INVENTORY_LOCKED_REVIEW_ENABLE:
        return False
    try:
        streak = int(getattr(run, "_inventory_locked_review_streak", 0))
        if streak >= int(INVENTORY_LOCKED_REVIEW_THRESHOLD):
            run._task_final_state = INVENTORY_LOCKED_REVIEW_STATE
            run._clear_decision_reason = f"连续 {streak} 次候选被库存锁定/重复区域过滤，无法安全自动续抓，需人工复核: {context}"
            alarm_event(run._clear_decision_reason, level="WARN", module="QUALITY")
            dashboard_update(
                state="paused",
                step="inventory_locked_review_required",
                flow_step="scan",
                message=run._clear_decision_reason,
                final_state=INVENTORY_LOCKED_REVIEW_STATE,
                clear_reason=run._clear_decision_reason,
                slot_filter_count=int(getattr(run, "_inventory_slot_filter_count", 0)),
                slot_hard_block_count=int(getattr(run, "_inventory_slot_hard_block_count", 0)),
                safety_mode=INVENTORY_LOCKED_REVIEW_STATE,
                force=True,
            )
            return True
    except Exception as e:
        print(f"  [库存锁定复核v86] 判断异常: {e}")
    return False


def _maybe_upgrade_review_with_gripper(status, gripper_effort=None, context=""):
    """
    v86：复合验证雏形。
    先不大改判定，只在 probable_success 且夹爪力矩可信时给质量标签升级。
    """
    try:
        if not REVIEW_COMPOSITE_UPGRADE_ENABLE:
            return status
        if str(status) != "probable_success":
            return status
        effort = float(gripper_effort if gripper_effort is not None else getattr(run, "_last_gripper_effort", 0.0))
        if effort >= float(REVIEW_GRIPPER_EFFORT_MIN):
            run._review_gripper_upgrade_count = int(getattr(run, "_review_gripper_upgrade_count", 0)) + 1
            print(f"  [质量门禁v86] probable_success + gripper_effort={effort:.1f}，标记为 REVIEW_WITH_GRIPPER_EVIDENCE")
            trace_event("QUALITY", f"REVIEW_WITH_GRIPPER_EVIDENCE effort={effort:.1f}", level="INFO", context=context)
            return "review_with_gripper_evidence"
    except Exception:
        pass
    return status


def alarm_code_event(code, message, level="WARN", module="SYSTEM", suggested_action="", **extra):
    """v87：报警代码化，便于HMI/报告展示。"""
    try:
        alarm = {
            "code": str(code),
            "level": str(level),
            "module": str(module),
            "message": str(message),
            "suggested_action": str(suggested_action),
            "time": datetime.now().isoformat(timespec="seconds"),
        }
        alarm.update(extra)
        run._last_alarm_code = alarm
        codes = getattr(run, "_alarm_code_history", [])
        codes.append(alarm)
        run._alarm_code_history = codes[-80:]
    except Exception:
        pass
    try:
        alarm_event(f"{code} {message}", level=level, module=module)
    except Exception:
        pass


def _classify_clear_uncertain_state(context=""):
    """
    v87：把最终清空不确定拆细。
    低可信ROI/深度不确定/幽灵候选更像视觉伪影复核，而不是直接说料架不确定。
    """
    try:
        ghost = int(getattr(run, "_main_ghost_blocked_count", 0))
        uncertain = int(getattr(run, "_uncertain_clear_rounds", 0))
        empty_ghost = int(getattr(run, "_empty_ghost_rounds", 0))
        if VISION_ARTIFACT_REVIEW_ENABLE and (ghost >= int(VISION_ARTIFACT_GHOST_THRESHOLD) or uncertain >= int(VISION_ARTIFACT_UNCERTAIN_THRESHOLD) or empty_ghost > 0):
            return VISION_ARTIFACT_REVIEW_STATE
    except Exception:
        pass
    return "EMPTY_RACK_UNCERTAIN"


def _set_clear_artifact_or_uncertain(context=""):
    state = _classify_clear_uncertain_state(context)
    run._task_final_state = state
    if state == VISION_ARTIFACT_REVIEW_STATE:
        run._clear_decision_reason = "全局复查未发现稳定可信可抓目标，但存在低可信ROI/深度不确定/幽灵候选，需人工确认"
        alarm_code_event(
            "A004",
            "视觉伪影/低可信候选需要人工复核",
            level="WARN",
            module="CLEAR",
            suggested_action="检查料架是否已清空；若确认清空，请在HMI点击人工确认已清空。",
            context=context,
        )
    else:
        run._clear_decision_reason = "连续空料复查仍有不确定候选，停止无料循环，等待人工复核"
        alarm_code_event(
            "A006",
            "料架清空状态不确定",
            level="WARN",
            module="CLEAR",
            suggested_action="请人工检查料架；如仍有料，可继续清空或重新运行。",
            context=context,
        )
    return state


def _clear_hmi_signal_files():
    for fp in [CLEAR_OPERATOR_CONFIRM_FILE, CLEAR_RESCAN_FILE, CLEAR_CONTINUE_FILE]:
        try:
            _remove_flag_file(fp)
        except Exception:
            pass


def _operator_confirm_clear(reason="hmi"):
    """v87：操作员人工确认料架已清空。"""
    try:
        run._task_final_state = CLEAR_OPERATOR_CONFIRMED_STATE
        run._clear_decision_reason = f"操作员人工确认清空: {reason}"
        _write_flag_file(CLEAR_OPERATOR_CONFIRM_FILE, f"confirmed_at={datetime.now().isoformat(timespec='seconds')}\nreason={reason}\n")
        alarm_code_event(
            "I001",
            "操作员人工确认料架已清空",
            level="INFO",
            module="CLEAR",
            suggested_action="任务可结束或进入下一批次。",
            reason=reason,
        )
        dashboard_update(
            state="finished",
            step="operator_confirmed_clear",
            flow_step="return",
            message="OPERATOR_CONFIRMED_CLEAR：操作员已确认料架清空",
            final_state=CLEAR_OPERATOR_CONFIRMED_STATE,
            clear_reason=run._clear_decision_reason,
            safety_mode=CLEAR_OPERATOR_CONFIRMED_STATE,
            force=True,
        )
        return True
    except Exception as e:
        print(f"  [清空HMIv87] 人工确认清空失败: {e}")
        return False


def _handle_clear_hmi_action(action):
    """v87：Dashboard清空确认API。"""
    action = str(action or "").lower()
    if action in ("confirm", "operator_confirm", "clear_confirm"):
        ok = _operator_confirm_clear("dashboard_api")
        return {"ok": bool(ok), "action": action, "final_state": getattr(run, "_task_final_state", "")}
    if action in ("rescan", "retry_scan"):
        _write_flag_file(CLEAR_RESCAN_FILE, f"requested_at={datetime.now().isoformat(timespec='seconds')}\n")
        dashboard_update(
            state="running",
            step="operator_requested_rescan",
            flow_step="scan",
            message="操作员请求重新清空复查；请重新运行或等待下一轮复查流程。",
            safety_mode="CLEAR_RESCAN_REQUESTED",
            force=True,
        )
        return {"ok": True, "action": action, "message": "CLEAR_RESCAN_REQUESTED"}
    if action in ("continue", "continue_clear"):
        _write_flag_file(CLEAR_CONTINUE_FILE, f"requested_at={datetime.now().isoformat(timespec='seconds')}\n")
        dashboard_update(
            state="running",
            step="operator_requested_continue_clear",
            flow_step="scan",
            message="操作员请求继续清空剩余目标；建议使用 --auto-extend-clear N 运行。",
            safety_mode="CLEAR_CONTINUE_REQUESTED",
            force=True,
        )
        return {"ok": True, "action": action, "message": "CLEAR_CONTINUE_REQUESTED"}
    return {"ok": False, "error": f"unknown clear action: {action}"}


def _run_integrity_state():
    """v87：报告中的运行完整性状态。"""
    try:
        if str(getattr(run, "_task_final_state", "")) == USER_INTERRUPTED_STATE:
            return "USER_INTERRUPTED"
        if bool(getattr(run, "_run_end_marker", False)) and bool(getattr(run, "_gdk_released_marker", False)):
            return "COMPLETE_GDK_RELEASED"
        if bool(getattr(run, "_run_end_marker", False)):
            return "COMPLETE_RELEASE_UNKNOWN"
        return "INCOMPLETE_OR_INTERRUPTED"
    except Exception:
        return "UNKNOWN"


def _force_clean_consumed_refill_signal(context=""):
    """v87：每轮/每次补料处理前，强制清理已消费补料残留。"""
    try:
        if os.path.exists(REFILL_PAUSE_FILE):
            rid = _current_refill_request_id() if "_current_refill_request_id" in globals() else ""
            if rid and _is_refill_request_consumed(rid):
                print(f"  [补料事务v87] {context} 发现已消费 request_id={rid} 残留，前置清理，不进入安全位")
                _clear_refill_transaction_files(clear_pause=True, clear_done=True, clear_cancel=True, clear_retry=True, clear_meta=False)
                _clear_refill_latch_after_resume()
                return True
    except Exception as e:
        print(f"  [补料事务v87] 前置强清理异常: {e}")
    return False


def _dist3_cm(a, b):
    try:
        return (
            ((float(a[0]) - float(b[0])) ** 2 +
             (float(a[1]) - float(b[1])) ** 2 +
             (float(a[2]) - float(b[2])) ** 2) ** 0.5
        ) * 100.0
    except Exception:
        return 999.0


def _inventory_same_slot_should_block_v88(slot, last_status, bp, context=""):
    """
    v88：库存锁定防误挡。
    同一个粗slot内，如果当前候选base和上次处理base距离较远，允许继续抓，
    避免把相邻真实料误判为重复区域。
    """
    try:
        if not INVENTORY_SLOT_BASE_DISTANCE_GATE_ENABLE:
            return True
        last_base = slot.get("last_base") if isinstance(slot, dict) else None
        if bp is not None and last_base is not None:
            dcm = _dist3_cm(bp, last_base)
            if dcm >= float(INVENTORY_SLOT_BASE_DISTANCE_ALLOW_CM) and INVENTORY_ALLOW_SAME_SLOT_FAR_TARGET:
                print(
                    f"  [库存防误挡v88] 同slot但base距离 {dcm:.1f}cm >= "
                    f"{INVENTORY_SLOT_BASE_DISTANCE_ALLOW_CM:.1f}cm，允许作为相邻真实料继续抓 context={context}"
                )
                run._inventory_same_slot_far_allow_count = int(getattr(run, "_inventory_same_slot_far_allow_count", 0)) + 1
                return False
            if dcm > float(INVENTORY_SLOT_BASE_DISTANCE_HARD_BLOCK_CM):
                if str(last_status) in ("probable_success", "verified_success_with_neighbors") and INVENTORY_NEIGHBOR_SUCCESS_SOFT_LOCK:
                    print(
                        f"  [库存防误挡v88] 同slot距离 {dcm:.1f}cm 且上次={last_status}，"
                        "按软锁处理，不硬挡死"
                    )
                    run._inventory_soft_lock_bypass_count = int(getattr(run, "_inventory_soft_lock_bypass_count", 0)) + 1
                    return False
        if str(last_status) == "probable_success" and INVENTORY_PROBABLE_SOFT_LOCK_ONLY:
            print("  [库存防误挡v88] 上次为probable_success，仅软锁，不阻止自动抓取")
            run._inventory_soft_lock_bypass_count = int(getattr(run, "_inventory_soft_lock_bypass_count", 0)) + 1
            return False
    except Exception as e:
        print(f"  [库存防误挡v88] 判断异常，回退硬锁: {e}")
    return True


def _force_inventory_review_exit_v88(context=""):
    """v88：库存锁定累计超过阈值后，真正进入人工复核出口，避免无限扫描。"""
    if not INVENTORY_LOCK_EXIT_HARD_ENABLE:
        return False
    try:
        streak = int(getattr(run, "_inventory_locked_review_streak", 0))
        if streak >= int(INVENTORY_LOCKED_REVIEW_THRESHOLD):
            run._task_final_state = INVENTORY_LOCKED_REVIEW_STATE
            run._clear_decision_reason = (
                f"连续 {streak} 次候选被库存锁定/重复区域过滤；"
                "疑似有料但被保护逻辑拦截，已停止自动循环，等待人工复核"
            )
            try:
                alarm_code_event(
                    "A005",
                    "库存锁定导致无法继续自动抓取",
                    level="WARN",
                    module="QUALITY",
                    suggested_action="请人工确认该区域是否仍有料；如有料，可清空库存映射或调整slot/base距离阈值后重跑。",
                    context=context,
                    locked_streak=streak,
                )
            except Exception:
                alarm_event(run._clear_decision_reason, level="WARN", module="QUALITY")
            dashboard_update(
                state="paused",
                step="inventory_locked_review_required",
                flow_step="scan",
                message=run._clear_decision_reason,
                final_state=INVENTORY_LOCKED_REVIEW_STATE,
                clear_reason=run._clear_decision_reason,
                inventory_locked_review_streak=streak,
                slot_filter_count=int(getattr(run, "_inventory_slot_filter_count", 0)),
                slot_hard_block_count=int(getattr(run, "_inventory_slot_hard_block_count", 0)),
                safety_mode=INVENTORY_LOCKED_REVIEW_STATE,
                force=True,
            )
            print(f"  [库存锁定复核v88] 触发硬出口：{run._clear_decision_reason}")
            return True
    except Exception as e:
        print(f"  [库存锁定复核v88] 硬出口异常: {e}")
    return False


def _note_lower_unknown_v88(context=""):
    try:
        run._lower_unknown_review_streak = int(getattr(run, "_lower_unknown_review_streak", 0)) + 1
        print(
            f"  [下排复核v88] lower_unknown_streak="
            f"{run._lower_unknown_review_streak}/{LOWER_UNKNOWN_REVIEW_THRESHOLD} context={context}"
        )
    except Exception:
        pass


def _maybe_lower_review_required_v88(context=""):
    if not LOWER_UNKNOWN_REVIEW_ENABLE:
        return False
    try:
        streak = int(getattr(run, "_lower_unknown_review_streak", 0))
        if streak >= int(LOWER_UNKNOWN_REVIEW_THRESHOLD):
            run._task_final_state = LOWER_REVIEW_REQUIRED_STATE
            run._clear_decision_reason = (
                f"下排连续 {streak} 次状态未知，且无法形成可信抓取目标；"
                "为避免无限复查，暂停并等待人工复核"
            )
            try:
                alarm_code_event(
                    "A007",
                    "下排状态持续未知",
                    level="WARN",
                    module="CLEAR",
                    suggested_action="请人工检查下排是否仍有料；如确认下排已空，可人工确认清空或重新运行。",
                    context=context,
                    lower_unknown_streak=streak,
                )
            except Exception:
                alarm_event(run._clear_decision_reason, level="WARN", module="CLEAR")
            dashboard_update(
                state="paused",
                step="lower_review_required",
                flow_step="scan",
                message=run._clear_decision_reason,
                final_state=LOWER_REVIEW_REQUIRED_STATE,
                clear_reason=run._clear_decision_reason,
                lower_unknown_review_streak=streak,
                safety_mode=LOWER_REVIEW_REQUIRED_STATE,
                force=True,
            )
            print(f"  [下排复核v88] 触发人工复核出口：{run._clear_decision_reason}")
            return True
    except Exception as e:
        print(f"  [下排复核v88] 判断异常: {e}")
    return False


def _clear_lower_unknown_v88(reason=""):
    try:
        if int(getattr(run, "_lower_unknown_review_streak", 0)) > 0:
            print(f"  [下排复核v88] unknown计数清零: {reason}")
        run._lower_unknown_review_streak = 0
    except Exception:
        pass


def _quality_grade_final(status, gripper_effort=None):
    """v89：最终工业质量分层。"""
    s = str(status or "")
    try:
        effort = float(gripper_effort if gripper_effort is not None else getattr(run, "_last_gripper_effort", 0.0))
    except Exception:
        effort = 0.0
    if s == "review_with_gripper_evidence":
        return QUALITY_REVIEW_WITH_GRIPPER_GRADE
    if s == "probable_success" and effort >= float(REVIEW_GRIPPER_EFFORT_MIN):
        return QUALITY_REVIEW_WITH_GRIPPER_GRADE
    return _quality_grade_from_status(s)


def _industrial_cycle_metrics():
    """v89：工业节拍拆分，避免最终清空/补料等待污染单件抓取节拍。"""
    try:
        cycles = [float(x) for x in (getattr(run, "_cycle_times", []) or []) if float(x) >= 0.0]
    except Exception:
        cycles = []
    try:
        final_clear_s = float(getattr(run, "_final_clear_scan_total_s", 0.0))
    except Exception:
        final_clear_s = 0.0
    try:
        refill_s = float(getattr(run, "_refill_pause_total_s", 0.0))
    except Exception:
        refill_s = 0.0

    avg_all = round(sum(cycles) / len(cycles), 3) if cycles else 0.0
    pick_cycles = list(cycles)
    if pick_cycles:
        sorted_cycles = sorted(pick_cycles)
        median = sorted_cycles[len(sorted_cycles) // 2]
        if median > 0:
            pick_cycles_trimmed = [c for c in pick_cycles if c <= median * float(PICK_CYCLE_TRIM_LONG_TAIL_FACTOR)]
        else:
            pick_cycles_trimmed = pick_cycles
    else:
        pick_cycles_trimmed = []

    avg_pick = round(sum(pick_cycles_trimmed) / len(pick_cycles_trimmed), 3) if pick_cycles_trimmed else avg_all
    last_pick = round(cycles[-1], 3) if cycles else 0.0
    return {
        "avg_cycle_s_all": avg_all,
        "avg_pick_cycle_s": avg_pick,
        "last_pick_cycle_s": last_pick,
        "pick_cycle_count": len(pick_cycles_trimmed),
        "cycle_long_tail_excluded": max(0, len(pick_cycles) - len(pick_cycles_trimmed)),
        "final_clear_scan_s": round(final_clear_s, 3),
        "refill_pause_s": round(refill_s, 3),
        "target_pick_cycle_s": float(TARGET_PICK_CYCLE_SEC),
    }


def _simple_oee_metrics():
    """v89：简化版OEE，用于大屏和报告。"""
    q = {
        "confirmed": int(getattr(run, "_verified_success_count", 0)) + int(getattr(run, "_verified_with_neighbors_count", 0)),
        "review": int(getattr(run, "_probable_success_count", 0)),
        "ng": int(getattr(run, "_fail_count", 0)) + int(getattr(run, "_verify_failed_count", 0)),
        "picked": int(getattr(run, "_success_count", 0)),
    }
    cm = _industrial_cycle_metrics()
    availability = 100.0 if str(getattr(run, "_task_final_state", "")) not in ("GDK_NOT_READY", "FINAL_CLEAR_SCAN_ERROR") else 0.0
    perf = 0.0
    try:
        if cm["avg_pick_cycle_s"] > 0:
            perf = min(120.0, max(0.0, float(TARGET_PICK_CYCLE_SEC) / cm["avg_pick_cycle_s"] * 100.0))
    except Exception:
        pass
    quality = 0.0
    if q["picked"] > 0:
        # REVIEW_WITH_GRIPPER_EVIDENCE 算作有证据复核，给质量分，但不等同强确认
        quality = (q["confirmed"] + q["review"] * 0.8) / max(1, q["picked"]) * 100.0
    return {
        "availability": round(availability, 1),
        "performance": round(perf, 1),
        "quality": round(quality, 1),
        "target_pick_cycle_s": float(TARGET_PICK_CYCLE_SEC),
    }


def _recipe_info():
    return {
        "recipe": RECIPE_NAME,
        "part": RECIPE_PART_NAME,
        "model": RECIPE_MODEL_NAME,
        "model_path": YOLO_MODEL_PATH,
        "base_max": int(getattr(run, "_base_max_pick", 0) or 0),
        "auto_extend_clear": int(getattr(run, "_auto_extend_clear_limit", 0) or 0),
        "effective_max": int(getattr(run, "_effective_max_pick", 0) or 0),
        "clear_all": bool(getattr(run, "_clear_all_mode", False)),
    }


def _final_quality_summary():
    ok = int(getattr(run, "_verified_success_count", 0))
    okn = int(getattr(run, "_verified_with_neighbors_count", 0))
    review = int(getattr(run, "_probable_success_count", 0))
    ng = int(getattr(run, "_fail_count", 0)) + int(getattr(run, "_verify_failed_count", 0))
    review_evidence = int(getattr(run, "_review_gripper_upgrade_count", 0))
    return {
        "OK": ok,
        "OK_WITH_NEIGHBORS": okn,
        "REVIEW_WITH_GRIPPER_EVIDENCE": review_evidence,
        "REVIEW": max(0, review - review_evidence),
        "NG": ng,
        "confirmed_total": ok + okn,
        "review_total": review,
        "picked_total": int(getattr(run, "_success_count", 0)),
    }


def _clear_all_refill_files_final(context=""):
    """v89：补料事务消费后彻底清理，避免二次触发安全位。"""
    try:
        for fp in [
            REFILL_PAUSE_FILE,
            REFILL_DONE_FILE,
            REFILL_CANCEL_FILE,
            REFILL_RETRY_SAFE_FILE,
            REFILL_REQUEST_META_FILE,
            REFILL_CONSUMED_META_FILE,
        ]:
            _remove_flag_file(fp)
        run._refill_request_id = ""
        run._refill_consumed_request_id = ""
        run._refill_request_latched = False
        run._refill_latch_reason = ""
        if context:
            print(f"  [补料事务v89] 已彻底清理补料事务文件: {context}")
    except Exception as e:
        print(f"  [补料事务v89] 清理补料事务文件失败: {e}")


def _clean_unknown_or_consumed_pause_v89(context=""):
    """v89：每轮最开始清理孤儿PAUSE或已消费PAUSE，绝不进入SAFE_TO_REFILL。"""
    try:
        if not os.path.exists(REFILL_PAUSE_FILE):
            return False
        rid = _current_refill_request_id() if "_current_refill_request_id" in globals() else ""
        if (not rid) or _is_refill_request_consumed(rid):
            print(f"  [补料事务v89] {context} 清理孤儿/已消费 PAUSE_REFILL rid={rid or 'NONE'}")
            _clear_all_refill_files_final(context or "orphan_or_consumed_pause")
            dashboard_update(
                state="running",
                step="refill_final_preclean",
                flow_step="scan",
                message=f"已清理孤儿/已消费补料信号 rid={rid or 'NONE'}",
                refill_state="AUTO",
                safety_mode="REFILL_FINAL_PRECLEAN",
                force=True,
            )
            return True
    except Exception as e:
        print(f"  [补料事务v89] 前置清理异常: {e}")
    return False


def _next_motion_cmd_id(name="motion"):
    try:
        run._motion_cmd_seq = int(getattr(run, "_motion_cmd_seq", 0)) + 1
        return f"{name}-{run._motion_cmd_seq:05d}"
    except Exception:
        return f"{name}-{int(time.time()*1000)}"


# ─────────────────────────────────────────────
# v90 Diffusion / Imitation Learning Dataset Recorder
# ─────────────────────────────────────────────
def _json_safe(v):
    try:
        import numpy as _np
        if isinstance(v, (_np.integer,)):
            return int(v)
        if isinstance(v, (_np.floating,)):
            return float(v)
        if isinstance(v, _np.ndarray):
            return v.tolist()
    except Exception:
        pass
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k).replace("/", "_"): _json_safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return str(v)


def _dataset_mkdir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _dataset_now_id():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _dataset_write_json(path, data):
    try:
        _dataset_mkdir(os.path.dirname(path))
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_json_safe(data), f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f"  [数据集v90] 写JSON失败 {path}: {e}")
        return False


def _dataset_append_jsonl(path, data):
    try:
        _dataset_mkdir(os.path.dirname(path))
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(_json_safe(data), ensure_ascii=False) + "\n")
        return True
    except Exception as e:
        print(f"  [数据集v90] 写JSONL失败 {path}: {e}")
        return False



def _dataset_log_image_error(msg):
    try:
        if not bool(getattr(run, "_record_demo", False)):
            return
        path = os.path.join(getattr(run, "_dataset_dir", DATASET_DIR_DEFAULT), DATASET_IMAGE_ERROR_LOG)
        _dataset_mkdir(os.path.dirname(path))
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")
    except Exception:
        pass


def _dataset_copy_existing_image(src_path, ep, step_idx, suffix="head_rgb", kind="head"):
    """
    v94：复制图片时严格区分 head / wrist / evidence。
    - head 只更新 last_head_image_rel/source 和兼容 last_image_rel/source
    - wrist 只更新 last_wrist_image_rel/source
    - evidence 不更新 observation 缓存，避免 verify/drop 污染训练观测
    """
    try:
        if not src_path or not os.path.exists(src_path):
            return ""
        if os.path.getsize(src_path) < int(DATASET_IMAGE_MIN_BYTES):
            return ""
        _dataset_mkdir(ep["image_dir"])
        dst = os.path.join(ep["image_dir"], f"{step_idx:06d}_{suffix}.{DATASET_IMAGE_FORMAT}")
        import shutil
        shutil.copy2(src_path, dst)
        rel = os.path.relpath(dst, ep["dir"])

        kind = str(kind or "head").lower()
        if kind == "head":
            ep["last_head_image_rel"] = rel
            ep["last_head_image_source"] = f"copy:{src_path}"
            # legacy compatibility
            ep["last_image_rel"] = rel
            ep["last_image_source"] = f"copy:{src_path}"
            run._dataset_image_count = int(getattr(run, "_dataset_image_count", 0)) + 1
            run._dataset_image_fallback_count = int(getattr(run, "_dataset_image_fallback_count", 0)) + 1
        elif kind == "wrist":
            ep["last_wrist_image_rel"] = rel
            ep["last_wrist_image_source"] = f"copy:{src_path}"
            run._dataset_wrist_image_count = int(getattr(run, "_dataset_wrist_image_count", 0)) + 1
            run._dataset_wrist_image_fallback_count = int(getattr(run, "_dataset_wrist_image_fallback_count", 0)) + 1
        else:
            # evidence: do not touch last observation cache
            run._dataset_evidence_image_count = int(getattr(run, "_dataset_evidence_image_count", 0)) + 1
        return rel
    except Exception as e:
        _dataset_log_image_error(f"copy_existing_image failed kind={kind} src={src_path}: {e}")
        return ""

def _dataset_copy_dashboard_image(ep, step_idx):
    if not DATASET_IMAGE_FALLBACK_DASHBOARD_ENABLE:
        return ""
    for p in DATASET_DASHBOARD_IMAGE_CANDIDATES:
        rel = _dataset_copy_existing_image(p, ep, step_idx, suffix="head_rgb", kind="head")
        if rel:
            return rel
    return ""


def _dataset_copy_final_evidence_images(ep, verify_img="", drop_img=""):
    copied = {}
    try:
        if verify_img and os.path.exists(verify_img):
            rel = _dataset_copy_existing_image(verify_img, ep, int(ep.get("step", 0)) + 100000, suffix="verify", kind="evidence")
            if rel:
                copied["verify_image"] = rel
        if drop_img and os.path.exists(drop_img):
            rel = _dataset_copy_existing_image(drop_img, ep, int(ep.get("step", 0)) + 100001, suffix="drop", kind="evidence")
            if rel:
                copied["drop_image"] = rel
    except Exception as e:
        _dataset_log_image_error(f"copy_final_evidence failed: {e}")
    return copied


def _dataset_validate_episode(ep, result=None):
    try:
        steps_path = ep.get("steps_path", "")
        steps = 0
        head_refs = 0
        wrist_refs = 0
        legacy_refs = 0
        missing_head_refs = 0
        missing_wrist_refs = 0
        action_nonzero = 0
        bad_head_filename = 0
        bad_wrist_filename = 0
        head_source_polluted = 0
        wrist_source_missing = 0

        if os.path.exists(steps_path):
            with open(steps_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    steps += 1
                    try:
                        obj = json.loads(line)
                        legacy = obj.get("observation_image", "")
                        head = obj.get("observation_image_head", legacy)
                        wrist = obj.get("observation_image_wrist", "")
                        state = obj.get("observation_state", {}) or {}
                        head_src = str(state.get("head_image_source", ""))
                        wrist_src = str(state.get("wrist_image_source", ""))

                        if legacy:
                            legacy_refs += 1
                        if head:
                            head_refs += 1
                            if DATASET_STRICT_OBSERVATION_FILENAME_CHECK and DATASET_HEAD_FILENAME_KEY not in os.path.basename(head):
                                bad_head_filename += 1
                            if not os.path.exists(os.path.join(ep["dir"], head)):
                                missing_head_refs += 1
                        if wrist:
                            wrist_refs += 1
                            if DATASET_STRICT_OBSERVATION_FILENAME_CHECK and DATASET_WRIST_FILENAME_KEY not in os.path.basename(wrist):
                                bad_wrist_filename += 1
                            if not os.path.exists(os.path.join(ep["dir"], wrist)):
                                missing_wrist_refs += 1

                        if DATASET_SOURCE_CONSISTENCY_CHECK:
                            hs = head_src.lower()
                            ws = wrist_src.lower()
                            if any(tok in hs for tok in DATASET_HEAD_SOURCE_FORBID_TOKENS):
                                head_source_polluted += 1
                            if wrist and not ws:
                                wrist_source_missing += 1

                        act = obj.get("action", [])
                        if isinstance(act, list) and len(act) >= 3:
                            if abs(float(act[0])) + abs(float(act[1])) + abs(float(act[2])) > 1e-5:
                                action_nonzero += 1
                    except Exception:
                        pass

        image_files = []
        head_files = []
        wrist_files = []
        img_dir = ep.get("image_dir", "")
        if os.path.isdir(img_dir):
            for root, _, files in os.walk(img_dir):
                for name in files:
                    if name.lower().endswith((".jpg", ".jpeg", ".png")):
                        full = os.path.join(root, name)
                        image_files.append(full)
                        if DATASET_HEAD_FILENAME_KEY in name:
                            head_files.append(full)
                        if DATASET_WRIST_FILENAME_KEY in name:
                            wrist_files.append(full)

        head_ratio = float(head_refs) / max(1, steps)
        wrist_ratio = float(wrist_refs) / max(1, steps)
        action_ratio = float(action_nonzero) / max(1, steps)
        source_consistency_ok = (
            bad_head_filename == 0
            and bad_wrist_filename == 0
            and head_source_polluted == 0
            and missing_head_refs == 0
            and missing_wrist_refs == 0
        )
        q = {
            "episode_id": ep.get("episode_id", ""),
            "steps": steps,
            "image_files": len(image_files),
            "head_image_files": len(head_files),
            "wrist_image_files": len(wrist_files),
            "image_refs": legacy_refs,
            "head_image_refs": head_refs,
            "wrist_image_refs": wrist_refs,
            "missing_head_refs": missing_head_refs,
            "missing_wrist_refs": missing_wrist_refs,
            "head_image_ref_ratio": round(head_ratio, 4),
            "wrist_image_ref_ratio": round(wrist_ratio, 4),
            "action_nonzero_count": action_nonzero,
            "action_nonzero_ratio": round(action_ratio, 4),
            "bad_head_filename": bad_head_filename,
            "bad_wrist_filename": bad_wrist_filename,
            "head_source_polluted_count": head_source_polluted,
            "wrist_source_missing_count": wrist_source_missing,
            "source_consistency_ok": source_consistency_ok,
            "steps_ok": steps >= int(DATASET_MIN_STEPS_WARN),
            "head_image_ok": len(head_files) > 0 and head_ratio >= float(DATASET_IMAGE_NONEMPTY_RATIO_WARN) and missing_head_refs == 0,
            "wrist_image_ok": len(wrist_files) > 0 and wrist_ratio >= float(DATASET_WRIST_NONEMPTY_RATIO_WARN) and missing_wrist_refs == 0,
            "action_ok": action_ratio >= float(DATASET_ACTION_NONZERO_RATIO_WARN),
            "image_ok": False,
            "image_source_last": ep.get("last_head_image_source", ep.get("last_image_source", "")),
            "wrist_image_source_last": ep.get("last_wrist_image_source", ""),
            "warn": [],
        }
        q["image_ok"] = bool(q["head_image_ok"] and ((not DATASET_MULTICAM_REQUIRED) or q["wrist_image_ok"]))
        if not q["steps_ok"]:
            q["warn"].append("steps_below_min")
        if not q["head_image_ok"]:
            q["warn"].append("head_image_missing_or_low_ratio")
        if DATASET_MULTICAM_REQUIRED and not q["wrist_image_ok"]:
            q["warn"].append("wrist_image_missing_or_low_ratio")
        if not q["action_ok"]:
            q["warn"].append("action_low_nonzero_ratio")
        if not q["source_consistency_ok"]:
            q["warn"].append("source_consistency_failed")
        if bad_head_filename:
            q["warn"].append("bad_head_filename")
        if bad_wrist_filename:
            q["warn"].append("bad_wrist_filename")
        if head_source_polluted:
            q["warn"].append("head_source_polluted_by_wrist")
        if missing_head_refs or missing_wrist_refs:
            q["warn"].append("missing_image_refs")
        if "_v99_validate_video_episode" in globals():
            q = _v99_validate_video_episode(ep, q)
        return q
    except Exception as e:
        return {"episode_id": ep.get("episode_id", ""), "error": str(e), "image_ok": False, "steps_ok": False, "source_consistency_ok": False, "warn": ["validate_exception"]}

def _dataset_update_quality_report(ep_quality):
    try:
        path = os.path.join(getattr(run, "_dataset_dir", DATASET_DIR_DEFAULT), DATASET_QUALITY_REPORT_NAME)
        data = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        episodes = data.get("episodes", [])
        episodes = [e for e in episodes if e.get("episode_id") != ep_quality.get("episode_id")]
        episodes.append(ep_quality)
        ok_images = sum(1 for e in episodes if e.get("image_ok"))
        ok_head = sum(1 for e in episodes if e.get("head_image_ok"))
        ok_wrist = sum(1 for e in episodes if e.get("wrist_image_ok"))
        ok_action = sum(1 for e in episodes if e.get("action_ok"))
        ok_source = sum(1 for e in episodes if e.get("source_consistency_ok"))
        ok_steps = sum(1 for e in episodes if e.get("steps_ok"))
        data = {
            "dataset_version": DATASET_VERSION_V99 if "DATASET_VERSION_V99" in globals() else DATASET_VERSION,
            "script_version": SCRIPT_VERSION,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "episode_count": len(episodes),
            "image_ok_count": ok_images,
            "head_image_ok_count": ok_head,
            "wrist_image_ok_count": ok_wrist,
            "action_ok_count": ok_action,
            "source_consistency_ok_count": ok_source,
            "steps_ok_count": ok_steps,
            "total_steps": sum(int(e.get("steps", 0)) for e in episodes),
            "total_image_files": sum(int(e.get("image_files", 0)) for e in episodes),
            "total_head_image_files": sum(int(e.get("head_image_files", 0)) for e in episodes),
            "total_wrist_image_files": sum(int(e.get("wrist_image_files", 0)) for e in episodes),
            "video_ok_count": sum(1 for e in episodes if e.get("video_ok")),
            "video_key_ok_count": sum(1 for e in episodes if e.get("video_key_ok")),
            "total_video_frames": sum(int(e.get("video_frame_count", 0)) for e in episodes),
            "total_video_key_frames": sum(int(e.get("video_key_frame_count", 0)) for e in episodes),
            "total_video_approach_frames": sum(int(e.get("video_approach_frame_count", 0)) for e in episodes),
            "total_video_fine_push_frames": sum(int(e.get("video_fine_push_frame_count", 0)) for e in episodes),
            "video_approach_ok_count": sum(1 for e in episodes if e.get("video_approach_ok")),
            "video_fine_push_ok_count": sum(1 for e in episodes if e.get("video_fine_push_ok")),
            "episodes": episodes[-200:],
        }
        _dataset_write_json(path, data)
    except Exception as e:
        print(f"  [数据集v92] 更新质量报告失败: {e}")


def _dataset_camera_type_candidates_for_wrist(arm):
    """v93：兼容不同GDK枚举名，尽量直接读取腕部RGB；失败再用Dashboard兜底。"""
    try:
        names_left = ["kHandLeftColor", "kHandLeftRgb", "kLeftHandColor", "kLeftHandRgb", "kHandLeft"]
        names_right = ["kHandRightColor", "kHandRightRgb", "kRightHandColor", "kRightHandRgb", "kHandRight"]
        names = names_left if str(arm).lower().startswith("left") else names_right
        out = []
        for n in names:
            v = getattr(agibot_gdk.CameraType, n, None)
            if v is not None:
                out.append(v)
        return out
    except Exception:
        return []


def _dataset_copy_dashboard_wrist_image(ep, step_idx, arm):
    if not DATASET_WRIST_FALLBACK_DASHBOARD_ENABLE:
        return ""
    candidates = DATASET_LEFT_WRIST_IMAGE_CANDIDATES if str(arm).lower().startswith("left") else DATASET_RIGHT_WRIST_IMAGE_CANDIDATES
    suffix = "left_wrist_rgb" if str(arm).lower().startswith("left") else "right_wrist_rgb"
    for p in candidates:
        rel = _dataset_copy_existing_image(p, ep, step_idx, suffix=suffix, kind="wrist")
        if rel:
            ep["last_wrist_image_rel"] = rel
            ep["last_wrist_image_source"] = f"copy:{p}"
            run._dataset_wrist_image_count = int(getattr(run, "_dataset_wrist_image_count", 0)) + 1
            return rel
    return ""


def _dataset_save_wrist_rgb(camera, ep, step_idx, arm):
    """
    v93：保存当前执行手的腕部RGB。
    优先直接从GDK手部相机取图；失败后复制Dashboard latest_hand_left/right。
    """
    if not DATASET_RECORD_WRIST_ENABLE:
        return ep.get("last_wrist_image_rel", "") if isinstance(ep, dict) else ""
    if camera is not None and DATASET_DIRECT_WRIST_CAMERA_TRY:
        errs = []
        for cam_type in _dataset_camera_type_candidates_for_wrist(arm):
            try:
                img_msg = None
                try:
                    if "safe_get_latest_image" in globals():
                        img_msg = safe_get_latest_image(camera, cam_type, f"Dataset Wrist RGB {arm}", retry=1)
                except Exception as e:
                    errs.append(f"safe={e}")
                    img_msg = None
                if img_msg is None:
                    try:
                        img_msg = camera.get_latest_image(cam_type)
                    except Exception as e:
                        errs.append(f"get={e}")
                        img_msg = None
                img = None
                if img_msg is not None:
                    try:
                        img = decode_color(img_msg)
                    except Exception as e:
                        errs.append(f"decode={e}")
                        img = None
                if img is not None:
                    suffix = "left_wrist_rgb" if str(arm).lower().startswith("left") else "right_wrist_rgb"
                    img_path = os.path.join(ep["image_dir"], f"{step_idx:06d}_{suffix}.{DATASET_IMAGE_FORMAT}")
                    _dataset_mkdir(os.path.dirname(img_path))
                    ok = cv2.imwrite(img_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), int(DATASET_IMAGE_QUALITY)])
                    if ok and os.path.exists(img_path) and os.path.getsize(img_path) >= int(DATASET_IMAGE_MIN_BYTES):
                        rel = os.path.relpath(img_path, ep["dir"])
                        ep["last_wrist_image_rel"] = rel
                        ep["last_wrist_image_source"] = "direct_camera"
                        run._dataset_wrist_image_count = int(getattr(run, "_dataset_wrist_image_count", 0)) + 1
                        run._dataset_wrist_image_direct_count = int(getattr(run, "_dataset_wrist_image_direct_count", 0)) + 1
                        return rel
            except Exception as e:
                errs.append(str(e))
        if DATASET_VERBOSE_IMAGE_FAILURE and errs:
            _dataset_log_image_error(f"wrist direct failed arm={arm}: " + " | ".join(errs[-6:]))

    rel = _dataset_copy_dashboard_wrist_image(ep, step_idx, arm)
    if rel:
        return rel

    last = ep.get("last_wrist_image_rel", "") if isinstance(ep, dict) else ""
    if not last:
        _dataset_log_image_error(f"all wrist image sources failed episode={ep.get('episode_id','')} step={step_idx} arm={arm}")
    return last

def _dataset_save_head_rgb(camera, ep, step_idx):
    """
    v92：图像保存三层兜底：
    1) 直接从 GDK HeadColor 取图保存；
    2) 失败则复制 Dashboard 现成 latest_head_color/latest_camera；
    3) 仍失败则复用上一张图像路径，并写 image error log。
    """
    if not DATASET_RECORD_RGB_ENABLE:
        return ep.get("last_image_rel", "") if isinstance(ep, dict) else ""

    # A. direct camera path
    if camera is not None:
        try:
            img_msg = None
            direct_errs = []
            try:
                if "safe_get_latest_image" in globals():
                    img_msg = safe_get_latest_image(camera, agibot_gdk.CameraType.kHeadColor, "Dataset Head RGB", retry=1)
            except Exception as e:
                direct_errs.append(f"safe_get_latest_image={e}")
                img_msg = None
            if img_msg is None:
                try:
                    img_msg = camera.get_latest_image(agibot_gdk.CameraType.kHeadColor)
                except Exception as e:
                    direct_errs.append(f"get_latest_image={e}")
                    img_msg = None

            img = None
            if img_msg is not None:
                try:
                    img = decode_color(img_msg)
                except Exception as e:
                    direct_errs.append(f"decode_color={e}")
                    img = None

            if img is not None:
                img_path = os.path.join(ep["image_dir"], f"{step_idx:06d}_head_rgb.{DATASET_IMAGE_FORMAT}")
                _dataset_mkdir(os.path.dirname(img_path))
                ok = cv2.imwrite(img_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), int(DATASET_IMAGE_QUALITY)])
                if ok and os.path.exists(img_path) and os.path.getsize(img_path) >= int(DATASET_IMAGE_MIN_BYTES):
                    rel = os.path.relpath(img_path, ep["dir"])
                    ep["last_head_image_rel"] = rel
                    ep["last_head_image_source"] = "direct_camera"
                    ep["last_image_rel"] = rel
                    ep["last_image_source"] = "direct_camera"
                    run._dataset_image_count = int(getattr(run, "_dataset_image_count", 0)) + 1
                    run._dataset_image_direct_count = int(getattr(run, "_dataset_image_direct_count", 0)) + 1
                    return rel
                direct_errs.append(f"cv2.imwrite failed_or_small path={img_path}")
            else:
                direct_errs.append("img_none")
            if DATASET_VERBOSE_IMAGE_FAILURE:
                _dataset_log_image_error("direct camera image failed: " + " | ".join(direct_errs))
        except Exception as e:
            _dataset_log_image_error(f"direct camera image exception: {e}")

    # B. dashboard fallback
    rel = _dataset_copy_dashboard_image(ep, step_idx)
    if rel:
        return rel

    # C. reuse previous
    last = ep.get("last_image_rel", "") if isinstance(ep, dict) else ""
    if not last:
        _dataset_log_image_error(f"all image sources failed episode={ep.get('episode_id','')} step={step_idx}")
    return last

def _dataset_get_joint_state_compact(robot):
    try:
        js = robot.get_joint_states()
        out = []
        for j in getattr(js, "joint_states", []) or []:
            out.append({
                "name": getattr(j, "name", ""),
                "pos": float(getattr(j, "position", 0.0)),
                "vel": float(getattr(j, "velocity", 0.0)),
                "effort": float(getattr(j, "effort", 0.0)),
            })
        return out
    except Exception:
        return []


def _dataset_start_episode(row_name="", arm="", target=None, mode="normal"):
    if not bool(getattr(run, "_record_demo", False)):
        return None
    try:
        run._dataset_episode_seq = int(getattr(run, "_dataset_episode_seq", 0)) + 1
        episode_id = f"episode_{run._dataset_episode_seq:06d}_{_dataset_now_id()}"
        ep_dir = os.path.join(run._dataset_dir, "raw", episode_id)
        img_dir = os.path.join(ep_dir, "images")
        _dataset_mkdir(img_dir)
        ep = {
            "episode_id": episode_id,
            "dir": ep_dir,
            "image_dir": img_dir,
            "steps_path": os.path.join(ep_dir, "steps.jsonl"),
            "result_path": os.path.join(ep_dir, "result.json"),
            "step": 0,
            "row": str(row_name),
            "arm": str(arm),
            "target": target or {},
            "mode": str(mode),
            "start_time": time.time(),
            "last_record_time": 0.0,
            "video_recorder": None,
            "video_index_rel": "",
            "video_selected_wrist_rel": "",
            "video_frame_count": 0,
            "video_key_frame_count": 0,
            "last_xyz": None,
            "last_image_rel": "",
            "last_image_source": "",
            "last_head_image_rel": "",
            "last_head_image_source": "",
            "last_wrist_image_rel": "",
            "last_wrist_image_source": "",
            "last_servo_record_time": 0.0,
        }
        meta = {
            "dataset_version": DATASET_VERSION_V99 if "DATASET_VERSION_V99" in globals() else DATASET_VERSION,
            "script_version": SCRIPT_VERSION,
            "episode_id": episode_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "row": str(row_name),
            "arm": str(arm),
            "mode": str(mode),
            "target": _json_safe(target or {}),
            "feature_names": {
                "observation_image": "legacy head rgb image path",
                "observation_image_head": "head rgb image path",
                "observation_image_wrist": "selected wrist rgb image path",
                "observation_state": "robot state dict",
                "action": "dx dy dz gripper_cmd"
            },
            "note": "No slash is used in feature names. v93 records head + selected wrist images for visual diffusion."
        }
        _dataset_write_json(os.path.join(ep_dir, "meta.json"), meta)
        run._dataset_current_episode = ep
        print(f"  [数据集v90] 开始采集 episode={episode_id} row={row_name} arm={arm}")
        return ep
    except Exception as e:
        print(f"  [数据集v90] 创建episode失败: {e}")
        return None



def _dataset_update_sanity_report(ep_quality):
    """v94：单独生成 sanity report，方便训练前快速判断是否可用。"""
    try:
        path = os.path.join(getattr(run, "_dataset_dir", DATASET_DIR_DEFAULT), DATASET_SANITY_REPORT_NAME)
        data = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        episodes = data.get("episodes", [])
        episodes = [e for e in episodes if e.get("episode_id") != ep_quality.get("episode_id")]
        episodes.append(ep_quality)
        data = {
            "dataset_version": DATASET_VERSION_V99 if "DATASET_VERSION_V99" in globals() else DATASET_VERSION,
            "script_version": SCRIPT_VERSION,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "episode_count": len(episodes),
            "ready_for_conversion_count": sum(
                1 for e in episodes
                if e.get("steps_ok") and e.get("head_image_ok") and e.get("wrist_image_ok") and e.get("action_ok") and e.get("source_consistency_ok")
            ),
            "bad_head_total": sum(int(e.get("bad_head_filename", 0)) for e in episodes),
            "bad_wrist_total": sum(int(e.get("bad_wrist_filename", 0)) for e in episodes),
            "head_source_polluted_total": sum(int(e.get("head_source_polluted_count", 0)) for e in episodes),
            "missing_head_refs_total": sum(int(e.get("missing_head_refs", 0)) for e in episodes),
            "missing_wrist_refs_total": sum(int(e.get("missing_wrist_refs", 0)) for e in episodes),
            "episodes": episodes[-200:],
        }
        _dataset_write_json(path, data)
    except Exception as e:
        print(f"  [数据集v94] 更新sanity报告失败: {e}")



def _v99f_slow_demo_active():
    try:
        if not DATASET_SLOW_DEMO_ENABLE:
            return False
        if DATASET_SLOW_DEMO_ONLY_RECORD_DEMO and not bool(getattr(run, "_record_demo", False)):
            return False
        return True
    except Exception:
        return False


def _v99f_phase_slow_scale(phase):
    p = str(phase or "")
    if not _v99f_slow_demo_active():
        return 1.0
    if p.startswith("servo_fine_push") or p == "fine_push_start":
        return float(DATASET_SLOW_DEMO_FINE_PUSH_SCALE)
    if p.startswith("servo_approach") or p == "approach_start":
        return float(DATASET_SLOW_DEMO_APPROACH_SCALE)
    if p.startswith("servo_align") or p == "align_start":
        return float(DATASET_SLOW_DEMO_ALIGN_SCALE)
    return 1.0


def _v99f_phase_min_duration(phase):
    p = str(phase or "")
    if not _v99f_slow_demo_active():
        return 0.0
    if p.startswith("servo_fine_push") or p == "fine_push_start":
        return float(DATASET_SLOW_DEMO_MIN_DURATION_FINE_PUSH)
    if p.startswith("servo_approach") or p == "approach_start":
        return float(DATASET_SLOW_DEMO_MIN_DURATION_APPROACH)
    if p.startswith("servo_align") or p == "align_start":
        return float(DATASET_SLOW_DEMO_MIN_DURATION_ALIGN)
    return 0.0


def _v99f_sleep_for_phase(phase, base_dt=0.0):
    """
    v99f：在 record-demo 慢动作采集时给关键阶段留更多视频帧。
    这是保守做法：不改目标点，只在关键阶段插入额外等待。
    """
    try:
        if not _v99f_slow_demo_active():
            return
        extra = 0.0
        p = str(phase or "")
        if p.startswith("servo_fine_push"):
            extra = 0.08
        elif p.startswith("servo_approach"):
            extra = 0.06
        elif p.startswith("servo_align"):
            extra = 0.03
        if extra > 0:
            time.sleep(extra)
    except Exception:
        pass

class _V99VideoRecorder:
    def __init__(self, ep, arm, fps=None, size=None, codec=None):
        self.ep = ep
        self.arm = str(arm or ep.get("arm", "") or "unknown")
        self.fps = float(fps or DATASET_VIDEO_FPS)
        self.size = tuple(size or DATASET_VIDEO_SIZE)
        self.codec = str(codec or DATASET_VIDEO_CODEC)
        self.start_wall_time = time.time()
        self.start_monotonic = time.monotonic()
        self.frame_count = 0
        self.key_frame_count = 0
        self.last_capture_t = 0.0
        self.closed = False
        self.queue = []
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.thread = None
        self.video_rel = ""
        self.video_path = ""
        self.index_rel = "video_index.json"
        self.index_path = os.path.join(ep["dir"], self.index_rel)
        self.preview_dir = os.path.join(ep["dir"], "video_preview")
        _dataset_mkdir(self.preview_dir)
        self.frame_index = []
        self.writer = None

    def start(self):
        try:
            video_dir = os.path.join(self.ep["dir"], "videos")
            _dataset_mkdir(video_dir)
            name = f"selected_wrist_{self.arm}{DATASET_VIDEO_EXT}"
            self.video_path = os.path.join(video_dir, name)
            self.video_rel = os.path.relpath(self.video_path, self.ep["dir"])
            fourcc = cv2.VideoWriter_fourcc(*self.codec)
            self.writer = cv2.VideoWriter(self.video_path, fourcc, self.fps, self.size)
            if not self.writer or not self.writer.isOpened():
                print(f"  [V99视频] VideoWriter打开失败: {self.video_path}")
                self.writer = None
                return False
            self.thread = threading.Thread(target=self._run, name="v99_video_writer", daemon=True)
            self.thread.start()
            print(f"  [V99视频] selected wrist video started: {self.video_rel} fps={self.fps} size={self.size} arm={self.arm}")
            return True
        except Exception as e:
            print(f"  [V99视频] start failed: {e}")
            return False

    def put(self, frame_bgr, phase="", source="", step_idx=-1, timestamp=None, trainable=False):
        if self.closed or frame_bgr is None:
            return False
        try:
            ts = float(timestamp if timestamp is not None else time.time())
            if frame_bgr.shape[1] != self.size[0] or frame_bgr.shape[0] != self.size[1]:
                frame_bgr = cv2.resize(frame_bgr, self.size, interpolation=cv2.INTER_AREA)
            with self.lock:
                if len(self.queue) >= int(DATASET_VIDEO_QUEUE_MAX):
                    self.queue.pop(0)
                self.queue.append((frame_bgr.copy(), str(phase), str(source), int(step_idx), ts, bool(trainable)))
                self.event.set()
            return True
        except Exception as e:
            print(f"  [V99视频] put failed: {e}")
            return False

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
            frame_bgr, phase, source, step_idx, ts, trainable = item
            try:
                if self.writer is not None:
                    self.writer.write(frame_bgr)
                frame_no = self.frame_count
                self.frame_count += 1
                if trainable or phase in DATASET_VIDEO_KEY_PHASES:
                    self.key_frame_count += 1
                preview_rel = ""
                if DATASET_VIDEO_PREVIEW_JPG_ENABLE and (frame_no % int(DATASET_VIDEO_PREVIEW_EVERY_N_FRAMES) == 0):
                    preview_name = f"{frame_no:06d}_{phase or 'frame'}.jpg"
                    preview_path = os.path.join(self.preview_dir, preview_name)
                    _v99_atomic_imwrite(preview_path, frame_bgr, quality=85)
                    preview_rel = os.path.relpath(preview_path, self.ep["dir"])
                self.frame_index.append({
                    "frame": int(frame_no),
                    "timestamp": round(float(ts), 6),
                    "t_from_episode_start": round(float(ts) - float(self.ep.get("start_time", ts)), 6),
                    "phase": phase,
                    "source": source,
                    "step_idx": int(step_idx),
                    "trainable_phase": bool(trainable),
                    "preview": preview_rel,
                })
            except Exception as e:
                print(f"  [V99视频] writer loop failed: {e}")


    def start_continuous_capture(self, camera=None):
        """
        v99f：后台连续抓 selected wrist。
        这个线程负责采图；writer线程负责写视频。主控制线程不被阻塞。
        """
        try:
            self.camera = camera
            self.capture_closed = False
            self.capture_thread = threading.Thread(target=self._capture_loop, name="v99f_wrist_capture", daemon=True)
            self.capture_thread.start()
            print(f"  [V99F视频] continuous capture started arm={self.arm} fps={DATASET_VIDEO_CONTINUOUS_FPS}")
            return True
        except Exception as e:
            print(f"  [V99F视频] start continuous capture failed: {e}")
            return False

    def _phase_snapshot(self):
        try:
            phase = str(self.ep.get("last_phase", ""))
            step_idx = int(self.ep.get("last_step_idx", -1))
            trainable = bool(_v99_phase_trainable(phase))
            return phase, step_idx, trainable
        except Exception:
            return "", -1, False

    def _capture_loop(self):
        interval = float(DATASET_VIDEO_CONTINUOUS_INTERVAL_SEC)
        last_log = 0.0
        while not getattr(self, "capture_closed", False) and not self.closed:
            try:
                if int(getattr(self, "frame_count", 0)) >= int(DATASET_VIDEO_MAX_FRAMES_PER_EPISODE):
                    time.sleep(0.05)
                    continue
                phase, step_idx, trainable = self._phase_snapshot()

                # v99f: only record key training window.
                if bool(DATASET_VIDEO_KEY_WINDOW_ONLY):
                    if _v99f_phase_should_stop(phase):
                        self.capture_closed = True
                        break
                    if not _v99f_phase_should_record(phase):
                        time.sleep(interval)
                        continue

                frame, source = _v99_get_selected_wrist_bgr(getattr(self, "camera", None), self.arm)
                if frame is not None:
                    self.put(frame, phase=phase, source=source, step_idx=step_idx, timestamp=time.time(), trainable=True)
                else:
                    now = time.time()
                    if now - last_log > 3.0:
                        print(f"  [V99F视频] capture frame failed arm={self.arm} phase={phase}")
                        last_log = now
                time.sleep(interval)
            except Exception as e:
                print(f"  [V99F视频] capture loop failed: {e}")
                time.sleep(0.2)

    def close(self):
        if self.closed:
            return
        self.capture_closed = True
        try:
            if hasattr(self, 'capture_thread') and self.capture_thread is not None:
                self.capture_thread.join(timeout=2.0)
        except Exception:
            pass
        self.closed = True
        try:
            self.event.set()
            if self.thread is not None:
                self.thread.join(timeout=3.0)
        except Exception:
            pass
        try:
            if self.writer is not None:
                self.writer.release()
        except Exception:
            pass
        try:
            index = {
                "script_version": SCRIPT_VERSION,
                "dataset_version": DATASET_VERSION_V99 if "DATASET_VERSION_V99" in globals() else DATASET_VERSION,
                "video_type": "selected_wrist",
                "continuous_capture": bool(DATASET_VIDEO_CONTINUOUS_CAPTURE),
                "key_window_only": bool(DATASET_VIDEO_KEY_WINDOW_ONLY),
                "slow_demo": bool(_v99f_slow_demo_active()) if "_v99f_slow_demo_active" in globals() else False,
                "slow_demo_scales": {"align": DATASET_SLOW_DEMO_ALIGN_SCALE, "approach": DATASET_SLOW_DEMO_APPROACH_SCALE, "fine_push": DATASET_SLOW_DEMO_FINE_PUSH_SCALE},
                "slow_demo_min_duration": {"align": DATASET_SLOW_DEMO_MIN_DURATION_ALIGN, "approach": DATASET_SLOW_DEMO_MIN_DURATION_APPROACH, "fine_push": DATASET_SLOW_DEMO_MIN_DURATION_FINE_PUSH},
                "stop_phases": list(DATASET_VIDEO_STOP_PHASES),
                "start_phases": list(DATASET_VIDEO_START_PHASES),
                "continuous_fps": float(DATASET_VIDEO_CONTINUOUS_FPS),
                "arm": self.arm,
                "path": self.video_rel,
                "fps": self.fps,
                "size": list(self.size),
                "codec": self.codec,
                "start_wall_time": round(float(self.start_wall_time), 6),
                "start_monotonic": round(float(self.start_monotonic), 6),
                "frame_count": int(self.frame_count),
                "key_frame_count": int(self.key_frame_count),
                "note": DATASET_VIDEO_NOTE,
                "sampling_note": "v99c sparse keyframe video: playback fps is for viewing; timestamps in frames are the source of truth.",
                "phase_intervals_sec": {"align": DATASET_VIDEO_INTERVAL_ALIGN_SEC, "approach": DATASET_VIDEO_INTERVAL_APPROACH_SEC, "fine_push": DATASET_VIDEO_INTERVAL_FINE_PUSH_SEC, "nontrain": DATASET_VIDEO_INTERVAL_NONTRAIN_SEC, "retreat": DATASET_VIDEO_INTERVAL_RETREAT_SEC},
                "frames": self.frame_index,
            }
            _dataset_write_json(self.index_path, index)
            self.ep["video_index_rel"] = self.index_rel
            self.ep["video_selected_wrist_rel"] = self.video_rel
            self.ep["video_frame_count"] = int(self.frame_count)
            self.ep["video_key_frame_count"] = int(self.key_frame_count)
            print(f"  [V99视频] closed frames={self.frame_count} key={self.key_frame_count} path={self.video_rel}")
        except Exception as e:
            print(f"  [V99视频] write index failed: {e}")


def _v99_atomic_imwrite(path, img, quality=90):
    """
    v99f：原子写 jpg。
    不再使用 xxx.jpg.tmp 给 cv2.imwrite，因为 OpenCV 会按 .tmp 后缀找编码器。
    改为 imencode('.jpg') 后写入临时文件，再 os.replace。
    """
    try:
        _dataset_mkdir(os.path.dirname(path))
        if not DATASET_VIDEO_ATOMIC_WRITE:
            return cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        tmp = path + ".tmp"
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return False
        with open(tmp, "wb") as f:
            f.write(buf.tobytes())
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f"  [V99F图片] atomic imwrite failed {path}: {e}")
        return False

def _v99_phase_trainable(phase):
    p = str(phase or "")
    return p in DATASET_VIDEO_TRAINABLE_PHASES or p.startswith("servo_approach") or p.startswith("servo_fine_push")


def _v99_phase_key(phase):
    p = str(phase or "")
    return p in DATASET_VIDEO_KEY_PHASES or p.startswith("servo_approach") or p.startswith("servo_fine_push")


def _v99f_phase_should_record(phase):
    p = str(phase or "")
    if p in DATASET_VIDEO_STOP_PHASES:
        return False
    if p in DATASET_VIDEO_START_PHASES:
        return True
    return _v99_phase_trainable(p)


def _v99f_phase_should_stop(phase):
    p = str(phase or "")
    return p in DATASET_VIDEO_STOP_PHASES or p.startswith("servo_retreat") or p.startswith("servo_drop")


def _v99_get_selected_wrist_bgr(camera, arm):
    errs = []
    if camera is not None and DATASET_VIDEO_DIRECT_CAMERA_FIRST:
        try:
            cands = _dataset_camera_type_candidates_for_wrist(arm) if "_dataset_camera_type_candidates_for_wrist" in globals() else []
            for cam_type in cands:
                try:
                    img_msg = None
                    try:
                        if "safe_get_latest_image" in globals():
                            img_msg = safe_get_latest_image(camera, cam_type, f"V99 Wrist Video {arm}", retry=1)
                    except Exception as e:
                        errs.append(f"safe={e}")
                    if img_msg is None:
                        try:
                            img_msg = camera.get_latest_image(cam_type)
                        except Exception as e:
                            errs.append(f"get={e}")
                    if img_msg is not None:
                        img = decode_color(img_msg)
                        if img is not None:
                            return img, "direct_camera"
                except Exception as e:
                    errs.append(str(e))
        except Exception as e:
            errs.append(str(e))
    if DATASET_VIDEO_DASHBOARD_FALLBACK:
        candidates = DATASET_LEFT_WRIST_IMAGE_CANDIDATES if str(arm).lower().startswith("left") else DATASET_RIGHT_WRIST_IMAGE_CANDIDATES
        for p in candidates:
            try:
                if p and os.path.exists(p) and os.path.getsize(p) >= int(DATASET_IMAGE_MIN_BYTES):
                    img = cv2.imread(p, cv2.IMREAD_COLOR)
                    if img is not None:
                        return img, f"dashboard:{p}"
            except Exception as e:
                errs.append(str(e))
    if errs and "DATASET_VERBOSE_IMAGE_FAILURE" in globals() and DATASET_VERBOSE_IMAGE_FAILURE:
        _dataset_log_image_error("v99 wrist frame failed: " + " | ".join(errs[-5:]))
    return None, "failed"


def _v99_video_start_episode(ep, arm, camera=None):
    if not DATASET_VIDEO_RECORD_ENABLE:
        return None
    try:
        rec = _V99VideoRecorder(ep, arm=arm)
        if rec.start():
            ep["video_recorder"] = rec
            if bool(DATASET_VIDEO_CONTINUOUS_CAPTURE):
                rec.start_continuous_capture(camera=camera)
            return rec
    except Exception as e:
        print(f"  [V99视频] start episode failed: {e}")
    return None


def _v99_video_close_episode(ep):
    try:
        rec = ep.get("video_recorder") if isinstance(ep, dict) else None
        if rec is not None:
            rec.close()
            ep["video_recorder"] = None
    except Exception as e:
        print(f"  [V99视频] close episode failed: {e}")


def _v99_video_maybe_capture(camera, ep, arm, phase, step_idx):
    """
    v99f：record_step 只更新当前 phase/step，并确保连续采集线程启动。
    真正采帧由 recorder._capture_loop 后台完成。
    """
    if not DATASET_VIDEO_RECORD_ENABLE or not ep:
        return
    try:
        ep["last_phase"] = str(phase or "")
        ep["last_step_idx"] = int(step_idx)
        rec = ep.get("video_recorder")

        if bool(DATASET_VIDEO_KEY_WINDOW_ONLY) and "_v99f_phase_should_stop" in globals() and _v99f_phase_should_stop(phase):
            if rec is not None:
                try:
                    rec.capture_closed = True
                except Exception:
                    pass
            return

        if rec is None:
            # v99f: do not start recorder until key window begins.
            if bool(DATASET_VIDEO_KEY_WINDOW_ONLY) and "_v99f_phase_should_record" in globals() and not _v99f_phase_should_record(phase):
                return
            _v99_video_start_episode(ep, arm, camera=camera)
            return
        if bool(DATASET_VIDEO_CONTINUOUS_CAPTURE):
            return

        # fallback: old sparse step-triggered capture if continuous disabled
        now_mono = time.monotonic()
        trainable = _v99_phase_trainable(phase)
        interval = float(DATASET_VIDEO_CAPTURE_INTERVAL_SEC)
        if now_mono - float(getattr(rec, "last_capture_t", 0.0)) < interval:
            return
        rec.last_capture_t = now_mono
        frame, source = _v99_get_selected_wrist_bgr(camera, arm)
        if frame is not None:
            rec.put(frame, phase=str(phase), source=source, step_idx=int(step_idx), timestamp=time.time(), trainable=trainable)
    except Exception as e:
        print(f"  [V99F视频] maybe capture failed: {e}")


def _v99_validate_video_episode(ep, q):
    try:
        idx_path = os.path.join(ep["dir"], "video_index.json")
        video_ok = False
        frame_count = 0
        key_count = 0
        approach_count = 0
        fine_push_count = 0
        if os.path.exists(idx_path):
            data = json.load(open(idx_path, "r", encoding="utf-8"))
            frames = data.get("frames", [])
            frame_count = int(data.get("frame_count", 0))
            key_count = int(data.get("key_frame_count", 0))
            approach_count = sum(1 for x in frames if str(x.get("phase","")).startswith("servo_approach") or str(x.get("phase","")) == "approach_start")
            fine_push_count = sum(1 for x in frames if str(x.get("phase","")).startswith("servo_fine_push") or str(x.get("phase","")) == "fine_push_start")
            video_rel = data.get("path", "")
            exists = bool(video_rel and os.path.exists(os.path.join(ep["dir"], video_rel)))
            if bool(DATASET_VIDEO_KEY_WINDOW_ONLY):
                video_ok = bool(exists and key_count >= int(DATASET_VIDEO_MIN_KEY_FRAMES_WARN))
            else:
                video_ok = bool(exists and frame_count >= int(DATASET_VIDEO_MIN_TOTAL_FRAMES_WARN))
        q["video_ok"] = bool(video_ok)
        q["video_frame_count"] = int(frame_count)
        q["video_key_frame_count"] = int(key_count)
        q["video_approach_frame_count"] = int(approach_count)
        q["video_fine_push_frame_count"] = int(fine_push_count)
        q["video_key_ok"] = key_count >= int(DATASET_VIDEO_MIN_KEY_FRAMES_WARN)
        q["video_approach_ok"] = approach_count >= int(DATASET_VIDEO_MIN_APPROACH_FRAMES_WARN)
        q["video_fine_push_ok"] = fine_push_count >= int(DATASET_VIDEO_MIN_FINE_PUSH_FRAMES_WARN)
        if not q["video_ok"]:
            q.setdefault("warn", []).append("video_key_window_low_frames")
        if not q["video_key_ok"]:
            q.setdefault("warn", []).append("video_key_frames_low")
        if not q["video_approach_ok"]:
            q.setdefault("warn", []).append("video_approach_frames_low")
        if not q["video_fine_push_ok"]:
            q.setdefault("warn", []).append("video_fine_push_frames_low")
        return q
    except Exception as e:
        q["video_ok"] = False
        q.setdefault("warn", []).append(f"video_validate_exception:{e}")
        return q


def _dataset_record_step(phase, robot=None, camera=None, arm=None, xyz=None, target=None, action=None, extra=None, force=False):
    """
    v94：多相机一致性记录。
    observation_image_head 只来自 head cache；observation_image_wrist 只来自 wrist cache。
    evidence 图片不会污染任何 observation。
    """
    if not bool(getattr(run, "_record_demo", False)):
        return
    ep = getattr(run, "_dataset_current_episode", None)
    if not ep:
        return
    try:
        now = time.time()
        if (not force) and now - float(ep.get("last_record_time", 0.0)) < float(DATASET_RECORD_INTERVAL_SEC):
            return
        if int(ep.get("step", 0)) >= int(DATASET_RECORD_MAX_STEPS_PER_EPISODE):
            return

        step_idx = int(ep.get("step", 0))
        ep["step"] = step_idx + 1
        ep["last_record_time"] = now
        arm_use = str(arm or ep.get("arm", ""))
        _v99_video_maybe_capture(camera, ep, arm_use, phase, step_idx)
        if "_v99f_sleep_for_phase" in globals():
            _v99f_sleep_for_phase(phase)

        head_rel = ""
        wrist_rel = ""

        should_capture = camera is not None and (force or DATASET_FORCE_IMAGE_ON_PHASE_STEP)
        if should_capture:
            head_rel = _dataset_save_head_rgb(camera, ep, step_idx)
            # Ensure head rel comes from head cache only, even if a later wrist copy happens
            head_rel = ep.get("last_head_image_rel", head_rel or ep.get("last_image_rel", ""))
            wrist_rel = _dataset_save_wrist_rgb(camera, ep, step_idx, arm_use)
            wrist_rel = ep.get("last_wrist_image_rel", wrist_rel)

        if (not head_rel) and DATASET_REUSE_LAST_IMAGE_FOR_SERVO:
            head_rel = ep.get("last_head_image_rel", ep.get("last_image_rel", ""))
        if (not wrist_rel) and DATASET_REUSE_LAST_IMAGE_FOR_SERVO:
            wrist_rel = ep.get("last_wrist_image_rel", "")

        if action is None:
            action = [0.0, 0.0, 0.0, float(getattr(run, "_last_gripper_cmd", 0.0))]
            if xyz is not None and ep.get("last_xyz") is not None:
                try:
                    prev = ep["last_xyz"]
                    action = [
                        float(xyz[0]) - float(prev[0]),
                        float(xyz[1]) - float(prev[1]),
                        float(xyz[2]) - float(prev[2]),
                        float(getattr(run, "_last_gripper_cmd", 0.0)),
                    ]
                except Exception:
                    pass

        if xyz is not None:
            try:
                ep["last_xyz"] = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
            except Exception:
                pass

        tgt = target or ep.get("target", {})
        rec = {
            "timestamp": round(now, 6),
            "t": round(now - float(ep.get("start_time", now)), 6),
            "episode_id": ep.get("episode_id", ""),
            "frame_index": step_idx,
            "phase": str(phase),
            "selected_arm": arm_use,
            "trainable_phase": bool(_v99_phase_trainable(phase)) if "_v99_phase_trainable" in globals() else False,
            "slow_demo_active": bool(_v99f_slow_demo_active()) if "_v99f_slow_demo_active" in globals() else False,
            "slow_demo_scale": float(_v99f_phase_slow_scale(phase)) if "_v99f_phase_slow_scale" in globals() else 1.0,
            "video_observation": ep.get("video_selected_wrist_rel", ""),
            "video_index": ep.get("video_index_rel", "video_index.json"),
            "action_timestamp": round(now, 6),
            # legacy field equals head, but head path must always contain head_rgb
            "observation_image": head_rel,
            "observation_image_head": head_rel,
            "observation_image_wrist": wrist_rel,
            "observation_state": {
                "arm": arm_use,
                "row": ep.get("row", ""),
                "target": _json_safe(tgt),
                "xyz": _json_safe(xyz),
                "joint_states": _dataset_get_joint_state_compact(robot) if robot is not None else [],
                "gripper_effort": float(getattr(run, "_last_gripper_effort", 0.0)),
                "batch_id": int(getattr(run, "_batch_id", 1)),
                "script_version": SCRIPT_VERSION,
                "head_image_source": ep.get("last_head_image_source", ep.get("last_image_source", "")),
                "wrist_image_source": ep.get("last_wrist_image_source", ""),
            },
            "action": _json_safe(action),
            "extra": _json_safe(extra or {}),
        }
        _dataset_append_jsonl(ep["steps_path"], rec)
        run._dataset_step_count = int(getattr(run, "_dataset_step_count", 0)) + 1
        try:
            if abs(float(action[0])) + abs(float(action[1])) + abs(float(action[2])) > 1e-5:
                run._dataset_action_nonzero_count = int(getattr(run, "_dataset_action_nonzero_count", 0)) + 1
        except Exception:
            pass
    except Exception as e:
        print(f"  [数据集v94] 记录step失败 phase={phase}: {e}")

def _dataset_record_servo_point(phase, robot, arm, cp, target_pos=None, force=False):
    """
    v91：在 smooth_servo_to 的插补循环内部调用。
    不重复抓图，复用最近一次 observation_image；重点记录连续 action。
    """
    if not bool(getattr(run, "_record_demo", False)):
        return
    if not DATASET_TRAJECTORY_RECORD_ENABLE:
        return
    ep = getattr(run, "_dataset_current_episode", None)
    if not ep:
        return
    try:
        now = time.time()
        if (not force) and now - float(ep.get("last_servo_record_time", 0.0)) < float(DATASET_SERVO_RECORD_INTERVAL_SEC):
            return
        last = ep.get("last_xyz")
        if (not force) and last is not None:
            try:
                delta = ((float(cp[0])-float(last[0]))**2 + (float(cp[1])-float(last[1]))**2 + (float(cp[2])-float(last[2]))**2) ** 0.5
                if delta < float(DATASET_SERVO_RECORD_MIN_DELTA_M):
                    return
            except Exception:
                pass
        ep["last_servo_record_time"] = now
        extra = {}
        if DATASET_RECORD_TARGET_POS_IN_SERVO and target_pos is not None:
            extra["servo_target_pos"] = [float(target_pos[0]), float(target_pos[1]), float(target_pos[2])]
        _dataset_record_step(
            phase,
            robot=robot,
            camera=None,
            arm=arm,
            xyz=cp,
            target=ep.get("target", {}),
            action=None,
            extra=extra,
            force=True,
        )
    except Exception as e:
        print(f"  [数据集v91] servo轨迹记录失败: {e}")

def _dataset_finish_episode(result_status="", verify_info=None, success=True, extra=None):
    if not bool(getattr(run, "_record_demo", False)):
        return
    ep = getattr(run, "_dataset_current_episode", None)
    if not ep:
        return
    if "_v99_video_close_episode" in globals():
        _v99_video_close_episode(ep)
    try:
        status = str(result_status or "")
        keep = True
        if bool(getattr(run, "_record_only_success", True)):
            keep = status in set(DATASET_SUCCESS_STATUS_SET)
        verify_img_path = str((verify_info or {}).get("debug_path", "")) if isinstance(verify_info, dict) else ""
        drop_img_path = str(getattr(run, "_last_drop_debug_img", ""))
        evidence_copied = {}
        if DATASET_COPY_VERIFY_DROP_ON_FINISH:
            evidence_copied = _dataset_copy_final_evidence_images(ep, verify_img=verify_img_path, drop_img=drop_img_path)
        result = {
            "episode_id": ep.get("episode_id", ""),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "duration_s": round(time.time() - float(ep.get("start_time", time.time())), 3),
            "steps": int(ep.get("step", 0)),
            "image_count_total": int(getattr(run, "_dataset_image_count", 0)),
            "min_steps_warn": bool(int(ep.get("step", 0)) < int(DATASET_MIN_STEPS_WARN)),
            "result_status": status,
            "success": bool(success),
            "keep_for_training": bool(keep),
            "verify_info": _json_safe(verify_info or {}),
            "verify_img": str((verify_info or {}).get("debug_path", "")) if isinstance(verify_info, dict) else "",
            "drop_debug_img": str(getattr(run, "_last_drop_debug_img", "")),
            "episode_evidence_images": evidence_copied if "evidence_copied" in locals() else {},
            "gripper_effort": float(getattr(run, "_last_gripper_effort", 0.0)),
            "quality_grade": _quality_grade_final(status) if "_quality_grade_final" in globals() else status,
            "extra": _json_safe(extra or {}),
        }
        ep_quality = _dataset_validate_episode(ep, result) if DATASET_VALIDATE_EPISODE_ON_FINISH else {}
        result["episode_quality"] = ep_quality
        _dataset_write_json(ep["result_path"], result)
        if ep_quality:
            _dataset_update_quality_report(ep_quality)
            _dataset_update_sanity_report(ep_quality)
        run._dataset_episode_count = int(getattr(run, "_dataset_episode_count", 0)) + 1
        if keep:
            run._dataset_keep_count = int(getattr(run, "_dataset_keep_count", 0)) + 1
        else:
            run._dataset_drop_count = int(getattr(run, "_dataset_drop_count", 0)) + 1
        _dataset_update_index()
        print(f"  [数据集v90] 结束 episode={ep.get('episode_id')} status={status} steps={ep.get('step')} keep={keep}")
    except Exception as e:
        print(f"  [数据集v90] 结束episode失败: {e}")
    finally:
        run._dataset_current_episode = None


def _dataset_update_index():
    if not bool(getattr(run, "_record_demo", False)):
        return
    try:
        index_path = os.path.join(run._dataset_dir, "dataset_index.json")
        data = {}
        if os.path.exists(index_path):
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}
        data.update({
            "dataset_version": DATASET_VERSION_V99 if "DATASET_VERSION_V99" in globals() else DATASET_VERSION,
            "script_version": SCRIPT_VERSION,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset_dir": run._dataset_dir,
            "episode_count": int(getattr(run, "_dataset_episode_count", 0)),
            "keep_count": int(getattr(run, "_dataset_keep_count", 0)),
            "drop_count": int(getattr(run, "_dataset_drop_count", 0)),
            "feature_names_safe": True,
            "feature_names": ["observation_image", "observation_image_head", "observation_image_wrist", "observation_state", "action"],
            "step_count": int(getattr(run, "_dataset_step_count", 0)),
            "image_count": int(getattr(run, "_dataset_image_count", 0)),
        })
        _dataset_write_json(index_path, data)
    except Exception as e:
        print(f"  [数据集v90] 更新index失败: {e}")


def _dataset_target_dict(conf=None, cx=None, cy=None, depth=None, bx=None, by=None, bz=None, row="", arm=""):
    return {
        "conf": float(conf) if conf is not None else None,
        "cx": int(cx) if cx is not None else None,
        "cy": int(cy) if cy is not None else None,
        "depth": float(depth) if depth is not None else None,
        "base": [float(bx), float(by), float(bz)] if bx is not None and by is not None and bz is not None else None,
        "row": str(row),
        "arm": str(arm),
    }
def run(arm_pref="auto", max_pick=MAX_PICK_DEFAULT, confirm=False, sim=False, clear_all=False, empty_confirm_rounds=CLEAR_EMPTY_CONFIRM_ROUNDS_DEFAULT, auto_extend_clear=AUTO_EXTEND_CLEAR_DEFAULT, show_hand_depth=SHOW_HAND_DEPTH_DEFAULT, record_demo=RECORD_DEMO_DEFAULT, dataset_dir=DATASET_DIR_DEFAULT, record_only_success=DATASET_RECORD_ONLY_SUCCESS_DEFAULT):
    print("=" * 60)
    print("  Minth G2 Industrial Picking Cell任务 v4.13-stable-safe-v90（视频式视觉数据采集版）")
    _run_marker("RUN_START", version=SCRIPT_VERSION)
    print("=" * 60)

    # v68：关键函数运行前自检，避免现场跑到一半才发现辅助函数丢失。
    if "_row_en" not in globals() or not callable(globals().get("_row_en")):
        raise RuntimeError("启动自检失败：_row_en 辅助函数缺失")
    if sim:
        print("  [仿真模式] 当前仅检查脚本流程，不连接机器人")
        return

    base_max_pick = int(max_pick)
    auto_extend_clear = max(0, min(int(auto_extend_clear or 0), int(AUTO_EXTEND_CLEAR_HARD_MAX)))
    if clear_all and auto_extend_clear > 0:
        max_pick = base_max_pick + auto_extend_clear
        print(f"  [清空续抓v85] clear-all启用自动追加抓取：base_max={base_max_pick} auto_extend={auto_extend_clear} effective_max={max_pick}")
    else:
        max_pick = base_max_pick
    run._base_max_pick = base_max_pick
    run._auto_extend_clear_limit = auto_extend_clear
    run._effective_max_pick = int(max_pick)

    # v60：先初始化 Dashboard 运行态，避免心跳线程启动后状态锁/计数器不存在。
    dashboard_runtime_init()
    # v56：先启动 Dashboard 文件/网页，再做自检；即使故障也能在大屏显示。
    dashboard_init_files()
    start_dashboard_http_server()
    start_dashboard_heartbeat()
    if MODEL_SELF_CHECK_ENABLE:
        self_ok, self_messages = startup_self_check()
        if not self_ok:
            voice_say("启动自检失败，请检查模型文件和Dashboard目录。", force=True)
            return

    if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
        print("  GDK初始化失败")
        return

    camera = None
    robot = None
    tf = None

    try:
        cleanup_stale_refill_flags_on_startup()
        robot = agibot_gdk.Robot()
        if STARTUP_READY_STATE_MACHINE_ENABLE:
            print(f"  [启动就绪v80] Robot对象创建后等待 {STARTUP_ROBOT_SETTLE_SEC:.1f}s")
            _startup_dashboard_state("robot_settle", f"Robot对象已创建，等待运动控制DDS {STARTUP_ROBOT_SETTLE_SEC:.1f}s")
            time.sleep(float(STARTUP_ROBOT_SETTLE_SEC))
        else:
            time.sleep(2)

        tf = agibot_gdk.TF()
        time.sleep(1)

        camera = agibot_gdk.Camera()
        time.sleep(3)

        print("  初始化完成")
        if STARTUP_READY_STATE_MACHINE_ENABLE:
            print(f"  [启动就绪v80] GDK/Camera 初始化后等待 {STARTUP_GDK_SETTLE_SEC:.1f}s，让DDS状态先稳定")
            _startup_dashboard_state("gdk_settle", f"GDK初始化完成，等待DDS稳定 {STARTUP_GDK_SETTLE_SEC:.1f}s")
            time.sleep(float(STARTUP_GDK_SETTLE_SEC))

        dashboard_update(state="ready", step="system_ready", flow_step="scan", message="Robot initialized. Waiting for motion control.", safety_mode="AUTO")
        if not CAMERA_WORKER_START_AFTER_MOTION_READY:
            dashboard_publish_multicam(camera, force=True)
            start_dashboard_camera_worker(camera)

        mode = wait_motion_control_ready(robot)
        if mode not in (1, 5):
            print(f"  当前mode={mode}，需要伺服模式(1或5)")
            _startup_dashboard_state("motion_mode_invalid", f"当前mode={mode}，需要伺服模式1或5", level="FAULT", motion_mode=mode)
            return

        print(f"  伺服模式 mode={mode}")
        if CAMERA_WORKER_START_AFTER_MOTION_READY:
            try:
                dashboard_publish_multicam(camera, force=True)
                start_dashboard_camera_worker(camera)
                print("  [启动就绪v80] CameraWorker 已在 MotionControl ready 后启动")
                trace_event("STARTUP", "CameraWorker started after MotionControl ready", level="INFO")
            except Exception as e:
                print(f"  [启动就绪v80] CameraWorker 延后启动失败: {e}")
                alarm_event(f"CameraWorker延后启动失败: {e}", level="WARN", module="STARTUP")

        voice_say("机器人初始化完成，运动控制已就绪，准备进入自动抓取模式。请注意安全。", force=True)

        intr = {"fx": 304.3, "fy": 304.2, "cx": 320.9, "cy": 196.4}

        try:
            i = camera.get_camera_intrinsic(COLOR_CAM)
            intr = {
                "fx": i.intrinsic[0],
                "fy": i.intrinsic[1],
                "cx": i.intrinsic[2],
                "cy": i.intrinsic[3],
            }
            print(
                f"  相机内参: fx={intr['fx']:.1f} fy={intr['fy']:.1f} "
                f"cx={intr['cx']:.1f} cy={intr['cy']:.1f}"
            )
        except Exception:
            print("  使用默认内参")

        os.makedirs(SAVE_DIR, exist_ok=True)

        pick_count = 0
        gcfg = GRASP_CFG

        # v12：失败目标临时跳过，避免死磕中线/低质量目标。
        if not hasattr(run, "_target_fail_counts"):
            run._target_fail_counts = {}
        if not hasattr(run, "_blocked_targets"):
            run._blocked_targets = {}
        run._joint_fail_rounds = 0
        run._body_fail_rounds = 0
        run._joint_control_fail_total = 0
        run._body_control_fail_total = 0
        run._done_targets = []
        run._done_skip_count = 0
        run._done_override_count = 0
        run._lower_done_blocked_count = 0
        run._last_lower_done_blocked_round = -999
        run._success_count = 0
        run._suspected_success_count = 0
        run._fail_count = 0
        run._verified_success_count = 0
        run._verified_with_neighbors_count = 0
        run._probable_success_count = 0
        run._verify_failed_count = 0
        run._verify_unknown_count = 0
        run._clear_empty_rounds = 0
        run._uncertain_clear_rounds = 0
        run._clear_status_last = ""
        run._pending_target = None
        run._pending_target_set_count = 0
        run._pending_target_used_count = 0
        run._artifact_depth_fail_counts = {}
        run._artifact_ignore_count = 0
        run._lower_inventory_artifact_counts = {}
        run._lower_inventory_artifact_ignore_count = 0
        run._upper_posture_checked_this_round = False
        run._refill_safe_enable = REFILL_SAFE_ENABLE_DEFAULT
        run._voice_enable = VOICE_ENABLE_DEFAULT
        run._last_voice_ts = 0.0
        run._refill_pause_count = 0
        run._drop_debug_saved_count = 0
        run._lower_done_regrab_count = 0
        run._lower_done_regrab_round_counts = {}
        run._lower_unknown_streak = 0
        run._inventory_slots = {}
        run._inventory_repeat_warn_count = 0
        run._task_final_state = "RUNNING"
        run._clear_decision_reason = ""
        run._batch_id = 1
        run._refill_state = "AUTO"
        run._refill_event_count = 0
        run._refill_history = []
        run._low_conf_upper_seen = 0
        run._safe_pose_ok = False
        run._safe_pose_detail = {}
        run._inventory_slot_lock_count = 0
        run._ai_trace = []
        run._current_alarm = {}
        run._active_pause_total_s = 0.0
        run._empty_ghost_rounds = 0
        run._slot_locked_pre_grasp_count = 0
        run._main_ghost_blocked_count = 0
        run._ui_seq = 0
        run._last_pick_summary = {}
        run._empty_full_zero_scan_count = 0
        run._final_clear_scan_result = ""
        run._final_clear_scan_error = ""
        run._refill_pause_total_s = 0.0
        run._robot_active_cycle_times = []
        run._refill_request_latched = False
        run._refill_latch_reason = ""
        run._refill_request_id = ""
        run._refill_consumed_request_id = ""
        run._last_refill_batch_change_ts = 0.0
        run._hand_depth_disabled = bool(HAND_DEPTH_DISABLED_BY_DEFAULT and not show_hand_depth)
        run._inventory_slot_filter_count = 0
        run._inventory_slot_hard_block_count = 0
        run._inventory_locked_review_streak = 0
        run._review_gripper_upgrade_count = 0
        run._last_gripper_effort = 0.0
        run._last_drop_debug_img = ""
        run._run_end_marker = False
        run._gdk_released_marker = False
        run._alarm_code_history = []
        run._last_alarm_code = {}
        run._lower_unknown_review_streak = 0
        run._inventory_same_slot_far_allow_count = 0
        run._inventory_soft_lock_bypass_count = 0
        run._report_exported_marker = False
        run._final_clear_scan_total_s = 0.0
        run._motion_cmd_seq = 0
        run._clear_all_mode = bool(clear_all)
        run._record_demo = bool(record_demo)
        run._dataset_dir = str(dataset_dir or DATASET_DIR_DEFAULT)
        run._record_only_success = bool(record_only_success)
        run._dataset_episode_seq = 0
        run._dataset_episode_count = 0
        run._dataset_keep_count = 0
        run._dataset_drop_count = 0
        run._dataset_current_episode = None
        run._last_gripper_cmd = 0.0
        run._dataset_step_count = 0
        run._dataset_image_count = 0
        run._dataset_image_direct_count = 0
        run._dataset_image_fallback_count = 0
        run._dataset_wrist_image_count = 0
        run._dataset_wrist_image_direct_count = 0
        run._dataset_wrist_image_fallback_count = 0
        run._dataset_evidence_image_count = 0
        run._dataset_action_nonzero_count = 0
        run._dataset_active_phase = "idle"
        if run._record_demo:
            _dataset_mkdir(os.path.join(run._dataset_dir, "raw"))
            _dataset_update_index()
            print(f"  [数据集v90] record_demo=True dataset_dir={run._dataset_dir} record_only_success={run._record_only_success}")
        # 清理上次异常遗留的补料标志，避免刚启动就误暂停。
        _remove_flag_file(REFILL_DONE_FILE)
        _remove_flag_file(REFILL_CANCEL_FILE)
        run._dashboard_enable = DASHBOARD_ENABLE_DEFAULT
        run._dashboard_server_started = False
        run._dashboard_last_camera_ts = 0.0
        run._dashboard_last_multicam_ts = 0.0
        # v60：Dashboard运行态已在 dashboard_runtime_init() 初始化；这里不能重置，
        # 否则会让已经启动的心跳/状态缓存丢失。
        dashboard_runtime_init()
        run._dashboard_heartbeat_running = True
        run._dashboard_camera_worker_running = True
        run._cycle_start_ts = None
        run._cycle_times = []

        def mark_bad_target(det, why=""):
            k = _target_key_from_det(det)
            if k is not None:
                cnt = run._target_fail_counts.get(k, 0) + 1
                run._target_fail_counts[k] = cnt
                print(
                    f"    [目标记录] 像素({det.get('cx')},{det.get('cy')}) "
                    f"失败{cnt}次 key={k} {why}"
                )
                if cnt >= MAX_TARGET_FAILS:
                    if bool(getattr(run, "_upper_only_mode", False)):
                        print(f"    [目标保留] key={k} 已失败{cnt}次，但当前是上排清理/最后清空阶段，不临时跳过目标")
                    else:
                        run._blocked_targets[k] = pick_count + 1 + TARGET_SKIP_ROUNDS
                        print(f"    [目标跳过] key={k} 已失败{cnt}次，临时跳过 {TARGET_SKIP_ROUNDS} 轮")

        def filter_bad_targets(dets):
            return [d for d in dets if not _is_target_blocked(d, pick_count + 1)]

        def note_no_trusted_target(reason):
            """v46：clear-all 模式严格清空确认。"""
            if not clear_all:
                return False

            if STRICT_CLEAR_CONFIRM_ENABLE:
                status = global_clear_confirm_scan(robot, camera, tf, intr, pick_count + 1)
                run._clear_status_last = status
                if status == "empty":
                    run._clear_empty_rounds = int(getattr(run, "_clear_empty_rounds", 0)) + 1
                    run._uncertain_clear_rounds = 0
                    print(
                        f"  [清空确认] 严格复查为空: {reason} "
                        f"({run._clear_empty_rounds}/{empty_confirm_rounds})"
                    )
                    if run._clear_empty_rounds >= int(empty_confirm_rounds):
                        if _defer_finish_due_to_refill("clear_confirmed"):
                            return handle_refill_pause_if_needed(robot, force=True)
                        run._task_final_state = "CLEAR_CONFIRMED"
                        run._clear_decision_reason = "连续严格空料确认"
                        print("  [清空确认] 连续严格空料确认，确认清空完成")
                        trace_event("EMPTY", "CLEAR_CONFIRMED：连续全局扫描无可信目标", level="INFO")
                        dashboard_update(state="finished", step="clear_confirmed", flow_step="return", message="CLEAR_CONFIRMED：连续全局扫描无可信目标", safety_mode="FINISHED")
                        move_to_empty_safe_standby(robot)
                        return True
                elif status == "not_empty":
                    print("  [清空确认] 严格复查发现可信目标，清空计数清零")
                    run._clear_empty_rounds = 0
                    run._uncertain_clear_rounds = 0
                else:
                    run._clear_empty_rounds = 0
                    run._uncertain_clear_rounds = int(getattr(run, "_uncertain_clear_rounds", 0)) + 1
                    print(
                        f"  [清空确认] 严格复查状态未知，不能确认清空 "
                        f"uncertain={run._uncertain_clear_rounds}/{MANUAL_CONFIRM_AFTER_UNCERTAIN_ROUNDS}"
                    )
                    if EMPTY_MODE_ENABLE and run._uncertain_clear_rounds >= int(EMPTY_MODE_UNCERTAIN_STOP_ROUNDS):
                        if _defer_finish_due_to_refill("empty_rack_uncertain"):
                            return handle_refill_pause_if_needed(robot, force=True)
                        _set_clear_artifact_or_uncertain("empty_rack_uncertain")
                        print("  [EmptyMode v74] EMPTY_RACK_UNCERTAIN：连续疑似空料但仍有幽灵候选，停止无料循环")
                        _set_empty_mode_state("EMPTY_RACK_UNCERTAIN", run._clear_decision_reason, level="WARN")
                        move_to_empty_safe_standby(robot)
                        return True

                    if run._uncertain_clear_rounds >= MANUAL_CONFIRM_AFTER_UNCERTAIN_ROUNDS:
                        if _defer_finish_due_to_refill("manual_confirm_required"):
                            return handle_refill_pause_if_needed(robot, force=True)
                        run._task_final_state = "MANUAL_CONFIRM_REQUIRED"
                        run._clear_decision_reason = "连续uncertain，疑似目标/已处理区仍可见"
                        print("  [人工确认] 料架仍有疑似目标/已处理区域可见，请人工确认是否清空")
                        dashboard_update(state="paused", step="manual_confirm_required", flow_step="scan", message="MANUAL_CONFIRM_REQUIRED：疑似目标仍可见，请人工确认", safety_mode="MANUAL_CONFIRM")
                        move_to_empty_safe_standby(robot)
                        return True
                return False

            # fallback old behavior
            run._clear_empty_rounds = int(getattr(run, "_clear_empty_rounds", 0)) + 1
            print(
                f"  [清空确认] 本轮无可信目标: {reason} "
                f"({run._clear_empty_rounds}/{empty_confirm_rounds})"
            )
            if run._clear_empty_rounds >= int(empty_confirm_rounds):
                print("  [清空确认] 连续无可信目标，确认清空完成")
                return True
            return False

        def reset_empty_confirm(reason=""):
            if clear_all and int(getattr(run, "_clear_empty_rounds", 0)) > 0:
                print(f"  [清空确认] 发现可信目标，清空计数清零 {reason}")
            run._clear_empty_rounds = 0

        # ══════════ 任务主循环 ══════════
        while pick_count < max_pick:
            run._cycle_start_ts = time.time()
            lower_inventory_takeover = False
            run._upper_posture_checked_this_round = False
            print(f"\n{'='*55}")
            print(f"  第 {pick_count + 1} 轮（已完成 {pick_count} 根）")
            _force_clean_consumed_refill_signal("round_begin")
            _clean_unknown_or_consumed_pause_v89("round_begin")
            if _force_inventory_review_exit_v88("round_begin"):
                break
            if _maybe_lower_review_required_v88("round_begin"):
                break
            run._last_round_idx = int(pick_count + 1)
            if CYCLE_METRICS_RESET_EACH_ROUND:
                robot_active_cycle_s = 0.0
                refill_in_cycle_s = 0.0
            if REFILL_REQUEST_PRIORITY_ENABLE and _is_refill_requested():
                if _precheck_stale_refill_before_safe_move():
                    pass
                else:
                    _latch_refill_request("round_start")
                    if handle_refill_pause_if_needed(robot, force=True):
                        continue
            dashboard_update(
                state="running",
                step="scan",
                flow_step="scan",
                message=f"Starting cycle {pick_count + 1}. Scanning rack.",
                safety_mode="AUTO",
                picked=pick_count,
            )

            # v54：每轮开始前检查补料安全暂停文件。只在动作链路之间暂停，不中途强停。
            if REFILL_PAUSE_CHECK_EACH_ROUND:
                if _is_refill_requested():
                    _latch_refill_request("round_pre_motion_check")
                handle_refill_pause_if_needed(robot, camera)
            dashboard_publish_multicam(camera)

            # 每轮开始先回到抓取准备姿态。虽然放完后也会返回，这里再确认一次，更稳。
            # v4.13 成功版是“顺序回位”，不要双臂同时发 JointControlReq。
            # 同时发在现场出现过 Broken promise / JointControlResponse promise is nullptr。
            print("\n  [0] 回到抓取准备姿态")
            if bool(getattr(run, "_last_return_ok", False)):
                print("    [0] 上一轮已正常回到待机点，跳过重复双臂关节回位，提升工业节拍")
                ok_l0 = ok_l1 = ok_r0 = ok_r1 = True
                run._last_return_ok = False
            else:
                ok_l0 = joint_move(robot, "left",  ZERO_L,    speed=0.42, wait=WAIT_JOINT_RETURN)
                ok_l1 = joint_move(robot, "left",  RETRACT_L, speed=0.38, wait=WAIT_JOINT_RETURN)
                ok_r0 = joint_move(robot, "right", ZERO_R,    speed=0.42, wait=WAIT_JOINT_RETURN)
                ok_r1 = joint_move(robot, "right", RETRACT_R, speed=0.42, wait=WAIT_JOINT_RETURN)

            if not (ok_l0 and ok_l1 and ok_r0 and ok_r1):
                run._joint_fail_rounds = int(getattr(run, "_joint_fail_rounds", 0)) + 1
                print(
                    f"  [运动故障] 至少一侧手臂关节回位失败，连续异常轮次 "
                    f"{run._joint_fail_rounds}/{JOINT_FAIL_ROUND_LIMIT}"
                )
                try:
                    robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                except Exception:
                    pass
                if run._joint_fail_rounds >= JOINT_FAIL_ROUND_LIMIT:
                    print("  [运动故障熔断] JointControl 连续失败，停止任务，请人工复位/重启 motion-control 后再运行")
                    break
                time.sleep(0.7)
                continue
            else:
                run._joint_fail_rounds = 0

            # v22：上排清理模式。
            # 下排未确认清空时：仍先弯腰检测/抓下排。
            # 连续多轮没有有效下排后：直接直腰检测/抓上排，避免每轮弯腰-直腰来回切换。
            upper_only_mode = bool(getattr(run, "_upper_only_mode", False))
            if upper_only_mode:
                print("    [0.5] 上排清理模式：下排已连续多轮无有效目标，本轮直接直腰检测/抓上排")
                ok_body_pick = body_joint_move(
                    robot,
                    UPPER_PICK_BODY_POS,
                    speed=BODY_SPEED_FAST_EMPTY,
                    wait=WAIT_BODY_UPRIGHT,
                    name="上排清理-直腰",
                    retry=2,
                )
                detect_pose_name = "直腰上排清理状态"
            else:
                print("    [0.5] 腰部回到弯腰抓料待机姿态，用于下排检测/抓取")
                ok_body_pick = body_joint_move(
                    robot,
                    PICK_STANDBY_BODY_POS,
                    speed=BODY_SPEED_FAST_EMPTY,
                    wait=WAIT_BODY_STANDBY,
                    name="抓料待机-弯腰",
                    retry=2,
                )
                detect_pose_name = "弯腰状态"

            if not ok_body_pick:
                run._body_fail_rounds = int(getattr(run, "_body_fail_rounds", 0)) + 1
                print(
                    f"  [运动故障] 腰部姿态切换失败，连续异常轮次 "
                    f"{run._body_fail_rounds}/{BODY_FAIL_ROUND_LIMIT}"
                )
                try:
                    robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                except Exception:
                    pass
                if run._body_fail_rounds >= BODY_FAIL_ROUND_LIMIT:
                    print("  [运动故障熔断] 腰部 JointControl 连续失败，停止任务，请人工复位/重启 motion-control 后再运行")
                    break
                time.sleep(1.0)
                continue
            else:
                run._body_fail_rounds = 0

            # ─── [1] 低头检测 / v51 pending目标接管 ───
            pending_target = _pop_pending_target()
            if pending_target is not None:
                try:
                    row_name = pending_target["row_name"]
                    target_det = dict(pending_target["det"])
                    depth = float(pending_target["depth"])
                    bp_rough = list(pending_target["bp"])
                    preselected_arm = pending_target["arm"]
                    target_mode = pending_target.get("mode", "normal")
                    scan_row_name = row_name
                    scan_choice = (target_det, depth, bp_rough, preselected_arm, target_mode, row_name)
                    scan_target_ready = True
                    detections = [target_det]
                    cx, cy = int(target_det["cx"]), int(target_det["cy"])
                    lower_inventory_takeover = (row_name == "下排")

                    print(
                        f"\n  [pending目标接管] 直接使用严格清空复查发现的{row_name}目标: "
                        f"source={pending_target.get('source','')} conf={float(target_det.get('conf',0)):.2f} "
                        f"像素({cx},{cy}) depth={depth:.3f} "
                        f"base=({bp_rough[0]:.3f},{bp_rough[1]:.3f},{bp_rough[2]:.3f}) arm={preselected_arm}"
                    )
                    apply_scan_choice_posture(robot, row_name)
                    if row_name == "下排":
                        run._upper_only_mode = False
                        run._no_lower_streak = 0
                    elif row_name == "上排":
                        run._no_lower_streak = int(getattr(run, "_no_lower_streak", 0)) + 1
                        if ENABLE_UPPER_ONLY_MODE and run._no_lower_streak >= UPPER_ONLY_NO_LOWER_STREAK:
                            run._upper_only_mode = True
                    print("  [pending目标接管] 已切换到目标对应腰部姿态，跳过本轮重新视觉扫描")
                except Exception as e:
                    print(f"  [pending目标接管] 失败，回退到普通扫描: {e}")
                    pending_target = None

            if pending_target is None:
                # ─── [1] 低头检测 ───
                print(f"\n  [1] 低头检测（{detect_pose_name}）")
                robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
                time.sleep(0.75)

                flush_camera_frames(camera, n=3, sleep_s=0.10)

                img = safe_get_latest_image(camera, COLOR_CAM, retries=8, sleep_s=0.25, name="head_color/main")
                bgr = decode_color(img)

                if bgr is None:
                    print("  取图失败，重试")
                    robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                    time.sleep(1.0)
                    continue

                detections = detect_aluminum(bgr)

                scan_choice = None
                scan_target_ready = False
                scan_row_name = None
                if ENABLE_HEAD_MULTI_SCAN and len(detections) <= SCAN_TRIGGER_DET_COUNT:
                    print(f"  [多角度复查] 当前只检测到 {len(detections)} 个候选，触发扫描")
                    scan_choice = scan_head_for_best_target(robot, camera, tf, intr, pick_count + 1, prefer_upper=False)
                    if scan_choice is not None:
                        target_det, depth, bp_rough, preselected_arm, target_mode, scan_row_name = scan_choice
                        cx, cy = target_det["cx"], target_det["cy"]
                        if upper_only_mode and scan_row_name == "下排":
                            print("  [上排清理退出] 初始多角度扫描发现可信下排，本轮直接改抓下排")
                            run._upper_only_mode = False
                            run._no_lower_streak = 0
                            upper_only_mode = False
                        print(
                            f"  [多角度复查] 选中{scan_row_name}目标: conf={target_det['conf']:.2f} "
                            f"像素({cx},{cy}) depth={depth:.3f} "
                            f"base=({bp_rough[0]:.3f},{bp_rough[1]:.3f},{bp_rough[2]:.3f})"
                        )
                        scan_target_ready = True
                save_path = f"{SAVE_DIR}/pick_{pick_count+1}_{int(time.time())}.jpg"
                visualize_detections(bgr, detections, save_path)

                # V4.14：记录当前这批 detections 是在哪个头部角度下拍到的。
                # 后面深度采样和 TF 坐标计算必须保持同一个头部角度，否则像素和 TF 会错位。
                active_detect_head = HEAD_DOWN[:]

                if scan_choice is None and not detections:
                    print("  第一次没检测到，开始多角度复查，避免漏掉最后一根...")

                    detections, bgr_retry, active_head = scan_detect_multi_angle(
                        robot, camera, pick_count, SCAN_HEADS_NORMAL, YOLO_RETRY_CONFIDENCE, "retry"
                    )

                    if detections:
                        active_detect_head = active_head
                    else:
                        print("  普通复查仍未检测到，进入最后两根宽范围低阈值搜索...")
                        detections, bgr_retry, active_head = scan_detect_multi_angle(
                            robot, camera, pick_count, SCAN_HEADS_WIDE, YOLO_LAST_CHANCE_CONFIDENCE, "last_chance"
                        )

                        if detections:
                            active_detect_head = active_head
                        else:
                            robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
                            time.sleep(0.5)
                            print("  宽范围低阈值复查仍然没检测到，才判断货架已空")
                            break

                    print(f"    [复查] 保持检测头部角度用于坐标计算: {active_detect_head}")

                # ─── [2] 选目标（v12：先评分筛选下排；无有效下排才进入上排） ───
                detections_all = list(detections)
                if scan_choice is not None and scan_target_ready:
                    print("  [扫描接管] 已有多角度可信目标，忽略当前画面的临时跳过过滤，直接使用扫描目标")
                    target_det, depth, bp_rough, preselected_arm, target_mode, scan_row_name = scan_choice
                    cx, cy = target_det["cx"], target_det["cy"]
                    detections = [target_det]
                else:
                    detections = filter_bad_targets(detections_all)
                    if not detections:
                        if bool(getattr(run, "_upper_only_mode", False)) and scan_choice is not None and scan_target_ready:
                            print("  [目标保留] 上排清理模式下扫描已找到可信目标，忽略临时跳过列表，继续抓取")
                            detections = [target_det]
                        else:
                            print("  当前可见目标都在临时跳过/已处理列表中，回正头部后重试")
                            if note_no_trusted_target("当前可见目标都被过滤"):
                                break
                            robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                            time.sleep(0.5)
                            continue

                    target_det = detections[0]

                if pick_count > 0 and hasattr(run, "_last_cx"):
                    dx = abs(detections[0]["cx"] - run._last_cx)
                    dy = abs(detections[0]["cy"] - run._last_cy)
                    if dx < 10 and dy < 10 and len(detections) > 1:
                        print("    [目标提示] 首选目标像素接近上轮位置，但上一轮已完成放料；不强制跳目标")

                run._last_cx = target_det["cx"]
                run._last_cy = target_det["cy"]

                print(f"\n  [2] 初选目标: conf={target_det['conf']:.2f} 像素({target_det['cx']},{target_det['cy']})")

                preselected_arm = None
                target_mode = 'normal'
                bp_rough = None
                depth = None

                # v32：即使已经进入上排清理模式，只要当前画面仍有下排像素候选，
                # 就不能继续硬忽略下排；先弯腰确认，发现可信下排则直接接管抓取。
                if upper_only_mode and any(int(d.get("cy", 0)) >= 150 for d in detections):
                    direct_lower_hint = any(int(d.get("cy", 0)) >= UPPER_ONLY_DIRECT_LOWER_CY for d in detections)
                    if direct_lower_hint:
                        print("  [上排清理复查] 当前目标明显在下半区，立即确认下排，不再隔轮等待")
                        run._upper_only_seen_lower_hint = 0
                        lower_status, lower_choice_now = confirm_lower_empty_before_upper_only(
                            robot, camera, tf, intr, pick_count + 1
                        )
                    else:
                        run._upper_only_seen_lower_hint = int(getattr(run, "_upper_only_seen_lower_hint", 0)) + 1
                        if run._upper_only_seen_lower_hint < UPPER_ONLY_RECHECK_LOWER_EVERY:
                            print("  [上排清理复查] 当前直腰画面疑似看到下排，但未达复查间隔，本轮继续上排；下轮再确认")
                            lower_status, lower_choice_now = "empty", None
                        else:
                            run._upper_only_seen_lower_hint = 0
                            print("  [上排清理复查] 当前直腰画面仍看到下排候选，弯腰确认是否应退出上排清理")
                            lower_status, lower_choice_now = confirm_lower_empty_before_upper_only(
                                robot, camera, tf, intr, pick_count + 1
                            )
                    if lower_status == "found":
                        run._upper_only_mode = False
                        run._no_lower_streak = 0
                        upper_only_mode = False
                        target_det, depth, bp_rough, preselected_arm, target_mode = lower_choice_now
                        cx, cy = target_det["cx"], target_det["cy"]
                        detections = [target_det]
                        scan_choice = (target_det, depth, bp_rough, preselected_arm, target_mode, "下排")
                        scan_target_ready = True
                        try:
                            run._blocked_targets.pop(_target_key_from_det(target_det), None)
                        except Exception:
                            pass
                        print(
                            f"  [下排接管] 上排清理中发现可信下排，本轮改抓下排: "
                            f"conf={target_det['conf']:.2f} 像素({cx},{cy})"
                        )
                    elif lower_status == "unknown":
                        run._upper_only_mode = False
                        run._no_lower_streak = 0
                        print("  [上排清理复查] 下排确认结果未知，退出上排清理并重试")
                        robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                        time.sleep(0.5)
                        continue
                    else:
                        print("  [上排清理复查] 已确认无可信下排，继续上排清理")

                # v22：目标选择
                # 1) 扫描找到目标后接管目标/坐标；上排仍先直腰，下排仍弯腰。
                # 2) 上排清理模式下不再尝试下排，直接筛选/扫描上排。
                # 3) 非上排清理模式下仍然下排优先；连续无有效下排后进入上排清理模式。
                if scan_choice is not None and scan_target_ready:
                    target_det, depth, bp_rough, preselected_arm, target_mode, scan_row_name = scan_choice
                    cx, cy = target_det["cx"], target_det["cy"]
                    detections = [target_det]
                    print(
                        f"  [扫描接管] 使用多角度复查选中的{scan_row_name}目标: "
                        f"conf={target_det['conf']:.2f} 像素({cx},{cy}) depth={depth:.3f} "
                        f"base=({bp_rough[0]:.3f},{bp_rough[1]:.3f},{bp_rough[2]:.3f})"
                    )
                    apply_scan_choice_posture(robot, scan_row_name)
                    if scan_row_name == "上排":
                        # v37关键修复：
                        # 上排扫描目标已经锁定并切到直腰姿态后，绝不能再弯腰做下排确认。
                        # 否则会出现“用直腰扫描坐标，在弯腰姿态下抓上排”，导致横向对齐误差30cm。
                        run._no_lower_streak = int(getattr(run, "_no_lower_streak", 0)) + 1
                        if ENABLE_UPPER_ONLY_MODE and run._no_lower_streak >= UPPER_ONLY_NO_LOWER_STREAK:
                            run._upper_only_mode = True
                        print("  [姿态锁定] 本轮已锁定上排目标，跳过下排确认，保持直腰直接抓取")

                elif upper_only_mode:
                    print("  [上排清理模式] 本轮跳过下排筛选，直接筛选上排目标")
                    upper_choice = choose_best_upper_target(detections, camera, tf, intr, pick_count + 1)

                    if upper_choice is None:
                        print("  [上排清理模式] 当前视角没有有效上排，触发更大角度头部复查")
                        # v36：上排清理模式下不能再强制 prefer_upper=True。
                        # 如果扫描发现可信下排，说明现场还没清空，必须退出 upper_only 并改抓下排。
                        scan_choice2 = scan_head_for_best_target(robot, camera, tf, intr, pick_count + 1, prefer_upper=False)

                        if scan_choice2 is None:
                            run._upper_only_no_trust_streak = int(getattr(run, "_upper_only_no_trust_streak", 0)) + 1
                            print(
                                f"  [上排清理模式] 多角度复查仍无可信目标，连续失败 "
                                f"{run._upper_only_no_trust_streak}/{UPPER_ONLY_MAX_NO_TRUST_STREAK}"
                            )
                            if GLOBAL_RECHECK_AFTER_UPPER_FAIL and run._upper_only_no_trust_streak >= UPPER_ONLY_MAX_NO_TRUST_STREAK:
                                print("  [工业状态机] 上排清理连续无可信目标，退出upper_only，下一轮重新做全局复查")
                                run._upper_only_mode = False
                                run._no_lower_streak = 0
                                run._upper_only_no_trust_streak = 0
                            # 本轮只是扫描失败，没有抓取动作；下一轮不需要重复双臂关节回位。
                            run._last_return_ok = True
                            if note_no_trusted_target("上排清理多角度复查无可信目标"):
                                break
                            robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                            time.sleep(0.25)
                            continue

                        run._upper_only_no_trust_streak = 0
                        target_det, depth, bp_rough, preselected_arm, target_mode, scan_row_name = scan_choice2
                        cx, cy = target_det["cx"], target_det["cy"]
                        detections = [target_det]
                        if scan_row_name == "下排":
                            print("  [上排清理退出] 多角度扫描发现可信下排，本轮直接改抓下排")
                            run._upper_only_mode = False
                            run._no_lower_streak = 0
                            upper_only_mode = False
                        else:
                            print("  [上排清理模式] 多角度扫描确认可信上排，继续上排清理")
                        print(
                            f"  [扫描接管] 上排清理复查选中{scan_row_name}目标: "
                            f"conf={target_det['conf']:.2f} 像素({cx},{cy}) depth={depth:.3f}"
                        )
                        apply_scan_choice_posture(robot, scan_row_name)
                    else:
                        target_det, depth, bp_rough, preselected_arm, target_mode = upper_choice
                        cx, cy = target_det["cx"], target_det["cy"]
                        detections = [target_det]
                        print(f"  [上排清理模式] 选{'中线' if target_mode == 'center' else '普通'}上排目标: conf={target_det['conf']:.2f} 像素({cx},{cy})")

                else:
                    lower_choice = choose_best_lower_target(detections, camera, tf, intr, pick_count + 1)
                    if lower_choice is not None:
                        run._no_lower_streak = 0
                        run._upper_only_mode = False
                        target_det, depth, bp_rough, preselected_arm, target_mode = lower_choice
                        cx, cy = target_det["cx"], target_det["cy"]
                        print(f"  [2.5] 选{'中线' if target_mode == 'center' else '普通'}下排目标: conf={target_det['conf']:.2f} 像素({cx},{cy})")
                    else:
                        # v45：如果本轮看到下排但被 done_targets 冷却挡掉，不能算“下排为空”。
                        # 先弯腰确认一次；found 则直接接管，unknown 则重试，不进入上排。
                        lower_done_blocked_this_round = (
                            int(getattr(run, "_last_lower_done_blocked_round", -999)) == int(pick_count + 1)
                        )

                        if lower_done_blocked_this_round and LOWER_DONE_BLOCKED_CONFIRM_ENABLE:
                            print("  [下排优先保护] 下排候选被已处理冷却挡住，不能判空；启动下排复查")
                            run._no_lower_streak = 0
                            lower_confirm_choice = None
                            lower_status, lower_confirm_choice = confirm_lower_empty_before_upper_only(robot, camera, tf, intr, pick_count + 1)
                            if lower_status == "found":
                                run._lower_unknown_streak = 0
                                run._upper_only_mode = False
                                target_det, depth, bp_rough, preselected_arm, target_mode = lower_confirm_choice
                                cx, cy = target_det["cx"], target_det["cy"]
                                detections = [target_det]
                                scan_row_name = None
                                print(
                                    f"  [下排优先保护] 复查发现可信下排，本轮直接抓下排: "
                                    f"conf={target_det['conf']:.2f} 像素({cx},{cy})"
                                )
                            elif lower_status == "empty":
                                run._lower_unknown_streak = 0
                                print("  [下排优先保护] 复查确认下排确实为空，允许进入上排流程")
                                _enter_upper_only_now("下排优先保护复查empty")
                                upper_only_mode = True
                            else:
                                run._lower_unknown_streak = int(getattr(run, "_lower_unknown_streak", 0)) + 1
                                _note_lower_unknown_v88("lower_priority_protection")
                                print(
                                    f"  [下排优先保护] 下排状态未知，本轮不抓上排，回待机后重试 "
                                    f"unknown_streak={run._lower_unknown_streak}/{LOWER_UNKNOWN_STREAK_LIMIT}"
                                )
                                dashboard_update(
                                    state="running",
                                    step="lower_uncertain_v70",
                                    flow_step="scan",
                                    message="LOWER_UNCERTAIN：检测到疑似下排或深度不可信，正在复查，不进入上排",
                                    verify_status="lower_uncertain",
                                    safety_mode="AUTO",
                                )
                                # v88：连续unknown必须有出口，不能无限阻塞上排/抓取。
                                if _maybe_lower_review_required_v88("lower_priority_protection"):
                                    break
                                # v63：连续未知时，下轮允许冷却解锁逻辑优先处理最后一根。
                                run._upper_only_mode = False
                                run._no_lower_streak = 0
                                run._last_return_ok = True
                                try:
                                    robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
                                except Exception:
                                    pass
                                time.sleep(0.25)
                                continue
                        else:
                            run._no_lower_streak = int(getattr(run, "_no_lower_streak", 0)) + 1
                            print(f"  [下排状态] 本轮无有效下排，连续次数={run._no_lower_streak}/{UPPER_ONLY_NO_LOWER_STREAK}")

                            lower_confirm_choice = None
                            lower_status = "not_run"
                            if ENABLE_UPPER_ONLY_MODE and run._no_lower_streak >= UPPER_ONLY_NO_LOWER_STREAK:
                                lower_status, lower_confirm_choice = confirm_lower_empty_before_upper_only(robot, camera, tf, intr, pick_count + 1)
                                if lower_status == "empty":
                                    _enter_upper_only_now("连续无下排后弯腰确认empty")
                                    upper_only_mode = True
                                    print("  [下排状态] 已弯腰确认下排为空，当前轮立即切入上排清理，后续不再每轮先弯腰")
                                elif lower_status == "found":
                                    run._upper_only_mode = False
                                    run._no_lower_streak = 0
                                    target_det, depth, bp_rough, preselected_arm, target_mode = lower_confirm_choice
                                    cx, cy = target_det["cx"], target_det["cy"]
                                    detections = [target_det]
                                    scan_row_name = None
                                    # 如果该目标之前被临时跳过，确认阶段已证明它仍是可信下排，本轮允许重试一次。
                                    try:
                                        run._blocked_targets.pop(_target_key_from_det(target_det), None)
                                    except Exception:
                                        pass
                                    lower_inventory_takeover = True
                                    row_name = "下排"
                                    print(
                                        f"  [下排确认接管] 发现可信下排，本轮直接抓下排: "
                                        f"conf={target_det['conf']:.2f} 像素({cx},{cy})"
                                    )
                                else:
                                    run._upper_only_mode = False
                                    run._no_lower_streak = 0
                                    print("  [下排确认] 结果未知，保守不进入上排流程，本轮回弯腰重试")
                                    robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                                    time.sleep(0.5)
                                    continue

                        if lower_confirm_choice is None:
                            upper_targets = [d for d in detections if d["cy"] < 150]
                            if not upper_targets:
                                print("  没有有效下排，也没有上排候选，回正头部重试")
                                if note_no_trusted_target("没有有效下排，也没有上排候选"):
                                    break
                                robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                                time.sleep(0.5)
                                continue

                            # v47：进入上排前必须做下排库存复查。
                            # 如果复查 found，必须直接接管下排；绝不能再继续上排筛选覆盖目标。
                            if LOWER_INVENTORY_CONFIRM_BEFORE_UPPER and not bool(getattr(run, "_upper_only_mode", False)):
                                inv_status, inv_choice = lower_inventory_scan(
                                    robot, camera, tf, intr, pick_count + 1, reason="before upper flow"
                                )
                                if inv_status == "found":
                                    target_det, depth, bp_rough, preselected_arm, target_mode = inv_choice
                                    cx, cy = target_det["cx"], target_det["cy"]
                                    detections = [target_det]
                                    scan_row_name = None
                                    run._no_lower_streak = 0
                                    row_name = "下排"
                                    lower_inventory_takeover = True
                                    print("  [下排库存复查接管] 进入上排前发现可信下排，本轮改抓下排")
                                elif inv_status == "uncertain":
                                    print("  [下排库存复查] 下排状态未知，本轮不抓上排，回待机重试")
                                    run._no_lower_streak = 0
                                    run._last_return_ok = True
                                    try:
                                        robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
                                    except Exception:
                                        pass
                                    time.sleep(0.25)
                                    continue
                                else:
                                    print("  [下排库存复查] 确认下排为空，允许进入上排流程")
                                    _enter_upper_only_now("进入上排前库存复查empty")
                                    upper_only_mode = True

                            if lower_inventory_takeover:
                                print("  [状态机修复] 下排库存复查已接管，完全跳过上排直腰重检/上排筛选")
                            else:
                                target_det = upper_targets[0]
                                cx, cy = target_det["cx"], target_det["cy"]
                                print(f"\n  [2.5] 未找到有效下排，进入上排流程，先直腰再重新检测")
                                body_joint_move(
                                    robot,
                                    UPPER_PICK_BODY_POS,
                                    speed=BODY_SPEED_FAST_EMPTY,
                                    wait=WAIT_BODY_UPRIGHT,
                                    name="上排-直腰",
                                    retry=2,
                                )

                                time.sleep(0.35)
                                flush_camera_frames(camera, n=2, sleep_s=0.10)
                                img2 = safe_get_latest_image(camera, COLOR_CAM, retries=8, sleep_s=0.25, name="head_color/upper_redetect")
                                bgr2 = decode_color(img2)

                                if bgr2 is None:
                                    print("  [2.5] 直腰后取图失败，跳过本轮")
                                    robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                                    time.sleep(0.5)
                                    continue

                                dets2 = detect_aluminum(bgr2)
                                upper_choice = choose_best_upper_target(dets2, camera, tf, intr, pick_count + 1)

                                if upper_choice is None:
                                    print("  [2.5] 直腰后没有有效上排目标，触发更大角度头部复查")
                                    scan_choice2 = scan_head_for_best_target(robot, camera, tf, intr, pick_count + 1, prefer_upper=True)

                                    if scan_choice2 is None:
                                        print("  [2.5] 多角度复查仍无有效目标，进入全局复查重试，不重复双臂回位")
                                        run._upper_only_mode = False
                                        run._no_lower_streak = 0
                                        run._last_return_ok = True
                                        if note_no_trusted_target("上下排复查后仍无可信目标"):
                                            break
                                        body_joint_move(
                                            robot,
                                            PICK_STANDBY_BODY_POS,
                                            speed=BODY_SPEED_FAST_EMPTY,
                                            wait=WAIT_BODY_STANDBY,
                                            name="回弯腰抓料待机",
                                        )
                                        robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                                        time.sleep(0.25)
                                        continue

                                    target_det, depth, bp_rough, preselected_arm, target_mode, scan_row_name = scan_choice2
                                    cx, cy = target_det["cx"], target_det["cy"]
                                    detections = [target_det]
                                    print(
                                        f"  [扫描接管] 直腰后复查选中{scan_row_name}目标: "
                                        f"conf={target_det['conf']:.2f} 像素({cx},{cy}) depth={depth:.3f}"
                                    )
                                    apply_scan_choice_posture(robot, scan_row_name)
                                else:
                                    target_det, depth, bp_rough, preselected_arm, target_mode = upper_choice
                                    cx, cy = target_det["cx"], target_det["cy"]
                                    detections = [target_det]
                                    print(f"  [2.5] 直腰后选{'中线' if target_mode == 'center' else '普通'}上排目标: conf={target_det['conf']:.2f} 像素({cx},{cy})")

            # ─── [3] 深度采样 + 坐标计算 ───
            # v52：如果前面经过弯腰确认但最终选中上排，先做姿态保险，保证不是弯腰抓上排。
            try:
                _candidate_row_for_posture = scan_row_name if scan_row_name in ("上排", "下排") else None
            except Exception:
                _candidate_row_for_posture = None
            if _candidate_row_for_posture is None:
                try:
                    if bp_rough is not None:
                        _candidate_row_for_posture = "上排" if float(bp_rough[2]) > 1.0 else "下排"
                except Exception:
                    pass
            if _candidate_row_for_posture == "上排":
                if not ensure_upper_grasp_posture(robot, "上排"):
                    print("  [上排姿态保险v52] 直腰确认失败，本轮跳过，避免弯腰抓上排")
                    continue

            if lower_inventory_takeover:
                row_name = "下排"
                print("  [状态机修复] 已锁定下排接管目标，后续强制按下排抓取流程执行")
            if bp_rough is not None and depth is not None:
                print(f"  选用预筛选目标: conf={target_det['conf']:.2f} 像素({cx},{cy}) 深度={depth:.3f}")
            else:
                chosen = choose_target_with_valid_depth(detections, target_det, camera)
                if chosen is None:
                    print("  所有候选目标深度都无效，回正头部后重试")
                    robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                    time.sleep(1.0)
                    continue

                target_det, depth = chosen
                cx, cy = target_det["cx"], target_det["cy"]
                print(f"  选用有效目标: conf={target_det['conf']:.2f} 像素({cx},{cy}) 深度={depth:.3f}")

                bp_rough = compute_base_pos(cx, cy, depth, tf, intr, CALIBRATION_OFFSET_L)

                if bp_rough is None:
                    robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                    continue

            if arm_pref != "auto":
                arm = arm_pref
            elif preselected_arm is not None:
                arm = preselected_arm
            else:
                arm = _assign_arm_with_deadzone(bp_rough[1])
                if arm is None:
                    target_mode = "center"
                    arm = _preferred_arm_for_center(bp_rough[1])
                    print(f"  [中线模式] 目标Y={bp_rough[1]:.3f}，不跳过，优先使用{arm}手")

            hand_cn = "左" if arm == "left" else "右"
            offset = CALIBRATION_OFFSET_L if arm == "left" else CALIBRATION_OFFSET_R

            if bp_rough is not None and depth is not None:
                # v22：锁定预筛选/扫描时已经算好的 base 坐标。
                # 特别是多角度扫描目标，不能在直腰后用同一像素重新算 TF，否则会出现Z/Y大幅漂移。
                bp = bp_rough
                print("  [坐标锁定] 使用预筛选/扫描时计算的 base_link 坐标，不再二次重算")
            else:
                bp = compute_base_pos(cx, cy, depth, tf, intr, offset)

            if bp is None:
                robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                continue

            bx, by, bz = bp
            print(f"  base_link: ({bx:.3f}, {by:.3f}, {bz:.3f})")

            # v75：主循环幽灵目标拦截，禁止最后阶段 enhanced/roi 低置信远点进入抓取。
            # 典型场景：空料时 source=enhanced_full/roi_rack_all，depth>1.0 或 baseX>0.90，强行抓会导致最终推进大误差。
            _tmp_row_name_for_ghost = "上排" if bz > 1.0 else "下排"
            if _is_main_ghost_target(target_det, depth, bp, row_name=_tmp_row_name_for_ghost):
                _handle_main_ghost_target(target_det, depth, bp, row_name=_tmp_row_name_for_ghost, context="pre_safe_range")
                robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                time.sleep(0.3)
                if clear_all and note_no_trusted_target("main ghost target blocked"):
                    if _maybe_inventory_locked_review_stop("main_ghost_target_blocked"):
                        break
                    break
                continue

            if bx > SAFE_X_MAX or bx < SAFE_X_MIN or bz < SAFE_Z_MIN or bz > SAFE_Z_MAX:
                print(f"  坐标不合理，跳过：安全范围 X[{SAFE_X_MIN:.2f},{SAFE_X_MAX:.2f}] Z[{SAFE_Z_MIN:.2f},{SAFE_Z_MAX:.2f}]")
                robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                time.sleep(1.0)
                continue

            if bz > 1.0:
                row_cfg = UPPER_CFG
                row_name = "上排"
            else:
                row_cfg = LOWER_CFG
                row_name = "下排"

            if row_name == "上排":
                if not ensure_upper_grasp_posture(robot, row_name):
                    print("  [上排姿态保险v52] 最终坐标确认为上排，但直腰确认失败，本轮跳过")
                    continue

            # v74：最终抓取前统一库存锁定保护，覆盖多角度扫描接管/上排锁定/普通选择所有路径。
            if FINAL_GUARD_SLOT_LOCK_ENABLE and _inventory_is_slot_locked(row_name, target_det, bp, context="final_pre_grasp_guard"):
                run._slot_locked_pre_grasp_count = int(getattr(run, "_slot_locked_pre_grasp_count", 0)) + 1
                alarm_event(
                    f"SLOT_LOCKED_RECHECK：{row_name}目标所在槽位已处理，本轮跳过抓取",
                    level="WARN",
                    module="INVENTORY",
                )
                robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                time.sleep(0.3)
                continue

            print(f"  {row_name}铝型条 | {hand_cn}手 (Y={by:.3f})")
            dashboard_update(
                state="running",
                step="target_selected",
                flow_step="select",
                message=f"Target selected: {row_name}, {hand_cn} hand.",
                row=_row_en(row_name),
                arm=arm,
                target_pixel=f"({int(target_det.get('cx', -1))},{int(target_det.get('cy', -1))})",
                confidence=round(float(target_det.get("conf", 0.0)), 3),
                depth=round(float(depth), 3),
                base_xyz=[round(float(bx), 3), round(float(by), 3), round(float(bz), 3)],
                safety_mode="AUTO",
            )
            if target_mode == "center":
                print(f"  [中线模式] {row_name}中线目标，优先{hand_cn}手；横向对齐失败会换另一只手试一次")

            robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
            time.sleep(0.5)

            if confirm:
                input(f"  用{hand_cn}手抓{row_name}，坐标({bx:.3f},{by:.3f},{bz:.3f})？回车继续...")

            # ─── [3.5] 上排需要先直腰再抓 ───
            if False:  # 已在[2.5]处理
                print(f"\n  [3.5] 检测到上排铝型条，先直起腰再抓取")
                body_joint_move(
                    robot,
                    UPPER_PICK_BODY_POS,
                    speed=0.22,
                    wait=WAIT_BODY_UPRIGHT,
                    name="上排-直腰"
                )

            # ─── [4] 抓取 ───
            dashboard_update(
                state="running",
                step="grasping",
                flow_step="grasp",
                message=f"Executing grasp with {hand_cn} hand.",
                row=_row_en(row_name),
                arm=arm,
                safety_mode="AUTO",
            )
            if bool(getattr(run, "_record_demo", False)):
                _dataset_start_episode(
                    row_name=row_name,
                    arm=arm,
                    target=_dataset_target_dict(
                        conf=target_det.get("conf", 0.0),
                        cx=target_det.get("cx", -1),
                        cy=target_det.get("cy", -1),
                        depth=depth,
                        bx=bx, by=by, bz=bz,
                        row=row_name,
                        arm=arm,
                    ),
                    mode=target_mode,
                )
                _dataset_record_step("target_selected", robot=robot, camera=camera, arm=arm, xyz=[bx, by, bz], force=True)

            print(f"\n  [4] {hand_cn}手抓取{row_name}铝型条")

            gq = row_cfg["grasp_quat_l"] if arm == "left" else row_cfg["grasp_quat_r"]
            grasp_z = bz + gcfg["z_offset"]

            if arm == "left":
                left_z_down = left_grasp_z_down_comp_for_row(bz)
                grasp_z -= left_z_down
                print(f"    左手抓取Z额外下移{left_z_down*100:.1f}cm")

            if arm == "right":
                if is_right_lower_corner_mode(row_name, arm, by):
                    right_z_down = RIGHT_LOWER_CORNER_Z_DOWN_COMP
                    print(f"    [右下角保守] 右手下排极限目标，Z下移改为{right_z_down*100:.1f}cm")
                else:
                    right_z_down = right_grasp_z_down_comp_for_row(bz)
                    print(f"    右手Z额外下移{right_z_down*100:.1f}cm")
                grasp_z -= right_z_down

            ee = EE_L if arm == "left" else EE_R

            def _upper_left_y_comp_for_target(raw_y):
                # v75：上排左手抓最左侧目标时，原来向内拉5cm太靠里；
                # 当目标Y较大（更靠左/外侧）时，只向内拉3cm，相当于往外回2cm。
                if raw_y > UPPER_LEFT_FAR_LEFT_Y_THRESHOLD:
                    return -float(UPPER_LEFT_FAR_LEFT_Y_INNER_COMP), "最左侧外移2cm：右移3.0cm"
                return -float(UPPER_LEFT_NORMAL_Y_INNER_COMP), "标准右移5.0cm"

            def _cmd_y(raw_y):
                if row_name == "上排" and arm == "left":
                    comp, _ = _upper_left_y_comp_for_target(raw_y)
                    return raw_y + comp
                return raw_y

            cmd_by = _cmd_y(by)
            if row_name == "上排" and arm == "left":
                _comp_y, _comp_note = _upper_left_y_comp_for_target(by)
                print(f"    [上排左手Y补偿v75] 目标Y {by:.3f} -> 指令Y {cmd_by:.3f}（{_comp_note}）")

            gripper_ctrl(robot, arm, 0.0)
            time.sleep(0.3)

            dashboard_update(state="running", step="aligning", flow_step="grasp", message="横向对齐中：机械臂移动到抓取侧向位置", safety_mode="AUTO")
            run._dataset_active_phase = "align"
            _dataset_record_step("align_start", robot=robot, camera=camera, arm=arm, force=True)
            print("    [1] 横向对齐...")
            cur_pos, _ = read_ee(tf, ee)

            # 保持 v4.13 成功版路径：横向对齐只改 Y/Z，X 沿用当前手位置。
            # 之前安全X强行改到 0.48~0.58，在现场反而可能让 IK 从不合适姿态开始。
            err = smooth_servo_auto(robot, tf, [cur_pos[0], cmd_by, grasp_z], gq, arm, carrying=False, fallback_dur=DUR_ALIGN_SERVO, max_dur=DUR_ALIGN_SERVO)

            # 下排横向对齐仍按 8cm 严格保护；
            # 上排第一段只改 Y/Z，目标高度高，实际经常先到 10~13cm 误差，
            # 后面的慢速接近/精确推进会继续收敛。这里不能太早中止，否则会像第5轮一样反复卡住。
            if target_mode == "center":
                align_limit = CENTER_UPPER_ALIGN_ERR_LIMIT_CM if row_name == "上排" else CENTER_ALIGN_ERR_LIMIT_CM
            else:
                align_limit = MAX_UPPER_ALIGN_ERR_CM if row_name == "上排" else MAX_ALIGN_ERR_CM

            if _servo_failed(err, align_limit):
                if target_mode == "center" and CENTER_RETRY_OTHER_ARM:
                    first_arm = arm
                    retry_arm = _other_arm(first_arm)
                    print(
                        f"    [中线模式] {first_arm}手横向对齐误差 {_fmt_cm(err)} > {align_limit:.1f}cm，"
                        f"换{retry_arm}手再试一次"
                    )

                    try:
                        gripper_ctrl(robot, first_arm, 0.0)
                        joint_move(
                            robot,
                            first_arm,
                            RETRACT_L if first_arm == "left" else RETRACT_R,
                            speed=0.30,
                            wait=WAIT_JOINT_RETURN,
                            retry=1,
                        )
                    except Exception as e:
                        print(f"    [中线模式] {first_arm}手回退异常: {e}")

                    arm = retry_arm
                    hand_cn = "左" if arm == "left" else "右"
                    offset = CALIBRATION_OFFSET_L if arm == "left" else CALIBRATION_OFFSET_R

                    # v23：中线换手时必须继续使用锁定目标坐标。
                    # 不能用原像素重新 compute_base_pos，否则头部/腰部变了以后 Z/Y 会飞掉。
                    bp_retry = [bx, by, bz]

                    if bz > 1.0:
                        row_cfg = UPPER_CFG
                        row_name = "上排"
                    else:
                        row_cfg = LOWER_CFG
                        row_name = "下排"

                    gcfg = GRASP_CFG
                    gq = row_cfg["grasp_quat_l"] if arm == "left" else row_cfg["grasp_quat_r"]
                    grasp_z = bz + gcfg["z_offset"]

                    if arm == "left":
                        left_z_down = left_grasp_z_down_comp_for_row(bz)
                        grasp_z -= left_z_down
                        print(f"    左手抓取Z额外下移{left_z_down*100:.1f}cm")

                    if arm == "right":
                        if is_right_lower_corner_mode(row_name, arm, by):
                            right_z_down = RIGHT_LOWER_CORNER_Z_DOWN_COMP
                            print(f"    [右下角保守] 右手下排极限目标，Z下移改为{right_z_down*100:.1f}cm")
                        else:
                            right_z_down = right_grasp_z_down_comp_for_row(bz)
                            print(f"    右手Z额外下移{right_z_down*100:.1f}cm")
                        grasp_z -= right_z_down

                    ee = EE_L if arm == "left" else EE_R
                    cmd_by = _cmd_y(by)

                    print(f"    [中线模式] 换{hand_cn}手后使用锁定base坐标横向对齐，base=({bx:.3f},{by:.3f},{bz:.3f})")
                    gripper_ctrl(robot, arm, 0.0)
                    time.sleep(0.2)
                    cur_pos, _ = read_ee(tf, ee)
                    err = smooth_servo_to(robot, tf, [cur_pos[0], cmd_by, grasp_z], gq, arm, dur=1.8)

                    retry_align_limit = CENTER_UPPER_ALIGN_ERR_LIMIT_CM if row_name == "上排" else CENTER_ALIGN_ERR_LIMIT_CM
                    if _servo_failed(err, retry_align_limit):
                        mark_bad_target(target_det, "中线目标左右手横向对齐均失败")
                        msg = f"中线目标左右手横向对齐均失败，最后误差 {_fmt_cm(err)} > {retry_align_limit:.1f}cm"
                        if CENTER_FAIL_STOP:
                            raise RuntimeError(msg)
                        abort_pick_and_return_ready(robot, tf, arm, msg)
                        continue

                    print(f"    [中线模式] 换{hand_cn}手横向对齐成功，继续抓取")
                else:
                    mark_bad_target(target_det, "横向对齐失败")
                    abort_pick_and_return_ready(robot, tf, arm, f"横向对齐误差过大 {_fmt_cm(err)} > {align_limit:.1f}cm")
                    continue
            elif row_name == "上排" and err is not None and err > MAX_ALIGN_ERR_CM:
                print(f"    [上排容差] 横向对齐误差 {_fmt_cm(err)}，允许继续慢速接近")

            if bool(getattr(run, "_upper_only_mode", False)):
                print("    [1.5] 上排清理模式，跳过提前视觉纠偏，避免最后阶段假深度扰动")
                refined = None
            elif scan_row_name is not None:
                print("    [1.5] 扫描锁定目标，跳过提前视觉纠偏，避免边缘目标被误纠偏")
                refined = None
            else:
                print("    [1.5] 提前二次视觉纠偏（手臂还在后方，避免遮挡）...")
                robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
                time.sleep(0.6)

                refined = refine_target_by_vision(camera, tf, intr, offset, [bx, by, bz])

            robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
            time.sleep(0.2)

            if refined is not None:
                bp2, depth2, det2 = refined
                dx = bp2[0] - bx
                dy = bp2[1] - by
                dz = bp2[2] - bz

                if abs(dx) < 0.10 and abs(dy) < 0.10 and abs(dz) < 0.10:
                    bx, by, bz = bp2
                    depth = depth2

                    if bz > 1.0:
                        row_cfg = UPPER_CFG
                        row_name = "上排"
                    else:
                        row_cfg = LOWER_CFG
                        row_name = "下排"

                    gq = row_cfg["grasp_quat_l"] if arm == "left" else row_cfg["grasp_quat_r"]
                    grasp_z = bz + gcfg["z_offset"]

                    if arm == "right":
                        right_z_down = right_grasp_z_down_comp_for_row(bz)
                        grasp_z -= right_z_down
                        print(f"    右手Z额外下移{right_z_down*100:.1f}cm")

                    cmd_by = _cmd_y(by)
                    print(f"    [提前纠偏] 已更新抓取点: ({bx:.3f},{by:.3f},{bz:.3f})")
                    if row_name == "上排" and arm == "left":
                        _comp_y, _comp_note = _upper_left_y_comp_for_target(by)
                        print(f"    [上排左手Y补偿v75] 纠偏后目标Y {by:.3f} -> 指令Y {cmd_by:.3f}（{_comp_note}）")
                    print(
                        f"    [提前纠偏] ΔX={dx*100:.1f}cm "
                        f"ΔY={dy*100:.1f}cm ΔZ={dz*100:.1f}cm，抓取Z={grasp_z:.3f}"
                    )
                else:
                    print(
                        f"    [提前纠偏] 新旧差距过大，疑似跳目标，沿用旧坐标: "
                        f"ΔX={dx*100:.1f}cm ΔY={dy*100:.1f}cm ΔZ={dz*100:.1f}cm"
                    )
            else:
                if bool(getattr(run, "_upper_only_mode", False)) or scan_row_name is not None:
                    print("    [提前纠偏] 已主动跳过，继续使用锁定/首次坐标")
                else:
                    print("    [提前纠偏] 没有拿到可靠新坐标，沿用第一次视觉坐标")

            dashboard_update(state="running", step="approaching", flow_step="grasp", message="慢速接近目标：执行安全接近轨迹", safety_mode="AUTO")
            run._dataset_active_phase = "approach"
            _dataset_record_step("approach_start", robot=robot, camera=camera, arm=arm, force=True)
            print("    [2] 慢速接近...")
            cmd_by = _cmd_y(by)
            err = smooth_servo_auto(robot, tf, [bx + gcfg["approach_back"], cmd_by, grasp_z], gq, arm, carrying=False, fallback_dur=DUR_APPROACH_SERVO, max_dur=DUR_APPROACH_SERVO)
            if _servo_failed(err, MAX_APPROACH_ERR_CM):
                mark_bad_target(target_det, "慢速接近失败")
                abort_pick_and_return_ready(robot, tf, arm, f"慢速接近误差过大 {_fmt_cm(err)} > {MAX_APPROACH_ERR_CM:.1f}cm")
                continue

            print("    [2.5] 跳过接近后的二次视觉修正，避免手臂遮挡相机")

            if confirm:
                input("    夹爪在铝型条侧面？回车推进...")

            dashboard_update(state="running", step="precise_push", flow_step="grasp", message="精确推进：进入最终夹取位置", safety_mode="AUTO")
            run._dataset_active_phase = "fine_push"
            _dataset_record_step("fine_push_start", robot=robot, camera=camera, arm=arm, force=True)
            print("    [3] 精确推进...")
            if bz > 1.0:
                target_by = _cmd_y(by) + (-0.015 if arm == "right" else 0.0)
                upper_x_extra = -0.02
            else:
                target_by = by + (gcfg["y_offset_r"] if arm == "right" else 0.0)
                upper_x_extra = 0.0

            x_comp = gcfg["x_offset"] + max(0.0, (0.80 - depth) * 1.0) + upper_x_extra

            if arm == "right":
                x_comp += 0.025
                print("    右手X额外前伸2.5cm")
            
                if bz > 1.0:
                    x_comp += UPPER_RIGHT_X_EXTRA_COMP
                    print(f"    上排右手X额外再前伸{UPPER_RIGHT_X_EXTRA_COMP*100:.1f}cm")

            if bz > 1.0 and arm == "left":
                x_comp += UPPER_LEFT_X_EXTRA_COMP
                print(f"    上排左手X额外前伸{UPPER_LEFT_X_EXTRA_COMP*100:.1f}cm")

            if bz > 1.0 and arm == "right":
                before_x_comp = x_comp
                x_comp = _clamp(x_comp, UPPER_RIGHT_X_COMP_MIN, UPPER_RIGHT_X_COMP_MAX)
                if abs(x_comp - before_x_comp) > 1e-6:
                    print(f"    [X补偿限幅] 上排右手X补偿 {before_x_comp:.3f} -> {x_comp:.3f}")

            if bz > 1.0 and arm == "left":
                before_x_comp = x_comp
                x_comp = _clamp(x_comp, UPPER_LEFT_X_COMP_MIN, UPPER_LEFT_X_COMP_MAX)
                if abs(x_comp - before_x_comp) > 1e-6:
                    print(f"    [X补偿限幅] 上排左手X补偿 {before_x_comp:.3f} -> {x_comp:.3f}")

            if bz <= 1.0:
                before_x_comp = x_comp
                if arm == "right":
                    if is_right_lower_corner_mode(row_name, arm, by):
                        x_comp = RIGHT_LOWER_CORNER_X_COMP
                        print(f"    [右下角保守] 下排右手X补偿固定为{x_comp:.3f}，不强追极限前伸")
                    else:
                        x_comp = _clamp(x_comp, LOWER_RIGHT_X_COMP_MIN, LOWER_X_COMP_MAX)
                        if abs(x_comp - before_x_comp) > 1e-6:
                            print(f"    [X补偿限幅] 下排右手X补偿 {before_x_comp:.3f} -> {x_comp:.3f}")
                else:
                    x_comp = _clamp(x_comp, LOWER_X_COMP_MIN, LOWER_X_COMP_MAX)
                    if abs(x_comp - before_x_comp) > 1e-6:
                        print(f"    [X补偿限幅] 下排X补偿 {before_x_comp:.3f} -> {x_comp:.3f}")

            print(f"    深度={depth:.3f} X补偿={x_comp:.3f}")

            err = smooth_servo_auto(robot, tf, [bx + x_comp, target_by, grasp_z], gq, arm, carrying=False, fallback_dur=DUR_FINAL_SERVO, max_dur=DUR_FINAL_SERVO)
            if is_right_lower_corner_mode(row_name, arm, by):
                final_err_limit = RIGHT_LOWER_CORNER_FINAL_ERR_CM
            elif row_name == "下排" and arm == "right" and target_mode == "center":
                final_err_limit = LOWER_CENTER_RIGHT_FINAL_ERR_CM
                print(f"    [下排中线右手] 精确推进容差使用 {final_err_limit:.1f}cm")
            else:
                final_err_limit = MAX_FINAL_ERR_CM
            if _servo_failed(err, final_err_limit):
                mark_bad_target(target_det, "精确推进失败")
                abort_pick_and_return_ready(robot, tf, arm, f"精确推进误差过大 {_fmt_cm(err)} > {final_err_limit:.1f}cm")
                continue
            elif is_right_lower_corner_mode(row_name, arm, by):
                print(f"    [右下角保守] 精确推进误差 {_fmt_cm(err)} <= {final_err_limit:.1f}cm，允许在可达点闭爪尝试")

            if bz > 1.0 and ENABLE_UPPER_PRE_GRIP_MICRO_PUSH and (err is not None) and err <= UPPER_PRE_GRIP_MICRO_PUSH_MAX_ERR_CM:
                try:
                    print(f"    [闭爪前微推进] 上排目标慢速前推{UPPER_PRE_GRIP_MICRO_PUSH*100:.1f}cm，帮助夹爪包住")
                    cur_micro, _ = read_ee(tf, ee)
                    micro_err = smooth_servo_to(
                        robot,
                        tf,
                        [cur_micro[0] + UPPER_PRE_GRIP_MICRO_PUSH, cur_micro[1], cur_micro[2]],
                        gq,
                        arm,
                        dur=UPPER_PRE_GRIP_MICRO_PUSH_DUR,
                    )
                    print(f"    [闭爪前微推进] 完成，误差={_fmt_cm(micro_err)}")
                except Exception as e:
                    print(f"    [闭爪前微推进] 异常，跳过微推进继续闭爪: {e}")
            elif bz > 1.0:
                print("    [闭爪前微推进] 精确推进误差偏大，跳过微推进，避免顶料")

            if confirm:
                ans = input("    夹爪包住了？回车/y 闭合；输入 n 本轮放弃：").strip().lower()
                if ans in ["n", "no"]:
                    mark_bad_target(target_det, "人工确认未包住")
                    abort_pick_and_return_ready(robot, tf, arm, "人工确认夹爪没有包住，本轮放弃")
                    continue

            dashboard_update(state="running", step="gripper_close", flow_step="grasp", message="夹爪闭合：夹取铝型条", safety_mode="AUTO")
            _dataset_record_step("grasp_start", robot=robot, camera=camera, arm=arm, force=True)
            print("    [4] 闭合夹爪...")
            gripper_ctrl(robot, arm, gcfg["grip_force"])
            time.sleep(gcfg["grip_wait"])
            try:
                es = robot.get_end_state()
                key = "left_end_state" if arm == "left" else "right_end_state"
                end_states = es.get(key, {}).get("end_states", [])
                if end_states:
                    e0 = end_states[0]
                    try:
                        run._last_gripper_effort = float(e0.get('effort', 0.0) or 0.0)
                    except Exception:
                        pass
                    # gripper_effort_capture_v88
                    print(
                        f"    [夹爪状态] position={e0.get('position', None)} "
                        f"effort={e0.get('effort', None)} err={e0.get('err_code', None)}"
                    )
            except Exception as e:
                print(f"    [夹爪状态] 读取失败，不阻断流程: {e}")

            dashboard_update(state="running", step="lift", flow_step="grasp", message="严格直线上抬：避免碰撞料架", safety_mode="AUTO")
            run._dataset_active_phase = "lift"
            _dataset_record_step("lift_start", robot=robot, camera=camera, arm=arm, force=True)
            print("    [5] 严格直线上抬...")
            lift_h = gcfg["lift_height"]

            if arm == "left":
                lift_h = max(0.02, lift_h - 0.02)
                print("    左手上抬高度减少2cm")

            lift_real = vertical_lift_locked(robot, tf, arm, lift_h, dur=3.0)
            if lift_real is None or lift_real < MIN_LIFT_REAL_CM:
                mark_bad_target(target_det, "严格上抬失败")
                abort_pick_and_return_ready(robot, tf, arm, f"严格上抬失败，实际上抬 {_fmt_cm(lift_real)} < {MIN_LIFT_REAL_CM:.1f}cm")
                continue

            dashboard_update(state="running", step="retract", flow_step="grasp", message="抓取后缩回：准备转腰放箱", safety_mode="AUTO")
            run._dataset_active_phase = "retreat"
            _dataset_record_step("retreat_start", robot=robot, camera=camera, arm=arm, force=True)
            print("    [6] 向后缩回...")
            cur_pos2, _ = read_ee(tf, ee)
            err = smooth_servo_auto(
                robot,
                tf,
                [cur_pos2[0] - gcfg["retract_back"], cur_pos2[1], cur_pos2[2]],
                gq,
                arm,
                carrying=True,
                fallback_dur=DUR_RETRACT_SERVO,
                max_dur=DUR_RETRACT_SERVO,
            )
            if _servo_failed(err, MAX_RETRACT_ERR_CM):
                mark_bad_target(target_det, "向后缩回失败")
                abort_pick_and_return_ready(robot, tf, arm, f"向后缩回误差过大 {_fmt_cm(err)} > {MAX_RETRACT_ERR_CM:.1f}cm")
                continue

            result_status = "success"
            verify_info = {}

            # v48：抓后验证统一升级为“原目标是否仍在”。
            # 对下排也启用，但不再因为旁边料靠近而误判；只有同 bbox 高重合才判 verify_failed。
            verify_enabled = POST_VERIFY_ENABLE and (
                (row_name == "下排" and POST_VERIFY_LOWER_ENABLE)
                or (row_name == "上排" and POST_VERIFY_UPPER_ENABLE)
            )

            if verify_enabled:
                verify_status, verify_info = verify_target_removed_precise(
                    camera, target_det, row_name, target_depth=depth, pick_id=pick_count + 1, arm=arm
                )
            else:
                verify_status, verify_info = "unknown", {"reason": "verify_disabled"}

            if verify_status == "verify_failed":
                mark_bad_target(target_det, "抓后验证v48：同一目标仍在")
                print("  [视觉验证] 原目标疑似仍在，但已闭爪上抬/后缩，禁止原地松爪")
                release_ok = safe_release_to_box_after_verify_fail(
                    robot,
                    tf,
                    arm,
                    row_name,
                    reason="抓后验证v48失败：同一目标仍在原位置附近",
                )
                run._verify_failed_count = int(getattr(run, "_verify_failed_count", 0)) + 1
                run._fail_count = int(getattr(run, "_fail_count", 0)) + 1
                # 不计数：下一轮继续抓该区域/同一目标
                continue

            if verify_status == "verified_success":
                result_status = "verified_success"
                run._verified_success_count = int(getattr(run, "_verified_success_count", 0)) + 1
            elif verify_status == "verified_success_with_neighbors":
                result_status = "verified_success_with_neighbors"
                run._verified_with_neighbors_count = int(getattr(run, "_verified_with_neighbors_count", 0)) + 1
            elif verify_status == "probable_success":
                result_status = "probable_success"
                run._probable_success_count = int(getattr(run, "_probable_success_count", 0)) + 1
            else:
                run._verify_unknown_count = int(getattr(run, "_verify_unknown_count", 0)) + 1
                if POST_VERIFY_UNKNOWN_COUNTS_AS_PROBABLE:
                    result_status = "probable_success"
                    print("  [视觉验证] 状态 unknown，按 probable_success 计数，但不作为强清空证据")
                    run._probable_success_count = int(getattr(run, "_probable_success_count", 0)) + 1
                else:
                    result_status = "unknown"

            trace_event(
                "VERIFY",
                f"status={result_status} reason={verify_info.get('reason', '')}",
                level="WARN" if result_status == "probable_success" else "INFO",
                status=result_status,
                iou=float(verify_info.get("same_iou", 0.0)),
                dist=verify_info.get("same_center_dist"),
            )

            dashboard_update(
                state="running",
                step="verification",
                flow_step="verify",
                message=f"Pick verification result: {result_status}",
                row=_row_en(row_name),
                arm=arm,
                verify_status=result_status,
                verify_iou=round(float(verify_info.get("same_iou", 0.0)), 3),
                verify_dist=verify_info.get("same_center_dist"),
                verify_reason=verify_info.get("reason", ""),
                verify_image="latest_verify.jpg",
                safety_mode="AUTO",
            )
            place_in_box_v4(robot, tf, arm, row_name=row_name, confirm=confirm, camera=camera, pick_id=pick_count + 1)

            # ─── [6.5] 如果是上排，放箱返回后腰部已在待机位，无需额外操作 ───
            # （place_in_box_v4 / safe_release 内部的 return_from_box_to_pick_ready 已处理腰部归位）

            # ─── [7] 完成本轮 ───
            try:
                run._target_fail_counts.pop(_target_key_from_det(target_det), None)
            except Exception:
                pass
            pick_count += 1
            reset_empty_confirm("完成一次抓取")
            if result_status in ("success", "verified_success", "verified_success_with_neighbors", "probable_success"):
                run._success_count = int(getattr(run, "_success_count", 0)) + 1
            elif result_status == "suspected_success":
                run._suspected_success_count = int(getattr(run, "_suspected_success_count", 0)) + 1
            else:
                run._fail_count = int(getattr(run, "_fail_count", 0)) + 1

            _mark_done_target(target_det, [bx, by, bz], pick_count + 1, result_status)
            inventory_slot = _inventory_update_on_pick(row_name, target_det, [bx, by, bz], result_status, pick_count)
            run._last_inventory_slot = inventory_slot
            trace_event("INVENTORY", f"slot={inventory_slot} updated status={result_status}", level="INFO", slot=inventory_slot, status=result_status, batch=int(getattr(run, "_batch_id", 1)))

            cycle_s = None
            try:
                cycle_s = time.time() - float(getattr(run, "_cycle_start_ts", time.time()))
                run._cycle_times.append(cycle_s)
            except Exception:
                pass

            if "refill_in_cycle_s" not in locals():
                refill_in_cycle_s = 0.0
            if "robot_active_cycle_s" not in locals() or float(robot_active_cycle_s) <= 0.0 or (cycle_s is not None and float(robot_active_cycle_s) > float(cycle_s)):
                robot_active_cycle_s = max(0.0, float(cycle_s or 0.0) - float(refill_in_cycle_s or 0.0))
            try:
                if CYCLE_METRICS_SPLIT_ENABLE:
                    run._robot_active_cycle_times.append(float(robot_active_cycle_s))
            except Exception:
                pass

            try:
                print(
                    f"[SUMMARY] pick={pick_count} row={row_name} arm={arm} status={result_status} "
                    f"conf={float(target_det.get('conf', 0.0)):.2f} "
                    f"pixel=({int(target_det.get('cx', -1))},{int(target_det.get('cy', -1))}) "
                    f"depth={float(depth):.3f} base=({bx:.3f},{by:.3f},{bz:.3f}) "
                    f"mode={target_mode} verify_iou={float(verify_info.get('same_iou', 0.0)):.2f} "
                    f"verify_dist={verify_info.get('same_center_dist')} "
                    f"verify_reason={verify_info.get('reason', '')} "
                    f"verify_img={verify_info.get('debug_path', '')} "
                    f"cycle_s={cycle_s:.2f} robot_active_s={robot_active_cycle_s:.2f} refill_pause_in_cycle_s={refill_in_cycle_s:.2f} inventory_slot={inventory_slot} batch={getattr(run, '_batch_id', 1)} quality_grade={_quality_grade_final(_maybe_upgrade_review_with_gripper(result_status, context='summary'))} gripper_effort={getattr(run, '_last_gripper_effort', 0.0)} drop_debug_img={getattr(run, '_last_drop_debug_img', '')} v99f_slow_demo_video=1" if cycle_s is not None else
                    f"[SUMMARY] pick={pick_count} row={row_name} arm={arm} status={result_status} "
                    f"conf={float(target_det.get('conf', 0.0)):.2f} "
                    f"pixel=({int(target_det.get('cx', -1))},{int(target_det.get('cy', -1))}) "
                    f"depth={float(depth):.3f} base=({bx:.3f},{by:.3f},{bz:.3f}) mode={target_mode}"
                )
            except Exception:
                pass
            try:
                _dataset_record_step("result", robot=robot, camera=camera, arm=arm, xyz=[bx, by, bz], force=True)
                _dataset_finish_episode(
                    result_status=result_status,
                    verify_info=verify_info if "verify_info" in locals() else {},
                    success=(str(result_status) not in ("verify_failed", "motion_failed")),
                    extra={
                        "pick": pick_count,
                        "row": row_name,
                        "arm": arm,
                        "inventory_slot": inventory_slot,
                        "target_mode": target_mode,
                    },
                )
            except Exception as e:
                print(f"  [数据集v90] finish episode hook failed: {e}")

            trace_event(
                "RESULT",
                f"pick={pick_count} row={row_name} arm={arm} status={result_status}",
                level="WARN" if result_status == "probable_success" else "INFO",
                pick=pick_count,
                row=row_name,
                arm=arm,
                status=result_status,
                slot=inventory_slot,
            )

            try:
                run._last_pick_summary = {
                    "pick": int(pick_count),
                    "row": str(row_name),
                    "arm": str(arm),
                    "status": str(result_status),
                    "slot": str(inventory_slot),
                    "cycle_s": round(float(cycle_s), 2),
                    "robot_active_cycle_s": round(float(robot_active_cycle_s), 2),
                    "refill_pause_in_cycle_s": round(float(refill_in_cycle_s), 2),
                    "conf": round(float(target_det.get("conf", 0.0)), 3),
                    "depth": round(float(depth), 3),
                    "verify_img": str(verify_info.get("debug_path", "")),
                    "quality_grade": _quality_grade_final(_maybe_upgrade_review_with_gripper(result_status, context="last_pick")),
                    "quality_raw_status": str(result_status),
                    "gripper_effort": round(float(getattr(run, "_last_gripper_effort", 0.0)), 3),
                    "drop_debug_img": str(getattr(run, "_last_drop_debug_img", "")),
                }
                _next_ui_seq()
            except Exception as e:
                # v76：UI摘要绝不能让主抓取流程崩溃。
                print(f"  [Dashboard v76] LastPick摘要更新失败但不中断主流程: {e}")
                trace_event("UI", f"LastPick摘要更新失败: {e}", level="WARN")

            dashboard_update(
                state="running",
                step="cycle_complete",
                flow_step="return",
                message=f"Completed pick {pick_count}: {row_name}, {hand_cn} hand, {result_status}.",
                row=_row_en(row_name),
                arm=arm,
                picked=pick_count,
                success=int(getattr(run, "_success_count", 0)),
                verified=int(getattr(run, "_verified_success_count", 0)),
                verified_neighbors=int(getattr(run, "_verified_with_neighbors_count", 0)),
                probable=int(getattr(run, "_probable_success_count", 0)),
                confirmed_success=int(getattr(run, "_verified_success_count", 0)) + int(getattr(run, "_verified_with_neighbors_count", 0)),
                review_success=int(getattr(run, "_probable_success_count", 0)),
                production_failed=int(getattr(run, "_fail_count", 0)),
                fail=int(getattr(run, "_fail_count", 0)),
                inventory=_inventory_summary_text(),
                inventory_slot=inventory_slot,
                batch_id=int(getattr(run, "_batch_id", 1)),
                refill_state=str(getattr(run, "_refill_state", "AUTO")),
                safety_mode="AUTO",
            )
            print(f"\n  第 {pick_count} 根（{row_name}）已放入箱子（{hand_cn}手，状态={result_status}），准备下一轮")

        try:
            run._dashboard_camera_worker_running = False
            run._dashboard_heartbeat_running = False
        except Exception:
            pass
        dashboard_update(
            state="finished",
            step="task_finishing",
            flow_step="return",
            message=f"Task finished. final_state={getattr(run, '_task_final_state', '')}",
            final_state=getattr(run, "_task_final_state", ""),
            clear_reason=getattr(run, "_clear_decision_reason", ""),
            inventory=_inventory_summary_text(),
            batch_id=int(getattr(run, "_batch_id", 1)),
            refill_state=str(getattr(run, "_refill_state", "AUTO")),
            refill_history=getattr(run, "_refill_history", []),
            safety_mode="FINISHED",
            force=True,
        )
        print(f"\n{'='*60}")
        avg_cycle = 0.0
        try:
            if getattr(run, "_cycle_times", []):
                avg_cycle = sum(run._cycle_times) / max(1, len(run._cycle_times))
        except Exception:
            pass

        if clear_all:
            if int(getattr(run, "_clear_empty_rounds", 0)) >= int(empty_confirm_rounds):
                run._task_final_state = "CLEAR_CONFIRMED"
                print(f"  CLEAR_CONFIRMED：连续 {empty_confirm_rounds} 次全局复查无可信目标，确认清空")
            elif str(getattr(run, "_task_final_state", "")) in ("MANUAL_CONFIRM_REQUIRED", "EMPTY_RACK_UNCERTAIN", "EMPTY_RACK_CONFIRMED"):
                print(f"  {getattr(run, '_task_final_state', '')}：{getattr(run, '_clear_decision_reason', '')}")
            elif pick_count >= max_pick:
                if _defer_finish_due_to_refill("max_pick_before_final_clear"):
                    handle_refill_pause_if_needed(robot, force=True)
                elif FINAL_CLEAR_SCAN_ON_MAX_ENABLE:
                    print(f"  [最终清空确认v85] 达到安全上限 max={max_pick}，先做最终全局清空确认，不直接判 NOT_CLEAR_SAFE_LIMIT")
                    trace_event("CLEAR", f"Final clear scan on max={max_pick}", level="WARN")
                    dashboard_update(
                        state="running",
                        step="final_clear_confirm_scan",
                        flow_step="scan",
                        message="FINAL_CLEAR_SCAN：达到安全上限，正在做最终清空确认",
                        final_state="FINAL_CLEAR_SCANNING",
                        clear_reason="达到max后最终清空确认中",
                        picked=pick_count,
                        inventory=_inventory_summary_text(),
                        batch_summary=_batch_inventory_summary(),
                        force=True,
                    )
                    try:
                        final_clear_round_idx = int(getattr(run, "_last_round_idx", 0) or getattr(run, "_round_idx", 0) or (pick_count + 1))
                        final_clear_t0 = time.time()
                        final_clear_result = global_clear_confirm_scan(robot, camera, tf, intr, final_clear_round_idx + 10000)
                        run._final_clear_scan_total_s = float(getattr(run, "_final_clear_scan_total_s", 0.0)) + max(0.0, time.time() - final_clear_t0)
                    except Exception as e:
                        final_clear_result = "error"
                        run._final_clear_scan_error = str(e)
                        run._task_final_state = FINAL_CLEAR_SCAN_ERROR_STATE
                        run._clear_decision_reason = f"最终清空确认过程异常: {e}"
                        print(f"  [最终清空确认v85] 异常: {e}")
                        alarm_event(f"FINAL_CLEAR_SCAN_ERROR: {e}", level="FAULT" if FINAL_CLEAR_SCAN_ERROR_AS_FAULT else "WARN", module="CLEAR")
                    print(f"  [最终清空确认v85] result={final_clear_result}")
                    if final_clear_result == "error":
                        dashboard_update(
                            state="fault",
                            step="final_clear_scan_error",
                            flow_step="return",
                            message=f"FINAL_CLEAR_SCAN_ERROR：{getattr(run, '_final_clear_scan_error', '')}",
                            final_state=FINAL_CLEAR_SCAN_ERROR_STATE,
                            clear_reason=getattr(run, "_clear_decision_reason", ""),
                            final_clear_scan_result="error",
                            final_clear_scan_error=getattr(run, "_final_clear_scan_error", ""),
                            picked=pick_count,
                            inventory=_inventory_summary_text(),
                            batch_summary=_batch_inventory_summary(),
                            safety_mode=FINAL_CLEAR_SCAN_ERROR_STATE,
                            force=True,
                        )
                    else:
                        _set_final_clear_result(final_clear_result, max_pick=max_pick)
                    if FINAL_CLEAR_SCAN_RETURN_SAFE:
                        move_to_empty_safe_standby(robot)
                else:
                    run._task_final_state = "NOT_CLEAR_SAFE_LIMIT"
                    run._clear_decision_reason = f"达到安全上限 max={max_pick}，未确认清空"
                    print(f"  NOT_CLEAR_SAFE_LIMIT：达到安全上限 max={max_pick}，但未确认清空，请人工确认现场是否仍有料")
                    alarm_event("NOT_CLEAR_SAFE_LIMIT：生产达到安全上限，但清空状态未确认", level="WARN", module="CLEAR")
            else:
                run._task_final_state = "STOPPED_BEFORE_CLEAR_CONFIRMED"
                print(f"  STOPPED_BEFORE_CLEAR_CONFIRMED：共拣选 {pick_count} 根，未达到空料确认条件")
        else:
            run._task_final_state = "TASK_DONE"
            print(f"  任务完成！共拣选 {pick_count} 根铝型条")

        print(f"  [最终状态v99] final_state={getattr(run, '_task_final_state', '')} reason={getattr(run, '_clear_decision_reason', '')} batch={getattr(run, '_batch_id', 1)} refill_count={getattr(run, '_refill_event_count', 0)}")
        _next_ui_seq()
        dashboard_update(
            state="finished" if str(getattr(run, "_task_final_state", "")) in ("CLEAR_CONFIRMED", "CLEAR_CONFIRMED_BY_FINAL_SCAN", "OPERATOR_CONFIRMED_CLEAR", "TASK_DONE") else "paused",
            step="final_state",
            flow_step="return",
            message=f"Final: {getattr(run, '_task_final_state', '')} · {getattr(run, '_clear_decision_reason', '')}",
            final_state=getattr(run, "_task_final_state", ""),
            clear_reason=getattr(run, "_clear_decision_reason", ""),
            picked=pick_count,
            success=int(getattr(run, "_success_count", 0)),
            verified=int(getattr(run, "_verified_success_count", 0)),
            verified_neighbors=int(getattr(run, "_verified_with_neighbors_count", 0)),
            probable=int(getattr(run, "_probable_success_count", 0)),
            confirmed_success=int(getattr(run, "_verified_success_count", 0)) + int(getattr(run, "_verified_with_neighbors_count", 0)),
            review_success=int(getattr(run, "_probable_success_count", 0)),
            production_failed=int(getattr(run, "_fail_count", 0)),
            last_pick_summary=getattr(run, "_last_pick_summary", {}),
            ui_seq=int(getattr(run, "_ui_seq", 0)),
            inventory=_inventory_summary_text(),
            batch_summary=_batch_inventory_summary(),
            final_clear_scan_result=getattr(run, "_final_clear_scan_result", ""),
            final_clear_scan_error=getattr(run, "_final_clear_scan_error", ""),
            refill_pause_total_s=round(float(getattr(run, "_refill_pause_total_s", 0.0)), 2),
            robot_active_avg_cycle_s=round(sum(getattr(run, "_robot_active_cycle_times", []) or [0]) / max(1, len(getattr(run, "_robot_active_cycle_times", []) or [])), 2) if getattr(run, "_robot_active_cycle_times", []) else 0.0,
            production_result={
                "picked": int(pick_count),
                "confirmed": int(getattr(run, "_verified_success_count", 0)) + int(getattr(run, "_verified_with_neighbors_count", 0)),
                "review": int(getattr(run, "_probable_success_count", 0)),
                "failed": int(getattr(run, "_fail_count", 0)),
            },
            quality_summary={
                "OK": int(getattr(run, "_verified_success_count", 0)),
                "OK_WITH_NEIGHBORS": int(getattr(run, "_verified_with_neighbors_count", 0)),
                "REVIEW": int(getattr(run, "_probable_success_count", 0)),
                "NG": int(getattr(run, "_fail_count", 0)) + int(getattr(run, "_verify_failed_count", 0)),
            },
            clear_result=getattr(run, "_task_final_state", ""),
            refill_state=getattr(run, "_refill_state", "AUTO"),
            batch_id=int(getattr(run, "_batch_id", 1)),
            safety_mode=getattr(run, "_task_final_state", ""),
            force=True,
        )
        _print_inventory_summary()

        print(
            f"  结果统计: success={getattr(run, '_success_count', 0)} "
            f"suspected_success={getattr(run, '_suspected_success_count', 0)} "
            f"verified={getattr(run, '_verified_success_count', 0)} "
            f"verified_neighbors={getattr(run, '_verified_with_neighbors_count', 0)} "
            f"probable={getattr(run, '_probable_success_count', 0)} "
            f"verify_failed={getattr(run, '_verify_failed_count', 0)} "
            f"verify_unknown={getattr(run, '_verify_unknown_count', 0)} "
            f"confirmed_success={getattr(run, '_verified_success_count', 0) + getattr(run, '_verified_with_neighbors_count', 0)} "
            f"review_success={getattr(run, '_probable_success_count', 0)} "
            f"fail={getattr(run, '_fail_count', 0)} avg_cycle={avg_cycle:.2f}s "
            f"done_skip={getattr(run, '_done_skip_count', 0)} "
            f"done_override={getattr(run, '_done_override_count', 0)} "
            f"lower_done_blocked={getattr(run, '_lower_done_blocked_count', 0)} "
            f"uncertain_clear={getattr(run, '_uncertain_clear_rounds', 0)} "
            f"clear_status={getattr(run, '_clear_status_last', '')} "
            f"pending_set={getattr(run, '_pending_target_set_count', 0)} "
            f"pending_used={getattr(run, '_pending_target_used_count', 0)} "
            f"artifact_ignore={getattr(run, '_artifact_ignore_count', 0)} "
            f"lower_inv_artifact={getattr(run, '_lower_inventory_artifact_ignore_count', 0)} "
            f"upper_only={bool(getattr(run, '_upper_only_mode', False))} "
            f"refill_pause={getattr(run, '_refill_pause_count', 0)} "
            f"drop_debug={getattr(run, '_drop_debug_saved_count', 0)} "
            f"lower_regrab={getattr(run, '_lower_done_regrab_count', 0)} "
            f"lower_unknown={getattr(run, '_lower_unknown_streak', 0)} "
            f"inventory_repeat={getattr(run, '_inventory_repeat_warn_count', 0)} "
            f"slot_locked={getattr(run, '_inventory_slot_lock_count', 0)} "
            f"slot_pre_guard={getattr(run, '_slot_locked_pre_grasp_count', 0)} "
            f"slot_filter={getattr(run, '_inventory_slot_filter_count', 0)} "
            f"slot_hard_block={getattr(run, '_inventory_slot_hard_block_count', 0)} "
            f"empty_ghost={getattr(run, '_empty_ghost_rounds', 0)} "
            f"main_ghost_blocked={getattr(run, '_main_ghost_blocked_count', 0)} "
            f"empty_full_zero={getattr(run, '_empty_full_zero_scan_count', 0)} "
            f"final_clear_scan={getattr(run, '_final_clear_scan_result', '')} "
            f"final_clear_error={getattr(run, '_final_clear_scan_error', '')} "
            f"refill_pause_total={getattr(run, '_refill_pause_total_s', 0.0):.1f}s "
            f"final_state={getattr(run, '_task_final_state', '')}"
        )
        print(
            f"  运动异常统计: joint_final_fail_total={getattr(run, '_joint_control_fail_total', 0)} "
            f"body_final_fail_total={getattr(run, '_body_control_fail_total', 0)}"
        )
        if VERIFY_DEBUG_SAVE_IMAGES:
            print(f"  验证调试图片目录: {VERIFY_DEBUG_DIR}")
        _run_marker("RUN_END", final_state=getattr(run, "_task_final_state", ""), picked=pick_count)
        export_run_report()
        print(f"{'='*60}")

    except KeyboardInterrupt:
        print("\n  用户中断")
        try:
            _dataset_finish_episode(result_status="user_interrupted", verify_info={}, success=False)
        except Exception:
            pass
        if KEYBOARD_INTERRUPT_EXPORT_REPORT:
            try:
                run._task_final_state = USER_INTERRUPTED_STATE
                run._clear_decision_reason = "用户手动中断任务"
                _run_marker("USER_INTERRUPTED", picked=int(locals().get("pick_count", getattr(run, "_success_count", 0))))
                dashboard_update(
                    state="paused",
                    step="user_interrupted",
                    flow_step="return",
                    message="USER_INTERRUPTED：用户手动中断，正在导出当前报告",
                    final_state=USER_INTERRUPTED_STATE,
                    clear_reason=run._clear_decision_reason,
                    picked=int(locals().get("pick_count", getattr(run, "_success_count", 0))),
                    safety_mode=USER_INTERRUPTED_STATE,
                    force=True,
                )
                export_run_report()
            except Exception as e:
                print(f"  [用户中断v86] 导出报告失败: {e}")
    except Exception as e:
        print(f"\n  出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # v68：异常退出时先停止 Dashboard 后台线程，避免相机关闭/GDK释放时 worker 继续读相机，
        # 造成 Camera not found 或 Python finalizing 的 stdout 锁异常。
        try:
            run._dashboard_camera_worker_running = False
            run._dashboard_heartbeat_running = False
        except Exception:
            pass
        try:
            time.sleep(0.25)
        except Exception:
            pass

        if robot:
            try:
                robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
            except Exception:
                pass

        if camera:
            try:
                camera.close_camera()
            except Exception:
                pass

        try:
            agibot_gdk.gdk_release()
        except Exception:
            pass

        _run_marker("GDK_RELEASED", final_state=getattr(run, "_task_final_state", ""))
        print("  GDK已释放")


def main():
    ap = argparse.ArgumentParser(description="Minth G2铝型条拣选v94：视频式视觉数据采集版")
    ap.add_argument("--arm", choices=["left", "right", "auto"], default="auto")
    ap.add_argument("--max", type=int, default=MAX_PICK_DEFAULT, help="安全上限；清空模式下也不会超过这个数量")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--clear-all", action="store_true", help="工业清空模式：max作为安全上限，不代表现场料已清空")
    ap.add_argument("--refill-safe", action="store_true", default=REFILL_SAFE_ENABLE_DEFAULT, help="启用补料安全暂停文件机制")
    ap.add_argument("--no-refill-safe", action="store_false", dest="refill_safe", help="关闭补料安全暂停文件机制")
    ap.add_argument("--voice", action="store_true", default=VOICE_ENABLE_DEFAULT, help="启用语音提醒")
    ap.add_argument("--no-voice", action="store_false", dest="voice", help="关闭语音提醒")
    ap.add_argument("--dashboard", action="store_true", default=DASHBOARD_ENABLE_DEFAULT, help="启用电视大屏Dashboard数据接口")
    ap.add_argument("--no-dashboard", action="store_false", dest="dashboard", help="关闭Dashboard数据接口")
    ap.add_argument("--dashboard-port", type=int, default=DASHBOARD_PORT, help="Dashboard网页端口，默认8088")
    ap.add_argument("--no-multicam", action="store_false", dest="multicam", default=DASHBOARD_MULTICAM_ENABLE, help="关闭Dashboard多相机低频展示")
    ap.add_argument("--stream", action="store_true", dest="stream", default=DASHBOARD_STREAM_ENABLE, help="启用Dashboard MJPEG实时视频流（默认关闭，电视端建议不用）")
    ap.add_argument("--no-snapshot", action="store_false", dest="snapshot", default=DASHBOARD_SNAPSHOT_ENABLE, help="关闭Dashboard snapshot短连接图片接口")
    ap.add_argument("--no-hand-depth", action="store_false", dest="hand_depth", default=DASHBOARD_SHOW_DEPTH_CAMERAS, help="关闭手部/深度相机展示尝试")
    ap.add_argument("--no-ui-heartbeat", action="store_false", dest="ui_heartbeat", default=DASHBOARD_HEARTBEAT_ENABLE, help="关闭Dashboard状态心跳线程")
    ap.add_argument("--no-camera-worker", action="store_false", dest="camera_worker", default=DASHBOARD_CAMERA_WORKER_ENABLE, help="关闭Dashboard相机后台Worker")
    ap.add_argument("--empty-confirm-rounds", type=int, default=CLEAR_EMPTY_CONFIRM_ROUNDS_DEFAULT)
    ap.add_argument("--auto-extend-clear", type=int, default=AUTO_EXTEND_CLEAR_DEFAULT, help="clear-all模式下允许超过--max自动追加抓取N根剩余可信目标，默认0，硬上限5")
    ap.add_argument("--show-hand-depth", action="store_true", help="默认禁用手部Depth相机墙；加此参数才尝试读取手部Depth")
    ap.add_argument("--record-demo", action="store_true", help="开启Diffusion/模仿学习数据采集，保存episode/raw数据")
    ap.add_argument("--dataset-dir", default=DATASET_DIR_DEFAULT, help="数据集保存目录，默认/data/robot_test/datasets/g2_aluminum_pick")
    ap.add_argument("--record-all-results", action="store_true", help="默认只保留成功/可复核成功episode；加此参数保留所有结果")
    ap.add_argument("--log-dir", default="/data/robot_test/run_logs", help="自动保存完整日志的目录")
    ap.add_argument("--no-log", action="store_true", help="关闭自动保存日志")
    args = ap.parse_args()

    # v57：把命令行安全/UI配置写入默认全局开关，run 初始化时读取。
    globals()["REFILL_SAFE_ENABLE_DEFAULT"] = bool(args.refill_safe)
    globals()["VOICE_ENABLE_DEFAULT"] = bool(args.voice)
    globals()["DASHBOARD_ENABLE_DEFAULT"] = bool(args.dashboard)
    globals()["DASHBOARD_PORT"] = int(args.dashboard_port)
    globals()["DASHBOARD_MULTICAM_ENABLE"] = bool(args.multicam)
    globals()["DASHBOARD_STREAM_ENABLE"] = bool(args.stream)
    globals()["DASHBOARD_SNAPSHOT_ENABLE"] = bool(args.snapshot)
    globals()["DASHBOARD_SHOW_DEPTH_CAMERAS"] = bool(args.hand_depth)
    globals()["DASHBOARD_HEARTBEAT_ENABLE"] = bool(args.ui_heartbeat)
    globals()["DASHBOARD_CAMERA_WORKER_ENABLE"] = bool(args.camera_worker)

    log_path = setup_run_logging(args.log_dir, enabled=not args.no_log)
    print(f"[参数] arm={args.arm} max={args.max} confirm={args.confirm} sim={args.sim} clear_all={args.clear_all} dashboard={args.dashboard} dashboard_port={args.dashboard_port} multicam={args.multicam} stream={args.stream} snapshot={args.snapshot} ui_heartbeat={args.ui_heartbeat} camera_worker={args.camera_worker} auto_extend_clear={args.auto_extend_clear} show_hand_depth={args.show_hand_depth} record_demo={args.record_demo} dataset_dir={args.dataset_dir}")
    if log_path:
        print(f"[参数] log={log_path}")

    run(
        arm_pref=args.arm,
        max_pick=args.max,
        confirm=args.confirm,
        sim=args.sim,
        clear_all=args.clear_all,
        empty_confirm_rounds=args.empty_confirm_rounds,
        auto_extend_clear=args.auto_extend_clear,
        show_hand_depth=args.show_hand_depth,
        record_demo=args.record_demo,
        dataset_dir=args.dataset_dir,
        record_only_success=(not args.record_all_results),
    )


if __name__ == "__main__":
    main()