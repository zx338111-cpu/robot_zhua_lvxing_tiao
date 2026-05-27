#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
capture_training_data_v2.py —— G2 铝型条训练数据采集（改进版）

操作方式：
  1. 摆好铝型条
  2. 按回车 → 自动拍8个角度（每个角度1张，共8张）
  3. 换一种摆法（增减铝型条、换位置）
  4. 再按回车 → 又拍8张
  5. 重复直到按 q 退出

用法：
  python3 capture_training_data_v2.py
"""

import os
import time
import cv2
import numpy as np
import agibot_gdk

# ════════════════════════════════════════
#  配置
# ════════════════════════════════════════

COLOR_CAM   = agibot_gdk.CameraType.kHeadColor
CAM_TIMEOUT = 1500.0
SAVE_DIR    = "training_images_v2"

# 8个拍摄角度
SHOT_ANGLES = [
    [0.0,  0.0,  0.20],   # 微低头
    [0.0,  0.0,  0.30],   # 正常低头
    [0.0,  0.0,  0.40],   # 更低头
    [0.10, 0.0,  0.25],   # 左偏+低头
    [0.10, 0.0,  0.35],   # 左偏+更低头
    [-0.10, 0.0, 0.25],   # 右偏+低头
    [-0.10, 0.0, 0.35],   # 右偏+更低头
    [0.0,  0.0,  0.10],   # 微低头（拍上排）
]

HEAD_VEL = [0.15, 0.15, 0.15]


def decode_color(img):
    if img is None or img.data is None or len(img.data) == 0:
        return None
    try:
        if img.encoding == agibot_gdk.Encoding.JPEG:
            return cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)
    except:
        pass
    return None


def get_existing_count():
    if not os.path.exists(SAVE_DIR):
        return 0
    return len([f for f in os.listdir(SAVE_DIR) if f.endswith(".jpg")])


def auto_capture_8_angles(camera, robot, start_count):
    """拍8个角度，返回实际拍到的张数"""
    shot = 0
    count = start_count

    for i, angles in enumerate(SHOT_ANGLES):
        robot.move_head_joint(angles, HEAD_VEL)
        time.sleep(1.5)

        # 丢弃缓存帧
        for _ in range(2):
            camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
            time.sleep(0.1)

        img = camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
        bgr = decode_color(img)

        if bgr is not None:
            path = os.path.join(SAVE_DIR, f"img_{count:04d}.jpg")
            cv2.imwrite(path, bgr)
            shot += 1
            count += 1
            h, w = bgr.shape[:2]
            print(f"    [{shot}/8] 角度{i+1} {angles} -> {path} ({w}x{h})")
        else:
            print(f"    [{shot}/8] 角度{i+1} 取图失败，跳过")

    # 头回正
    robot.move_head_joint([0.0, 0.0, 0.0], HEAD_VEL)
    time.sleep(0.5)

    return shot


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("  初始化中...")
    if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
        print("  GDK初始化失败")
        return

    camera = None
    robot = None
    try:
        robot = agibot_gdk.Robot(); time.sleep(2)
        camera = agibot_gdk.Camera(); time.sleep(3)

        total = get_existing_count()
        print(f"  初始化完成，已有 {total} 张图片")

        print()
        print("=" * 50)
        print("  铝型条训练数据采集（改进版）")
        print("=" * 50)
        print()
        print("  操作方法：")
        print("    1. 摆好铝型条（挂满/半满/少量/空架）")
        print("    2. 按回车 → 自动拍8个角度")
        print("    3. 换一种摆法，再按回车")
        print("    4. 输入 q 退出")
        print()

        round_num = 0

        while True:
            cmd = input(f"  [{total}张已拍] 按回车开始拍8张，q退出 > ").strip().lower()

            if cmd == "q":
                break

            round_num += 1
            print(f"\n  === 第{round_num}轮，开始拍摄8个角度 ===")

            shot = auto_capture_8_angles(camera, robot, total)
            total += shot

            print(f"  === 第{round_num}轮完成，本轮拍{shot}张，累计{total}张 ===\n")

        print(f"\n{'='*50}")
        print(f"  拍摄完成！共 {total} 张图片在 {SAVE_DIR}/")
        print(f"{'='*50}")

    except KeyboardInterrupt:
        print("\n  用户中断")
    except Exception as e:
        print(f"\n  出错: {e}")
        import traceback; traceback.print_exc()
    finally:
        if robot:
            try: robot.move_head_joint([0.0, 0.0, 0.0], HEAD_VEL)
            except: pass
        if camera:
            try: camera.close_camera()
            except: pass
        agibot_gdk.gdk_release()
        print("  GDK已释放")


if __name__ == "__main__":
    main()