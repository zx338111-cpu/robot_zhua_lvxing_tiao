#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
capture_training_data.py —— G2机器人铝型条训练数据采集工具

功能：
  1. 自动拍照模式：机器人头部自动转不同角度，每个角度连拍
  2. 手动拍照模式：按回车拍一张，你自己控制节奏
  3. 实时预览：拍的时候能看到画面（需要显示器）
  4. 自动编号保存到 training_images/ 文件夹

用法：
  python3 capture_training_data.py              # 手动模式
  python3 capture_training_data.py --auto       # 自动多角度拍摄
  python3 capture_training_data.py --preview    # 带预览窗口
  python3 capture_training_data.py --auto --preview  # 自动+预览

前提：
  1. 机器人已开机，网线已连接
  2. 已执行 source ~/.cache/agibot/app/env.sh
  3. 货架上挂好铝型条（不同数量多拍几轮）
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import agibot_gdk


# ════════════════════════════════════════
#  配置（不需要改）
# ════════════════════════════════════════

COLOR_CAM   = agibot_gdk.CameraType.kHeadColor
CAM_TIMEOUT = 1500.0
SAVE_DIR    = "training_images"

# 自动模式下，头部会转到这些角度拍照
# 格式：[head_joint1(左右转), head_joint2(俯仰), head_joint3(左右歪)]
# 你可以根据实际货架高度和位置调整
HEAD_ANGLES = [
    # ── 正面，不同俯仰角 ──
    [0.0,  0.0,  0.20],   # 微低头
    [0.0,  0.0,  0.30],   # 正常低头（主视角）
    [0.0,  0.0,  0.40],   # 更低头

    # ── 偏左看 ──
    [0.15, 0.0,  0.25],   # 左偏+低头
    [0.15, 0.0,  0.35],

    # ── 偏右看 ──
    [-0.15, 0.0, 0.25],   # 右偏+低头
    [-0.15, 0.0, 0.35],

    # ── 正面平视（拍架子上部）──
    [0.0,  0.0,  0.10],
]
HEAD_VEL = [0.15, 0.15, 0.15]   # 头部转动速度，慢一点更稳


# ════════════════════════════════════════
#  图像解码
# ════════════════════════════════════════

def decode_color(img):
    """SDK图像 → OpenCV BGR"""
    if img is None or img.data is None or len(img.data) == 0:
        return None
    try:
        if img.encoding == agibot_gdk.Encoding.JPEG:
            return cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)
    except:
        pass
    return None


def take_photo(camera, save_path):
    """拍一张照片并保存，返回是否成功"""
    img = camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
    bgr = decode_color(img)
    if bgr is None:
        return None
    cv2.imwrite(save_path, bgr)
    return bgr


# ════════════════════════════════════════
#  手动拍照模式
# ════════════════════════════════════════

def run_manual(camera, robot, preview=False):
    """手动模式：每按一次回车拍一张"""

    print("\n" + "=" * 50)
    print("  手动拍照模式")
    print("=" * 50)
    print()
    print("  操作说明：")
    print("    回车     → 拍一张")
    print("    d + 回车 → 低头（看近处）")
    print("    u + 回车 → 抬头（看远处）")
    print("    l + 回车 → 左转头")
    print("    r + 回车 → 右转头")
    print("    c + 回车 → 头回正")
    print("    q + 回车 → 退出")
    print()
    print("  💡 建议流程：")
    print("     1. 先在当前位置拍 5-10 张")
    print("     2. 用遥控器移动机器人到新位置")
    print("     3. 再拍 5-10 张")
    print("     4. 重复直到 300+ 张")
    print()

    count = _get_existing_count()
    head_pos = [0.0, 0.0, 0.25]   # 初始头部角度

    # 先低头看货架
    robot.move_head_joint(head_pos, HEAD_VEL)
    time.sleep(1.5)

    while True:
        cmd = input(f"  [{count} 张已拍] 按回车拍照 > ").strip().lower()

        if cmd == "q":
            break
        elif cmd == "d":
            head_pos[2] = min(0.50, head_pos[2] + 0.05)
            robot.move_head_joint(head_pos, HEAD_VEL)
            time.sleep(0.8)
            print(f"    头部角度: {head_pos}")
            continue
        elif cmd == "u":
            head_pos[2] = max(0.0, head_pos[2] - 0.05)
            robot.move_head_joint(head_pos, HEAD_VEL)
            time.sleep(0.8)
            print(f"    头部角度: {head_pos}")
            continue
        elif cmd == "l":
            head_pos[0] = min(0.30, head_pos[0] + 0.05)
            robot.move_head_joint(head_pos, HEAD_VEL)
            time.sleep(0.8)
            print(f"    头部角度: {head_pos}")
            continue
        elif cmd == "r":
            head_pos[0] = max(-0.30, head_pos[0] - 0.05)
            robot.move_head_joint(head_pos, HEAD_VEL)
            time.sleep(0.8)
            print(f"    头部角度: {head_pos}")
            continue
        elif cmd == "c":
            head_pos = [0.0, 0.0, 0.25]
            robot.move_head_joint(head_pos, HEAD_VEL)
            time.sleep(0.8)
            print(f"    头部已回正")
            continue

        # 拍照
        path = os.path.join(SAVE_DIR, f"img_{count:04d}.jpg")
        bgr = take_photo(camera, path)
        if bgr is not None:
            count += 1
            h, w = bgr.shape[:2]
            print(f"    ✅ 已保存: {path}  ({w}x{h})")

            if preview:
                cv2.imshow("Preview", bgr)
                cv2.waitKey(500)
        else:
            print(f"    ❌ 取图失败，检查相机连接")

    if preview:
        cv2.destroyAllWindows()

    return count


# ════════════════════════════════════════
#  自动拍照模式
# ════════════════════════════════════════

def run_auto(camera, robot, preview=False):
    """自动模式：头部自动转到多个角度，每个角度连拍多张"""

    print("\n" + "=" * 50)
    print("  自动多角度拍照模式")
    print("=" * 50)
    print()
    print(f"  共 {len(HEAD_ANGLES)} 个角度，每个角度拍 3 张")
    print(f"  预计采集 {len(HEAD_ANGLES) * 3} 张")
    print()
    print("  💡 建议：")
    print("     1. 先跑一轮自动拍摄")
    print("     2. 手动移动机器人到新位置")
    print("     3. 再跑一轮")
    print("     4. 改变铝型条数量（减少几根），再跑一轮")
    print("     5. 改变灯光，再跑一轮")
    print()

    input("  按回车开始自动拍摄...")

    count = _get_existing_count()
    total_this_round = 0

    for angle_idx, angles in enumerate(HEAD_ANGLES):
        print(f"\n  角度 {angle_idx+1}/{len(HEAD_ANGLES)}: "
              f"[{angles[0]:.2f}, {angles[1]:.2f}, {angles[2]:.2f}]")

        # 转头
        robot.move_head_joint(angles, HEAD_VEL)
        time.sleep(2.0)   # 等头部稳定

        # 每个角度拍3张（间隔0.5秒，捕捉轻微变化）
        for shot in range(3):
            path = os.path.join(SAVE_DIR, f"img_{count:04d}.jpg")
            bgr = take_photo(camera, path)
            if bgr is not None:
                count += 1
                total_this_round += 1
                print(f"    ✅ [{total_this_round}] {path}")
                if preview:
                    cv2.imshow("Auto Capture", bgr)
                    cv2.waitKey(300)
            else:
                print(f"    ❌ 取图失败")
            time.sleep(0.5)

    # 头回正
    robot.move_head_joint([0.0, 0.0, 0.0], HEAD_VEL)

    if preview:
        cv2.destroyAllWindows()

    print(f"\n  本轮拍摄 {total_this_round} 张，累计 {count} 张")
    return count


# ════════════════════════════════════════
#  辅助
# ════════════════════════════════════════

def _get_existing_count():
    """统计已有图片数量，新拍的编号接着排"""
    if not os.path.exists(SAVE_DIR):
        return 0
    existing = [f for f in os.listdir(SAVE_DIR) if f.endswith(".jpg")]
    return len(existing)


def check_images_quality():
    """快速检查已拍图片的质量"""
    if not os.path.exists(SAVE_DIR):
        print("  还没有图片"); return

    files = sorted([f for f in os.listdir(SAVE_DIR) if f.endswith(".jpg")])
    total = len(files)
    if total == 0:
        print("  还没有图片"); return

    print(f"\n  已拍 {total} 张图片")

    # 检查几张的分辨率和亮度
    sizes = set()
    bright_ok = 0
    dark_count = 0
    for f in files[:20]:
        img = cv2.imread(os.path.join(SAVE_DIR, f))
        if img is not None:
            h, w = img.shape[:2]
            sizes.add(f"{w}x{h}")
            mean_bright = img.mean()
            if mean_bright > 30:
                bright_ok += 1
            else:
                dark_count += 1

    print(f"  分辨率: {', '.join(sizes)}")
    if dark_count > 0:
        print(f"  ⚠️  有 {dark_count} 张图片偏暗，可能光照不足")
    else:
        print(f"  ✅ 亮度正常")

    if total < 100:
        print(f"  ⚠️  图片数量偏少（{total}张），建议至少 300 张")
    elif total < 300:
        print(f"  ⚠️  图片数量一般（{total}张），建议拍到 300 张以上")
    else:
        print(f"  ✅ 图片数量充足（{total}张）")


# ════════════════════════════════════════
#  入口
# ════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="G2 铝型条训练数据采集")
    ap.add_argument("--auto", action="store_true",
                    help="自动多角度拍摄模式")
    ap.add_argument("--preview", action="store_true",
                    help="显示实时预览窗口（需要显示器）")
    ap.add_argument("--check", action="store_true",
                    help="检查已拍图片质量")
    args = ap.parse_args()

    os.makedirs(SAVE_DIR, exist_ok=True)

    # 只做检查，不开机器人
    if args.check:
        check_images_quality()
        return

    # ── 初始化 GDK ──
    print("\n  初始化中...")
    if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
        print("  ❌ GDK 初始化失败")
        return

    camera = None
    robot  = None
    try:
        robot  = agibot_gdk.Robot();  time.sleep(2)
        camera = agibot_gdk.Camera(); time.sleep(3)

        # 打印相机信息
        try:
            intr = camera.get_camera_intrinsic(COLOR_CAM)
            print(f"  相机内参: fx={intr.intrinsic[0]:.1f} fy={intr.intrinsic[1]:.1f}")
        except:
            print(f"  ⚠️ 无法读取相机内参（不影响拍照）")

        existing = _get_existing_count()
        print(f"  ✅ 初始化完成，已有 {existing} 张图片")

        # ── 运行 ──
        if args.auto:
            count = run_auto(camera, robot, preview=args.preview)
        else:
            count = run_manual(camera, robot, preview=args.preview)

        print(f"\n{'='*50}")
        print(f"  拍摄完成！共 {count} 张图片在 {SAVE_DIR}/ 文件夹")
        print(f"{'='*50}")
        print()

        # 最终质量检查
        check_images_quality()

        print(f"\n  📌 下一步：")
        print(f"     1. 把 {SAVE_DIR}/ 文件夹打包")
        print(f"     2. 上传到 Roboflow (https://roboflow.com)")
        print(f"     3. 用矩形框标出每根铝型条")
        print(f"     4. 类别名写: aluminum_profile")

    except KeyboardInterrupt:
        print("\n\n  用户中断")
    except Exception as e:
        print(f"\n  ❌ 出错: {e}")
        import traceback; traceback.print_exc()
    finally:
        # 头回正
        if robot:
            try: robot.move_head_joint([0.0, 0.0, 0.0], HEAD_VEL)
            except: pass
        if camera:
            try: camera.close_camera()
            except: pass
        agibot_gdk.gdk_release()
        print("  GDK 已释放\n")


if __name__ == "__main__":
    main()