#!/usr/bin/env python3
"""
fix_upper_row_v2.py —— 彻底修复上排逻辑

问题总结：
  1. 直腰后detections没更新，深度失败回退时用了home位的旧像素
  2. 直腰后选目标没过滤下排，选到了下排目标去抓
  3. 排序策略导致选错目标

修复后的正确逻辑：
  - home位检测：判断有没有上排目标(cy<150)
  - 如果有上排目标：直腰 → 重新检测 → 只选上排目标(cy<180) → 算坐标 → 抓
  - 如果没有上排目标：直接选下排目标 → 算坐标 → 抓
"""

path = "/data/robot_test/g2_pick_aluminum_profile_v4_14.py"

with open(path, "r") as f:
    c = f.read()

# ═══════════════════════════════════════════════════════
# 修复1：替换整个[2.5]逻辑块
# ═══════════════════════════════════════════════════════

old_25 = '''            # ─── [2.5] 上排先直腰再算坐标 ───
            is_upper_pixel = (cy < 150)
            if is_upper_pixel:
                print(f"\\n  [2.5] 像素cy={cy}<150，判断为上排，先直腰再算坐标")
                robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                time.sleep(0.5)
                body_joint_move(
                    robot,
                    UPPER_PICK_BODY_POS,
                    speed=0.22,
                    wait=WAIT_BODY_UPRIGHT,
                    name="上排-直腰"
                )
                robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
                time.sleep(1.5)
                for _fl in range(3):
                    camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
                    camera.get_latest_image(DEPTH_CAM, CAM_TIMEOUT)
                    time.sleep(0.1)
                img2 = camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
                bgr2 = decode_color(img2)
                if bgr2 is not None:
                    dets2 = detect_aluminum(bgr2)
                    if dets2:
                        if arm == "left":
                            dets2.sort(key=lambda d: d["cx"])  # cx小排前面
                        else:
                            dets2.sort(key=lambda d: -d["cx"])  # cx大排前面
                        detections = dets2  # 用直腰后的检测结果替换
                        target_det = dets2[0]
                        cx, cy = target_det["cx"], target_det["cy"]
                        print(f"  [2.5] 直腰后重新选目标({arm}): conf={target_det['conf']:.2f} 像素({cx},{cy})")
                    else:
                        print("  [2.5] 直腰后未检测到，沿用旧像素")
                else:
                    print("  [2.5] 直腰后取图失败，沿用旧像素")'''

new_25 = '''            # ─── [2.5] 判断上排/下排，上排先直腰再重新检测 ───
            # 检查所有目标里有没有上排的(cy<150)
            upper_targets = [d for d in detections if d["cy"] < 150]
            lower_targets = [d for d in detections if d["cy"] >= 150]
            is_upper_pixel = len(upper_targets) > 0 and len(lower_targets) == 0

            # 如果上下排都有，优先抓下排（下排不需要直腰，更稳定）
            if upper_targets and lower_targets:
                print(f"  [2.5] 上下排都有目标，优先抓下排")
                is_upper_pixel = False
                target_det = lower_targets[0]
                cx, cy = target_det["cx"], target_det["cy"]
                print(f"  [2.5] 选下排目标: conf={target_det['conf']:.2f} 像素({cx},{cy})")

            if is_upper_pixel:
                print(f"\\n  [2.5] 只剩上排目标(cy={cy}<150)，先直腰再重新检测")
                robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                time.sleep(0.5)
                body_joint_move(
                    robot,
                    UPPER_PICK_BODY_POS,
                    speed=0.22,
                    wait=WAIT_BODY_UPRIGHT,
                    name="上排-直腰"
                )
                # 直腰后重新低头检测
                robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
                time.sleep(1.5)
                for _fl in range(3):
                    camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
                    camera.get_latest_image(DEPTH_CAM, CAM_TIMEOUT)
                    time.sleep(0.1)
                img2 = camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
                bgr2 = decode_color(img2)
                if bgr2 is not None:
                    dets2 = detect_aluminum(bgr2)
                    # 只选上排目标(cy<180)，过滤掉下排
                    upper_dets2 = [d for d in dets2 if d["cy"] < 180]
                    if upper_dets2:
                        # 完全替换detections为直腰后的上排目标
                        detections = upper_dets2
                        target_det = upper_dets2[0]
                        cx, cy = target_det["cx"], target_det["cy"]
                        print(f"  [2.5] 直腰后选上排目标: conf={target_det['conf']:.2f} 像素({cx},{cy})")
                    else:
                        print("  [2.5] 直腰后没检测到上排目标，跳过本轮")
                        robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                        time.sleep(0.5)
                        continue
                else:
                    print("  [2.5] 直腰后取图失败，跳过本轮")
                    robot.move_head_joint(HEAD_FORWARD, HEAD_VEL)
                    time.sleep(0.5)
                    continue'''

if old_25 in c:
    c = c.replace(old_25, new_25)
    print("修复1: OK - [2.5]逻辑已替换")
else:
    print("修复1: FAIL - 没找到旧的[2.5]块")
    # 尝试找关键行
    if "is_upper_pixel = (cy < 150)" in c:
        print("  发现旧版标记，尝试按行替换...")
        lines = c.split('\n')
        start = None
        end = None
        for i, line in enumerate(lines):
            if '# ─── [2.5]' in line:
                start = i
            if start is not None and '# ─── [3] 深度采样' in line:
                end = i
                break
        if start is not None and end is not None:
            new_lines = new_25.split('\n')
            lines[start:end] = new_lines
            c = '\n'.join(lines)
            print(f"  按行替换成功: 行{start}-{end}")
        else:
            print(f"  按行查找失败: start={start} end={end}")

# ═══════════════════════════════════════════════════════
# 修复2：确保排序是按cx（从左到右）
# ═══════════════════════════════════════════════════════

if '-d["cy"]' in c:
    c = c.replace(
        '    results.sort(key=lambda d: -d["cy"])  # cy大排前面，优先抓下排',
        '    results.sort(key=lambda d: d["cx"])'
    )
    print("修复2: OK - 排序改回按cx")
else:
    if 'results.sort(key=lambda d: d["cx"])' in c:
        print("修复2: 已是按cx排序，跳过")
    else:
        print("修复2: SKIP - 未找到排序行")

with open(path, "w") as f:
    f.write(c)

# ═══════════════════════════════════════════════════════
# 验证
# ═══════════════════════════════════════════════════════

with open(path, "r") as f:
    content = f.read()

checks = [
    ("upper_targets = [d for d in detections" in content, "上下排分离逻辑"),
    ("优先抓下排" in content, "上下排都有时优先下排"),
    ("upper_dets2 = [d for d in dets2" in content, "直腰后只选上排目标"),
    ("detections = upper_dets2" in content, "直腰后替换detections"),
    ('results.sort(key=lambda d: d["cx"])' in content, "按cx排序"),
]

print("\n=== 验证 ===")
all_ok = True
for ok, msg in checks:
    print(f"  {'OK' if ok else 'FAIL'}: {msg}")
    if not ok:
        all_ok = False

if all_ok:
    print("\n全部修复成功！")
else:
    print("\n有项目未通过，请检查")