#!/usr/bin/env python3
"""修复v4_14：上排先直腰再检测坐标，优先抓下排"""

path = "/data/robot_test/g2_pick_aluminum_profile_v4_14.py"

with open(path, "r") as f:
    c = f.read()

# 1. 排序改成优先下排（cy大的排前面）
c = c.replace(
    '    results.sort(key=lambda d: d["cx"])',
    '    results.sort(key=lambda d: -d["cy"])  # cy大排前面，优先抓下排'
)

# 2. 在深度采样前加上排判断：cy<150先直腰再重新检测
old_depth = '            # ─── [3] 深度采样 + 坐标计算 ───\n            depth = get_valid_depth(cx, cy, camera)'

new_depth = '''            # ─── [2.5] 上排先直腰再算坐标 ───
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
                        target_det = dets2[0]
                        cx, cy = target_det["cx"], target_det["cy"]
                        print(f"  [2.5] 直腰后重新选目标: conf={target_det['conf']:.2f} 像素({cx},{cy})")
                    else:
                        print("  [2.5] 直腰后未检测到，沿用旧像素")
                else:
                    print("  [2.5] 直腰后取图失败，沿用旧像素")

            # ─── [3] 深度采样 + 坐标计算 ───
            depth = get_valid_depth(cx, cy, camera)'''

c = c.replace(old_depth, new_depth)

# 3. 禁用后面的[3.5]直腰（已在[2.5]做了）
c = c.replace(
    '            # ─── [3.5] 上排需要先直腰，直腰后重新检测坐标 ───\n            if bz > 1.0:',
    '            # ─── [3.5] 上排直腰已在[2.5]完成 ───\n            if False and bz > 1.0:'
)

with open(path, "w") as f:
    f.write(c)

# 验证
with open(path, "r") as f:
    content = f.read()

checks = [
    ("-d[\"cy\"]" in content, "排序已改为优先下排"),
    ("is_upper_pixel" in content, "[2.5]上排直腰逻辑已插入"),
    ("if False and bz > 1.0:" in content, "[3.5]已禁用"),
]

print("=== 修改验证 ===")
all_ok = True
for ok, msg in checks:
    status = "OK" if ok else "FAIL"
    print(f"  {status}: {msg}")
    if not ok:
        all_ok = False

if all_ok:
    print("\n全部修改成功！")
else:
    print("\n有修改未生效，请检查")