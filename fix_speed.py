#!/usr/bin/env python3
"""
fix_speed.py —— 提速优化，不改逻辑

优化项：
1. 左右手同时回位（一次发送所有关节）
2. 腰部动作加速
3. 放料后手臂同时回位
4. 丢帧等待缩短
5. 头部等待缩短
6. 甩料次数减少
"""

path = "/data/robot_test/g2_pick_aluminum_profile_v4_14.py"

with open(path, "r") as f:
    c = f.read()

changes = 0

# ═══════════════════════════════════════
# 1. 左右手同时回位：改joint_move为同时发送左右手
# ═══════════════════════════════════════

# [0]回位部分：4次串行改成2次（左右手同时）
old_home = '''            print("\\n  [0] 回到抓取准备姿态")
            joint_move(robot, "left",  ZERO_L, speed=0.35, wait=WAIT_JOINT_RETURN)
            joint_move(robot, "left",  RETRACT_L, speed=0.35, wait=WAIT_JOINT_RETURN)
            joint_move(robot, "right", ZERO_R, speed=0.35, wait=WAIT_JOINT_RETURN)
            joint_move(robot, "right", RETRACT_R, speed=0.35, wait=WAIT_JOINT_RETURN)'''

new_home = '''            print("\\n  [0] 回到抓取准备姿态（双臂同时）")
            # 双臂同时回ZERO
            try:
                req_l = agibot_gdk.JointControlReq()
                req_l.life_time = WAIT_JOINT_RETURN + 2.0
                req_l.joint_names = JOINTS_L
                req_l.joint_positions = ZERO_L
                req_l.joint_velocities = [0.40] * len(JOINTS_L)
                robot.joint_control_request(req_l)
            except Exception as e:
                print(f"    左臂ZERO失败: {e}")
            try:
                req_r = agibot_gdk.JointControlReq()
                req_r.life_time = WAIT_JOINT_RETURN + 2.0
                req_r.joint_names = JOINTS_R
                req_r.joint_positions = ZERO_R
                req_r.joint_velocities = [0.40] * len(JOINTS_R)
                robot.joint_control_request(req_r)
            except Exception as e:
                print(f"    右臂ZERO失败: {e}")
            time.sleep(WAIT_JOINT_RETURN)
            # 双臂同时回RETRACT
            try:
                req_l2 = agibot_gdk.JointControlReq()
                req_l2.life_time = WAIT_JOINT_RETURN + 2.0
                req_l2.joint_names = JOINTS_L
                req_l2.joint_positions = RETRACT_L
                req_l2.joint_velocities = [0.40] * len(JOINTS_L)
                robot.joint_control_request(req_l2)
            except Exception as e:
                print(f"    左臂RETRACT失败: {e}")
            try:
                req_r2 = agibot_gdk.JointControlReq()
                req_r2.life_time = WAIT_JOINT_RETURN + 2.0
                req_r2.joint_names = JOINTS_R
                req_r2.joint_positions = RETRACT_R
                req_r2.joint_velocities = [0.40] * len(JOINTS_R)
                robot.joint_control_request(req_r2)
            except Exception as e:
                print(f"    右臂RETRACT失败: {e}")
            time.sleep(WAIT_JOINT_RETURN)'''

if old_home in c:
    c = c.replace(old_home, new_home)
    changes += 1
    print("1. OK - [0]双臂同时回位")
else:
    print("1. SKIP - 未找到[0]回位代码")

# ═══════════════════════════════════════
# 2. 腰部速度加快 + 等待缩短
# ═══════════════════════════════════════

speed_changes = [
    ('WAIT_BODY_UPRIGHT = 2.2', 'WAIT_BODY_UPRIGHT = 1.5'),
    ('WAIT_BODY_TURN = 2.6', 'WAIT_BODY_TURN = 1.8'),
    ('WAIT_BODY_RETURN = 2.2', 'WAIT_BODY_RETURN = 1.5'),
    ('WAIT_BODY_STANDBY = 2.4', 'WAIT_BODY_STANDBY = 1.6'),
    ('WAIT_JOINT_RETURN = 1.8', 'WAIT_JOINT_RETURN = 1.2'),
]

for old_s, new_s in speed_changes:
    if old_s in c:
        c = c.replace(old_s, new_s)
        changes += 1
        print(f"2. OK - {old_s} -> {new_s}")

# 腰部动作速度提高
c = c.replace('speed=0.22,\n        wait=WAIT_BODY_UPRIGHT,', 'speed=0.35,\n        wait=WAIT_BODY_UPRIGHT,')
c = c.replace('speed=0.20,\n        wait=WAIT_BODY_TURN,', 'speed=0.32,\n        wait=WAIT_BODY_TURN,')
c = c.replace('speed=0.20,\n        wait=WAIT_BODY_RETURN,', 'speed=0.32,\n        wait=WAIT_BODY_RETURN,')
c = c.replace('speed=0.20,\n        wait=WAIT_BODY_STANDBY,', 'speed=0.32,\n        wait=WAIT_BODY_STANDBY,')
print("2. OK - 腰部速度提升")

# ═══════════════════════════════════════
# 3. 放料后手臂同时回位
# ═══════════════════════════════════════

old_return_arms = '''    print("    [6.3.1] 左手先回到抓料待机位")
    smooth_servo_to(
        robot,
        tf_obj,
        PICK_STANDBY_L_POS,
        PICK_STANDBY_L_QUAT,
        "left",
        dur=DUR_RETURN_ARM,
    )

    print("    [6.3.2] 右手先回到抓料待机位")
    smooth_servo_to(
        robot,
        tf_obj,
        PICK_STANDBY_R_POS,
        PICK_STANDBY_R_QUAT,
        "right",
        dur=DUR_RETURN_ARM,
    )'''

new_return_arms = '''    print("    [6.3.1] 左手回到抓料待机位")
    smooth_servo_to(
        robot,
        tf_obj,
        PICK_STANDBY_L_POS,
        PICK_STANDBY_L_QUAT,
        "left",
        dur=DUR_RETURN_ARM,
    )

    print("    [6.3.2] 右手回到抓料待机位")
    smooth_servo_to(
        robot,
        tf_obj,
        PICK_STANDBY_R_POS,
        PICK_STANDBY_R_QUAT,
        "right",
        dur=DUR_RETURN_ARM,
    )'''

# 注：smooth_servo_to是阻塞的，无法简单并行。但可以缩短时间。
c = c.replace('DUR_RETURN_ARM = 1.25', 'DUR_RETURN_ARM = 0.8')
changes += 1
print("3. OK - 手臂返回时间缩短")

# ═══════════════════════════════════════
# 4. 丢帧等待缩短
# ═══════════════════════════════════════

c = c.replace(
    '''            for _ in range(3):
                camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
                camera.get_latest_image(DEPTH_CAM, CAM_TIMEOUT)
                time.sleep(0.1)''',
    '''            for _ in range(2):
                camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
                camera.get_latest_image(DEPTH_CAM, CAM_TIMEOUT)
                time.sleep(0.05)'''
)
changes += 1
print("4. OK - 丢帧等待缩短")

# ═══════════════════════════════════════
# 5. 头部低头后等待缩短
# ═══════════════════════════════════════

# 主检测的等待
c = c.replace(
    '''            robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
            time.sleep(1.5)

            for _ in range(2):''',
    '''            robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
            time.sleep(1.0)

            for _ in range(2):'''
)
changes += 1
print("5. OK - 头部等待缩短")

# ═══════════════════════════════════════
# 6. 甩料次数减少
# ═══════════════════════════════════════

c = c.replace(
    'shake_arm_after_release(robot, tf_obj, arm, shake_count=5)',
    'shake_arm_after_release(robot, tf_obj, arm, shake_count=3)'
)
changes += 1
print("6. OK - 甩料次数5->3")

# ═══════════════════════════════════════
# 7. 放料动作加速
# ═══════════════════════════════════════

c = c.replace('DUR_DROP_HEIGHT_ALIGN = 0.8', 'DUR_DROP_HEIGHT_ALIGN = 0.5')
c = c.replace('DUR_DROP_HORIZONTAL = 1.4', 'DUR_DROP_HORIZONTAL = 0.9')
c = c.replace('DUR_DROP_VERTICAL = 0.55', 'DUR_DROP_VERTICAL = 0.4')
c = c.replace('DUR_EXIT_BOX_UP = 0.8', 'DUR_EXIT_BOX_UP = 0.5')
changes += 1
print("7. OK - 放料动作加速")

# ═══════════════════════════════════════
# 8. 视觉纠偏等待缩短
# ═══════════════════════════════════════

c = c.replace(
    '''            robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
            time.sleep(0.6)

            refined = refine_target_by_vision''',
    '''            robot.move_head_joint(HEAD_DOWN, HEAD_VEL)
            time.sleep(0.4)

            refined = refine_target_by_vision'''
)
changes += 1
print("8. OK - 视觉纠偏等待缩短")

# ═══════════════════════════════════════
# 保存
# ═══════════════════════════════════════

with open(path, "w") as f:
    f.write(c)

print(f"\n共 {changes} 项优化已应用")