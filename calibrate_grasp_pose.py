import agibot_gdk, time, sys, tty, termios

agibot_gdk.gdk_init()
robot = agibot_gdk.Robot(); time.sleep(2)
tf = agibot_gdk.TF(); time.sleep(1)

JOINTS_L = ["idx21_arm_l_joint1","idx22_arm_l_joint2","idx23_arm_l_joint3",
            "idx24_arm_l_joint4","idx25_arm_l_joint5","idx26_arm_l_joint6",
            "idx27_arm_l_joint7"]

step = 0.05
speed = 0.3
joint_idx = 0

def get_positions():
    states = robot.get_joint_states()
    positions = []
    for name in JOINTS_L:
        for s in states["states"]:
            if s["name"] == name:
                positions.append(s["motor_position"])
                break
    return positions

def move_joint(positions, idx, delta):
    positions[idx] += delta
    req = agibot_gdk.JointControlReq()
    req.life_time = 2.0
    req.joint_names = [JOINTS_L[idx]]
    req.joint_positions = [positions[idx]]
    req.joint_velocities = [speed]
    robot.joint_control_request(req)
    return positions

def print_status(positions):
    t = tf.get_tf_from_base_link("arm_l_end_link")
    print(f"\r  关节{joint_idx}({JOINTS_L[joint_idx]}): {positions[joint_idx]:.4f}  "
          f"末端: ({t.translation.x:.3f},{t.translation.y:.3f},{t.translation.z:.3f})  "
          f"四元数: ({t.rotation.x:.4f},{t.rotation.y:.4f},{t.rotation.z:.4f},{t.rotation.w:.4f})  ", end="")

print("=" * 60)
print("  左手抓取姿态标定")
print("=" * 60)
print("  w/s : 当前关节 正转/反转")
print("  a/d : 切换关节 (0-6)")
print("  +/- : 调整步长")
print("  p   : 打印当前完整数据（用于复制到代码）")
print("  q   : 退出")
print("=" * 60)
print()
print("  目标：把左手夹爪移到能夹住下排铝型条的位置")
print("  夹爪应该正好包住铝型条，方向是能向上提起的")
print()

positions = get_positions()
print(f"  当前关节角度: {[f'{p:.4f}' for p in positions]}")

fd = sys.stdin.fileno()
old = termios.tcgetattr(fd)
try:
    tty.setraw(fd)
    while True:
        ch = sys.stdin.read(1)
        if ch == 'q' or ch == 'Q':
            break
        elif ch == 'w' or ch == 'W':
            positions = move_joint(positions, joint_idx, step)
            time.sleep(0.3)
            print_status(positions)
        elif ch == 's' or ch == 'S':
            positions = move_joint(positions, joint_idx, -step)
            time.sleep(0.3)
            print_status(positions)
        elif ch == 'a' or ch == 'A':
            joint_idx = (joint_idx - 1) % 7
            print(f"\n  切换到关节 {joint_idx}: {JOINTS_L[joint_idx]}")
        elif ch == 'd' or ch == 'D':
            joint_idx = (joint_idx + 1) % 7
            print(f"\n  切换到关节 {joint_idx}: {JOINTS_L[joint_idx]}")
        elif ch == '+':
            step = min(0.2, step + 0.01)
            print(f"\n  步长: {step:.3f}")
        elif ch == '-':
            step = max(0.01, step - 0.01)
            print(f"\n  步长: {step:.3f}")
        elif ch == 'p' or ch == 'P':
            positions = get_positions()
            t = tf.get_tf_from_base_link("arm_l_end_link")
            print(f"\n\n{'='*60}")
            print(f"  === 复制以下数据到代码 ===")
            print(f"  关节角度: [{', '.join(f'{p:.4f}' for p in positions)}]")
            print(f"  末端位置: [{t.translation.x:.4f}, {t.translation.y:.4f}, {t.translation.z:.4f}]")
            print(f"  四元数:   [{t.rotation.x:.4f}, {t.rotation.y:.4f}, {t.rotation.z:.4f}, {t.rotation.w:.4f}]")
            print(f"{'='*60}\n")
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
    # 最终打印
    positions = get_positions()
    t = tf.get_tf_from_base_link("arm_l_end_link")
    print(f"\n\n{'='*60}")
    print(f"  最终数据：")
    print(f"  关节角度: [{', '.join(f'{p:.4f}' for p in positions)}]")
    print(f"  末端位置: [{t.translation.x:.4f}, {t.translation.y:.4f}, {t.translation.z:.4f}]")
    print(f"  四元数:   [{t.rotation.x:.4f}, {t.rotation.y:.4f}, {t.rotation.z:.4f}, {t.rotation.w:.4f}]")
    print(f"{'='*60}")

agibot_gdk.gdk_release()
