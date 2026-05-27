#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, time, cv2, numpy as np, agibot_gdk

COLOR_CAM = agibot_gdk.CameraType.kHeadColor
CAM_TIMEOUT = 1000.0
HEAD_VEL = [0.2, 0.2, 0.2]
SAVE_DIR = "/data/aluminum_raw_capture"

HEAD_POSES = [
    [0.0, 0.0, 0.16],
    [0.0, 0.0, 0.22],
    [0.0, 0.0, 0.30],
    [0.0, 0.0, 0.38],
    [0.16, 0.0, 0.24],
    [-0.16, 0.0, 0.24],
    [0.16, 0.0, 0.34],
    [-0.16, 0.0, 0.34],
]

def decode_color(img):
    if img is None or img.data is None or len(img.data) == 0:
        return None
    if img.encoding == agibot_gdk.Encoding.JPEG:
        return cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)
    if img.encoding == agibot_gdk.Encoding.PNG:
        return cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)
    if img.encoding == agibot_gdk.Encoding.UNCOMPRESSED:
        if img.color_format == agibot_gdk.ColorFormat.RGB:
            arr = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if img.color_format == agibot_gdk.ColorFormat.BGR:
            return np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)
    return None

def flush_camera(camera, n=4):
    for _ in range(n):
        try:
            camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
        except Exception:
            pass
        time.sleep(0.08)

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
        print("GDK 初始化失败")
        return

    robot = None
    camera = None

    try:
        robot = agibot_gdk.Robot()
        time.sleep(2)
        camera = agibot_gdk.Camera()
        time.sleep(3)

        print("G2 原始图片采集")
        print("每次回车：按 8 个头部角度各拍 1 张")
        print("输入 q 回车退出")

        batch = 0

        while True:
            cmd = input("\n摆好料架状态后，回车拍一组；q退出：").strip().lower()
            if cmd == "q":
                break

            batch += 1

            for i, hp in enumerate(HEAD_POSES):
                print(f"角度 {i+1}/8: {hp}")
                robot.move_head_joint(hp, HEAD_VEL)
                time.sleep(1.0)

                flush_camera(camera)

                img = camera.get_latest_image(COLOR_CAM, CAM_TIMEOUT)
                bgr = decode_color(img)

                if bgr is None:
                    print("取图失败")
                    continue

                ts = int(time.time() * 1000)
                path = f"{SAVE_DIR}/raw_b{batch:03d}_h{i:02d}_{ts}.jpg"
                cv2.imwrite(path, bgr)
                print("保存:", path)

    finally:
        if robot:
            try:
                robot.move_head_joint([0.0, 0.0, 0.0], HEAD_VEL)
            except Exception:
                pass
        if camera:
            try:
                camera.close_camera()
            except Exception:
                pass
        agibot_gdk.gdk_release()
        print("GDK 已释放")

if __name__ == "__main__":
    main()
