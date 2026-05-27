import time
import cv2
import numpy as np
import agibot_gdk
from ultralytics import YOLO

SAVE_PATH = "test_result.jpg"

def decode_color(img):
    if img is None or img.data is None or len(img.data) == 0:
        return None
    if img.encoding == agibot_gdk.Encoding.JPEG:
        return cv2.imdecode(np.frombuffer(img.data, np.uint8), cv2.IMREAD_COLOR)
    if img.encoding == agibot_gdk.Encoding.UNCOMPRESSED:
        if img.color_format == agibot_gdk.ColorFormat.RGB:
            arr = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if img.color_format == agibot_gdk.ColorFormat.BGR:
            return np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)
    return None

def main():
    agibot_gdk.gdk_init()
    camera = agibot_gdk.Camera()
    time.sleep(3)

    model = YOLO("weights/aluminum_best.pt")

    img = camera.get_latest_image(agibot_gdk.CameraType.kHeadColor, 1000.0)
    bgr = decode_color(img)
    if bgr is None:
        print("获取彩色图失败")
        agibot_gdk.gdk_release()
        return

    results = model(bgr, conf=0.25)

    det_count = 0
    for r in results:
        names = r.names
        for box in r.boxes:
            cls_id = int(box.cls[0])
            cls_name = names[cls_id]
            conf = float(box.conf[0])
            if cls_name != "aluminum-profile":
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                bgr,
                f"{cls_name} {conf:.2f}",
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
            det_count += 1

    cv2.imwrite(SAVE_PATH, bgr)
    print(f"检测到 {det_count} 个 aluminum-profile")
    print(f"结果已保存到 {SAVE_PATH}")

    try:
        camera.close_camera()
    except:
        pass
    agibot_gdk.gdk_release()

if __name__ == "__main__":
    main()