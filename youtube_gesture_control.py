"""以手勢透過 YouTube 快捷鍵控制播放。"""

from __future__ import annotations

import os
import sys
import time
import urllib.request
from pathlib import Path

try:
    import cv2
    import mediapipe as mp
    import pyautogui
except ImportError as error:
    package = error.name or "必要套件"
    raise SystemExit(
        f"找不到 {package}。請先啟用 iem_python 環境並安裝 README.md 中列出的套件。"
    ) from error


WINDOW_NAME = "YouTube Gesture Control"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = Path.home() / ".mediapipe" / "models" / "hand_landmarker.task"

ILY = "I LOVE YOU"
POINTING_UP = "POINTING UP"
THUMBS_UP = "THUMBS UP"
THUMBS_DOWN = "THUMBS DOWN"
NO_HAND = "NO HAND"
UNKNOWN = "UNKNOWN GESTURE"

GESTURE_NAMES = {
    ILY: "I LOVE YOU",
    POINTING_UP: "POINTING UP",
    THUMBS_UP: "THUMBS UP",
    THUMBS_DOWN: "THUMBS DOWN",
    NO_HAND: "NO HAND",
    UNKNOWN: "UNKNOWN",
}

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (17, 0),
)

STABLE_FRAMES = 5


def ensure_model() -> Path:
    """下載並快取 MediaPipe Hand Landmarker 模型。"""
    if MODEL_PATH.exists():
        return MODEL_PATH

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    download_path = MODEL_PATH.with_suffix(".task.download")
    print("第一次執行，正在下載手部辨識模型……")
    try:
        urllib.request.urlretrieve(MODEL_URL, download_path)
        download_path.replace(MODEL_PATH)
    except Exception as error:
        if download_path.exists():
            download_path.unlink()
        raise RuntimeError(
            "手部辨識模型下載失敗，請確認網路可連線至 Google Storage。"
        ) from error
    return MODEL_PATH


def classify_gesture(landmarks: list, width: int, height: int) -> str:
    """依 MediaPipe 的 21 個手部關鍵點辨識指定手勢。"""
    points = [(point.x * width, point.y * height) for point in landmarks]

    def distance(first: int, second: int) -> float:
        x1, y1 = points[first]
        x2, y2 = points[second]
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

    # 手指伸直時，指尖通常比 PIP 關節更遠離手腕；用距離而非畫面上下
    # 位置判斷，讓手掌稍微傾斜時仍能辨識。
    def finger_extended(pip: int, tip: int) -> bool:
        return distance(0, tip) > distance(0, pip) * 1.12

    index_up = finger_extended(6, 8)
    middle_up = finger_extended(10, 12)
    ring_up = finger_extended(14, 16)
    pinky_up = finger_extended(18, 20)

    # 拇指伸展時，指尖會比 IP 關節離食指掌指關節更遠。
    thumb_up = distance(4, 5) > distance(3, 5) * 1.12

    # I love you：拇指、食指、小指伸展，中指、無名指收起。
    if thumb_up and index_up and not middle_up and not ring_up and pinky_up:
        return ILY

    # 拇指單獨伸展，並依拇指尖相對於拇指根部的上下方向區分。
    if thumb_up and not any((index_up, middle_up, ring_up, pinky_up)):
        thumb_tip_y = points[4][1]
        thumb_base_y = points[2][1]
        if thumb_tip_y < thumb_base_y:
            return THUMBS_UP
        if thumb_tip_y > thumb_base_y:
            return THUMBS_DOWN

    # 食指伸展、其餘三指收起；拇指位置不作限制以容忍不同握法。
    if index_up and not middle_up and not ring_up and not pinky_up:
        return POINTING_UP

    return UNKNOWN


class GestureStabilizer:
    """要求手勢連續出現數幀才回報，並以手勢轉換避免長按重複觸發。"""

    def __init__(self, stable_frames: int = STABLE_FRAMES) -> None:
        self.stable_frames = stable_frames
        self.candidate: str | None = None
        self.candidate_count = 0
        self.stable_gesture: str | None = None

    def update(self, gesture: str) -> str | None:
        if gesture == self.candidate:
            self.candidate_count += 1
        else:
            self.candidate = gesture
            self.candidate_count = 1

        if (
            self.candidate_count >= self.stable_frames
            and self.stable_gesture != gesture
        ):
            self.stable_gesture = gesture
            if gesture not in (NO_HAND, UNKNOWN):
                return gesture
        return None


def draw_status(
    frame,
    gesture: str,
    control_enabled: bool,
    last_action: str,
) -> None:
    """在攝影機畫面左下角繪製手勢、控制狀態與最近動作。"""
    height, width = frame.shape[:2]
    state = "ON" if control_enabled else "OFF"
    lines = [
        (f"Gesture: {GESTURE_NAMES.get(gesture, gesture)}", (255, 255, 255)),
        (
            f"YouTube control: {state}",
            (90, 240, 90) if control_enabled else (120, 170, 255),
        ),
        (f"Last action: {last_action}", (220, 220, 220)),
        ("Focus Chrome for keys | Close window to quit", (200, 200, 200)),
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    padding = 12
    line_height = 24
    panel_width = max(
        cv2.getTextSize(text, font, font_scale, thickness)[0][0]
        for text, _ in lines
    ) + padding * 2
    panel_width = min(panel_width, width - 1)
    panel_height = line_height * len(lines) + padding * 2
    left = 8
    top = max(0, height - panel_height - 8)

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (left, top),
        (min(width - 1, left + panel_width), height - 1),
        (20, 20, 20),
        -1,
    )
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    for index, (text, color) in enumerate(lines):
        baseline = top + padding + (index + 1) * line_height - 5
        cv2.putText(
            frame,
            text,
            (left + padding, baseline),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )


def draw_hand(frame, landmarks) -> None:
    height, width = frame.shape[:2]
    points = [
        (
            min(max(int(point.x * width), 0), width - 1),
            min(max(int(point.y * height), 0), height - 1),
        )
        for point in landmarks
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (70, 220, 90), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 4, (40, 180, 255), -1, cv2.LINE_AA)


def main() -> None:
    pyautogui.PAUSE = 0.02
    model_path = ensure_model()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    camera_backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camera = cv2.VideoCapture(0, camera_backend)
    if not camera.isOpened():
        camera.release()
        cv2.destroyAllWindows()
        raise RuntimeError("無法開啟攝影機，請確認攝影機已連接且未被其他程式使用。")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    stabilizer = GestureStabilizer()
    control_enabled = False
    last_action = "None"
    last_timestamp_ms = -1
    print("手勢控制已啟動。請讓 Chrome 的 YouTube 頁面保持作用中。按 Q 結束。")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()
                if not success:
                    print("無法讀取攝影機畫面，程式即將結束。")
                    break

                # 鏡像畫面較符合使用者照鏡子的操作方式。
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = max(
                    time.monotonic_ns() // 1_000_000,
                    last_timestamp_ms + 1,
                )
                last_timestamp_ms = timestamp_ms
                results = landmarker.detect_for_video(mp_image, timestamp_ms)

                hand_landmarks = (
                    results.hand_landmarks[0] if results.hand_landmarks else None
                )
                if hand_landmarks is None:
                    detected_gesture = NO_HAND
                else:
                    draw_hand(frame, hand_landmarks)
                    detected_gesture = classify_gesture(
                        hand_landmarks, width, height
                    )

                gesture_event = stabilizer.update(detected_gesture)
                if gesture_event == ILY:
                    control_enabled = not control_enabled
                    last_action = "Control ON" if control_enabled else "Control OFF"
                    print(f"YouTube 控制{'已啟用' if control_enabled else '已取消'}。")
                elif control_enabled and gesture_event == POINTING_UP:
                    pyautogui.press("k")
                    last_action = "k - play / pause"
                    print("已送出 k：播放／暫停")
                elif control_enabled and gesture_event == THUMBS_UP:
                    pyautogui.press("right")
                    last_action = "Right - forward 5s"
                    print("已送出 Right：快轉 5 秒")
                elif control_enabled and gesture_event == THUMBS_DOWN:
                    pyautogui.press("left")
                    last_action = "Left - rewind 5s"
                    print("已送出 Left：倒轉 5 秒")

                draw_status(frame, detected_gesture, control_enabled, last_action)
                cv2.imshow(WINDOW_NAME, frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError) as error:
        print(f"程式無法啟動：{error}", file=sys.stderr)
