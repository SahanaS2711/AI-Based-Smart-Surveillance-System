import cv2
import torch
import numpy as np
import collections
import time
import os
from ultralytics import YOLO
from slowfast_model import load_slowfast_model
from app.alert.email_test import send_email

# ------------ CONFIGS --------------
FRAME_BUFFER_SIZE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SNAPSHOT_DIR = "data/snapshots"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

VIOLENCE_CONFIRM_FRAMES = 2     # stability check
SNAPSHOT_COUNT = 4              # 3–4 snapshots
FRAME_SKIP = 2                  # speed optimization

# ------------ LOAD MODELS -----------
print("🔄 Loading SlowFast model...")
model = load_slowfast_model("models/slowfast_best_model.pth")
model.to(DEVICE).eval()
print("✅ SlowFast model loaded")

print("🔄 Loading YOLO model...")
yolo_model = YOLO("yolov8n.pt")
print("✅ YOLO model loaded")

CLASSES = ["NonViolence", "Violence", "Weaponized"]

# ------------ SLOWFAST -------------
def predict_action(model, frame_buffer):
    if len(frame_buffer) < FRAME_BUFFER_SIZE:
        return "Processing"

    clip = np.array(frame_buffer)[..., ::-1]  # BGR → RGB

    frames = [
        torch.from_numpy(cv2.resize(f, (128, 128)))
        .permute(2, 0, 1)
        .float() / 255.0
        for f in clip
    ]

    video_tensor = (
        torch.stack(frames)
        .permute(1, 0, 2, 3)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.inference_mode():
        out = model(video_tensor)
        pred = torch.argmax(out, dim=1).item()

    return CLASSES[pred]

# ------------ MAIN LOOP -------------
def start_detection():
    print("🎥 Starting webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("❌ Could not access camera")

    frame_buffer = collections.deque(maxlen=FRAME_BUFFER_SIZE)

    violence_counter = 0
    email_sent = False
    snapshot_paths = []

    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % FRAME_SKIP != 0:
            continue

        # ---------- YOLO ----------
        results = yolo_model(frame)
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = yolo_model.names[cls]

                if conf > 0.5:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(
                        frame,
                        f"{label.upper()} {conf:.2f}",
                        (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

        # ---------- SLOWFAST ----------
        frame_buffer.append(frame)
        action = predict_action(model, frame_buffer)

        if action == "Violence":
            violence_counter += 1
        else:
            violence_counter = 0

        if violence_counter >= VIOLENCE_CONFIRM_FRAMES:
            action_text = "VIOLENCE"
            color = (0, 0, 255)
        else:
            action_text = "NON-VIOLENCE"
            color = (0, 255, 0)

        cv2.putText(
            frame,
            f"Action: {action_text}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        # ---------- EMAIL + SNAPSHOTS ----------
        if action_text == "VIOLENCE" and not email_sent:
            print("🚨 VIOLENCE CONFIRMED — CAPTURING SNAPSHOTS")

            snap_path = os.path.join(
                SNAPSHOT_DIR, f"alert_{int(time.time()*1000)}.jpg"
            )
            cv2.imwrite(snap_path, frame)
            snapshot_paths.append(snap_path)

            if len(snapshot_paths) >= SNAPSHOT_COUNT:
                print("📧 SENDING EMAIL WITH SNAPSHOTS")

                send_email(
                    event_name="Visual Violence Detected",
                    attachments=snapshot_paths
                )

                email_sent = True   # SEND ONLY ONCE

        cv2.imshow("Real-Time Surveillance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("🏁 Detection stopped")

# ------------ START -------------
if __name__ == "__main__":
    start_detection()
