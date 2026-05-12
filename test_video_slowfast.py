import cv2
import torch
import numpy as np
import collections
import time
import os
import threading
import smtplib
from email.message import EmailMessage
from ultralytics import YOLO
from torchvision.models.video import r3d_18

# ===================== CONFIG =====================
FRAME_BUFFER_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VIDEO_PATH = "sample5 (Fruit).mp4"

SNAPSHOT_DIR = "data/snapshots"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

VIOLENCE_THRESHOLD = 0.85
REQUIRED_CONSECUTIVE = 2
SNAPSHOT_COUNT = 4

# Speed control
SLOWFAST_INTERVAL = 2

EMAIL_SENT = False

# ===================== EMAIL CONFIG =====================
EMAIL_FROM = "psvmajorproject.2026@gmail.com"
EMAIL_TO = "psvmajorproject.2026@gmail.com"
EMAIL_APP_PASSWORD = "prqyhlsnlrxgakkw"

# ===================== EMAIL FUNCTION =====================
def send_email_alert(snapshot_paths):
    try:
        print("📧 Connecting to SMTP...")

        msg = EmailMessage()
        msg["Subject"] = "🚨 ALERT: Weaponized Violence Detected"
        msg["From"] = EMAIL_FROM
        msg["To"] = EMAIL_TO
        msg.set_content("Weaponized violence detected by Smart Surveillance System.")

        for path in snapshot_paths:
            with open(path, "rb") as f:
                msg.add_attachment(
                    f.read(),
                    maintype="image",
                    subtype="jpeg",
                    filename=os.path.basename(path)
                )

        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20) as server:
            server.login(EMAIL_FROM, EMAIL_APP_PASSWORD)
            server.send_message(msg)

        print("✅ EMAIL SENT SUCCESSFULLY")

    except Exception as e:
        print("❌ EMAIL ERROR:", e)

# ===================== LOAD MODELS =====================
print("🔄 Loading SlowFast model...")
model = r3d_18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 3)
model.load_state_dict(torch.load("slowfast_best_model.pth", map_location=DEVICE))
model = model.to(DEVICE).eval()
print("✅ SlowFast model loaded")

print("🔄 Loading YOLO model...")
yolo_model = YOLO("yolov8n.pt")
print("✅ YOLO model loaded")

# ===================== BUFFERS =====================
frame_buffer = collections.deque(maxlen=FRAME_BUFFER_SIZE)
violence_counter = 0
frame_count = 0
snapshot_paths = []

# ===================== SLOWFAST =====================
def predict_violence(frames):
    frames_rgb = [
        cv2.cvtColor(cv2.resize(f, (112, 112)), cv2.COLOR_BGR2RGB)
        for f in frames
    ]

    video = torch.from_numpy(np.stack(frames_rgb))
    video = video.permute(0, 3, 1, 2).float() / 255.0
    video = video.unsqueeze(0).permute(0, 2, 1, 3, 4).to(DEVICE)

    with torch.no_grad():
        outputs = model(video)
        probs = torch.softmax(outputs, dim=1)[0]
        return probs[1].item()

# ===================== VIDEO LOOP =====================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("❌ Cannot open video")

print("🎬 Processing video...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_buffer.append(frame)
    frame_count += 1
    weapon_detected = False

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
                    0.6,
                    (0, 255, 255),
                    2
                )

                if label in ["knife", "pistol"]:
                    weapon_detected = True

    # ---------- SLOWFAST ----------
    action_text = "ANALYZING"
    color = (0, 255, 0)

    if len(frame_buffer) == FRAME_BUFFER_SIZE and frame_count % SLOWFAST_INTERVAL == 0:
        prob = predict_violence(list(frame_buffer))

        if prob >= VIOLENCE_THRESHOLD:
            violence_counter += 1
        else:
            violence_counter = 0

        if violence_counter >= REQUIRED_CONSECUTIVE:
            action_text = "VIOLENCE"
            color = (0, 0, 255)
        else:
            action_text = "NON-VIOLENCE"

    cv2.putText(
        frame,
        f"Action: {action_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        3
    )

    # ---------- EMAIL TRIGGER (VISUAL MATCH) ----------
    if action_text == "VIOLENCE" and not EMAIL_SENT:
        snap_path = os.path.join(
            SNAPSHOT_DIR, f"alert_{int(time.time()*1000)}.jpg"
        )
        cv2.imwrite(snap_path, frame)
        snapshot_paths.append(snap_path)

        print(f"📸 Snapshot captured ({len(snapshot_paths)}/{SNAPSHOT_COUNT})")

        if len(snapshot_paths) >= SNAPSHOT_COUNT:
            print("🚨 VIOLENCE CONFIRMED — SENDING EMAIL")

            threading.Thread(
                target=send_email_alert,
                args=(snapshot_paths,),
                daemon=True
            ).start()

            EMAIL_SENT = True

    cv2.imshow("YOLO + SlowFast Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("🏁 Done")
