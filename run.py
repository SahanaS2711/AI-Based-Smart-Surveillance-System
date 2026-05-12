# ===================== IMPORTS =====================
import os
import cv2
import time
import warnings
import numpy as np
import torch
import torch.nn.functional as F

from datetime import datetime
from collections import deque
from flask import Flask, Response, render_template, request, redirect, url_for, session
from dotenv import load_dotenv
from ultralytics import YOLO
from pytorchvideo.models.hub import slowfast_r50

# ===================== GLOBAL STATE =====================
current_action = "NON-VIOLENCE"
current_action_score = 0.0

# ===================== BASIC SETUP =====================
warnings.simplefilter(action="ignore", category=FutureWarning)
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "defaultsecret")

# ===================== PATHS =====================
SNAPSHOT_DIR = os.getenv("SNAPSHOT_DIR", "static/snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# ===================== MODELS =====================
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH")
yolo_model = YOLO(YOLO_MODEL_PATH)
print("✅ YOLO classes:", yolo_model.names)

device = "cuda" if torch.cuda.is_available() else "cpu"
slowfast = slowfast_r50(pretrained=True).to(device).eval()

# ===================== ALERT STATE =====================
alert_log = []
event_last_time = 0
ALERT_COOLDOWN = 45  # seconds

# ===================== SLOWFAST CONFIG =====================
CLIP_LEN = 32
VIOLENCE_THRESHOLD = 0.95
VIOLENCE_FRAMES_REQUIRED = 2

clip_frames = deque(maxlen=CLIP_LEN)
violence_counter = 0

# ===================== ALERT FUNCTION =====================
def notify_alert(message):
    alert_log.append({
        "message": message,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    })
    print("🚨 ALERT:", message)

# ===================== SLOWFAST ANALYSIS =====================
def analyze_clip(frames):
    clip = np.stack(frames)
    clip = torch.from_numpy(clip).permute(3, 0, 1, 2).float() / 255.0

    fast = clip
    slow = F.interpolate(
        clip.unsqueeze(0),
        scale_factor=(0.25, 1, 1),
        mode="trilinear",
        align_corners=False
    ).squeeze(0)

    inputs = [slow.unsqueeze(0).to(device), fast.unsqueeze(0).to(device)]

    with torch.no_grad():
        out = slowfast(inputs)
        prob = torch.softmax(out, dim=1).max().item()

    return prob >= VIOLENCE_THRESHOLD, prob

# ===================== VIDEO STREAM =====================
def generate_frames():
    global current_action, current_action_score, event_last_time, violence_counter

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("❌ Camera not accessible")

    clip_frames.clear()
    violence_counter = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ---------------- YOLO ----------------
        results = yolo_model(rgb)
        weapon_detected = False
        weapon_label = None

        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = yolo_model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label.upper()} {conf:.2f}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2
            )

            if label in ["knife", "pistol"] and conf > 0.5:
                weapon_detected = True
                weapon_label = label

        # ---------------- SLOWFAST ----------------
        clip_frames.append(rgb)

        if len(clip_frames) == CLIP_LEN:
            violence, score = analyze_clip(list(clip_frames))
            clip_frames.clear()

            if violence and score > VIOLENCE_THRESHOLD:
                violence_counter += 1
            else:
                violence_counter = 0

            if violence_counter >= VIOLENCE_FRAMES_REQUIRED:
                current_action = "VIOLENCE"
            else:
                current_action = "NON-VIOLENCE"

            current_action_score = score

        # ---------------- ACTION LABEL ----------------
        color = (0, 0, 255) if current_action == "VIOLENCE" else (0, 255, 0)
        cv2.rectangle(frame, (10, 10), (350, 60), color, -1)
        cv2.putText(
            frame,
            f"ACTION: {current_action}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 0, 0),
            3
        )

        # ---------------- FINAL ALERT ----------------
        now = time.time()
        if weapon_detected and current_action == "VIOLENCE":
            cv2.putText(
                frame,
                "⚠️ ALERT: WEAPON + VIOLENCE",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                3
            )

            if now - event_last_time > ALERT_COOLDOWN:
                event_last_time = now
                notify_alert(f"{weapon_label} + Violence")

                cv2.imwrite(
                    os.path.join(SNAPSHOT_DIR, f"alert_{int(time.time())}.jpg"),
                    frame
                )

        # ---------------- STREAM ----------------
        ret, buffer = cv2.imencode(".jpg", frame)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buffer.tobytes() + b"\r\n"
        )

    cap.release()

# ===================== ROUTES =====================
@app.route("/")
def home():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        if request.form["username"] == "admin" and request.form["password"] == "admin":
            session["admin"] = True
            return redirect(url_for("dashboard"))
    return render_template("login.html")

@app.route("/dashboard")
def dashboard():
    if "admin" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html", alerts=alert_log)

@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# ===================== MAIN =====================
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
