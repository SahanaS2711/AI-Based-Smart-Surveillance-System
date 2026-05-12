AI-Based Smart Surveillance System for Real-Time Violence and Weapon Detection
Overview
This project is an AI-powered smart surveillance system that automatically detects violent activities and weaponized threats in real time using Computer Vision and Deep Learning techniques. It integrates YOLOv8 for weapon detection and an R3D-18 (SlowFast-inspired) model for violence detection. When both models confirm a threat, the system captures evidence snapshots, sends email alerts, logs the incident, and displays alerts in a Flask-based dashboard.
Key Features
• Real-time violence detection
• Real-time weapon detection
• Fusion of object detection and action recognition
• Automatic email alerts with snapshot evidence
• Live web dashboard for monitoring
• Alert history logging
• Snapshot storage for forensic analysis
Technologies Used
Python, PyTorch, Torchvision, Ultralytics YOLOv8, OpenCV, Flask, NumPy, python-dotenv, SMTP (Gmail).
Dataset
The violence detection dataset contains three classes: NonViolence, Violence, and Weaponized. A custom annotated image dataset was used to train YOLOv8 for weapon detection (knife and pistol).
Model Details
YOLOv8 is used for real-time object detection to identify weapons. R3D-18 (SlowFast-inspired) is used for video action recognition to classify video clips as NonViolence, Violence, or Weaponized.
Performance
Training accuracy reached approximately 97–98%, validation accuracy reached 99–100%, and overall system accuracy is approximately 97%.
Alert Logic
Alerts are triggered when violence probability exceeds the threshold, the event is confirmed in consecutive clips, and optionally when a weapon is detected. The system captures multiple snapshots and sends an email alert.
Web Dashboard
The Flask dashboard provides secure login, live video streaming, action labels, and alert history visualization.
Project Implementation
Installation
1.	Clone the Repository
              git clone <repository-url>
cd Final_Project
2.	Create Virtual Environment
              python -m venv .venv
         3. Activate Virtual Environment
•	Windows - .venv\Scripts\activate
•	Linux/Mac - source .venv/bin/activate

4.	Install Dependencies
         pip install -r requirements.txt

Running the Project
1.	Launch Flask Dashboard
python run.py
2.	Open in browser:
http://127.0.0.1:5000
3.	Real-Time Webcam Testing
python real_time_slowfast.py
4.	Sample Video Testing
python test_video_slowfast.py	
Performance Summary
•	Overall System Accuracy: ~97%
•	Validation Accuracy: up to 100%
•	Real-Time Detection: Supported
•	Low Latency Inference
•	Robust False Positive Control
NOTE: The trained model can be downloaded separately
Applications
Public surveillance, educational institutions, transportation hubs, banks, shopping malls, and smart city infrastructure.
Advantages
Automated monitoring, real-time detection, reduced human fatigue, immediate notifications, and evidence preservation.
Future Enhancements
Multi-camera support, SMS/WhatsApp alerts, cloud deployment, mobile application, and face recognition integration.

        


