import os
import smtplib
from dotenv import load_dotenv
from email.message import EmailMessage
from datetime import datetime

load_dotenv()

def send_email(event_name, attachments=None):
    """
    Sends an email alert with timestamp, message, and snapshot attachments.
    attachments: List of file paths (e.g., saved frames)
    """

    recipients = os.getenv("ALERT_TO_EMAILS") or os.getenv("ALERT_EMAILS")
    sender = os.getenv("SMTP_USER")

    if not recipients:
        print("❌ No recipient email found in .env file!")
        return

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    subject = f"⚠ Security Alert: {event_name}"
    body = f"""
    🚨 Suspicious/Violent Activity Detected!

    📌 Event: {event_name}
    📅 Time: {timestamp}

    Snapshot(s) are attached for review.

    Stay Safe,  
    Smart Security System
    """

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = recipients
    msg["Subject"] = subject
    msg.set_content(body)

    # Attach snapshots
    if attachments:
        for file in attachments:
            try:
                with open(file, "rb") as f:
                    msg.add_attachment(
                        f.read(),
                        maintype="image",
                        subtype="jpeg",
                        filename=os.path.basename(file),
                    )
                    print(f"📎 Attached snapshot: {file}")
            except Exception as e:
                print(f"⚠ Attachment failed: {file} ({e})")

    try:
        with smtplib.SMTP(os.getenv("SMTP_HOST"), int(os.getenv("SMTP_PORT", 587))) as s:
            s.starttls()
            s.login(sender, os.getenv("SMTP_PASS"))
            s.send_message(msg)
            print(f"📩 Email sent successfully to {recipients}")
    except Exception as e:
        print("❌ Email failed:", e)
