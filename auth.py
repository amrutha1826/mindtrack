"""
auth.py
───────
Handles:
  - Basic login (legacy)
  - OTP generation & email sending for password recovery
  - OTP verification & password reset

Requires in .env:
  MAIL_SENDER   = your Gmail address         e.g. yourapp@gmail.com
  MAIL_PASSWORD = Gmail App Password         (NOT your normal Gmail password)

How to get a Gmail App Password:
  1. Go to myaccount.google.com → Security → 2-Step Verification (enable it)
  2. Then go to myaccount.google.com/apppasswords
  3. Create one for "Mail" → copy the 16-char password → put it in .env
"""

import os
import json
import random
import smtplib
import string
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from database import get_conn

# ─────────────────────────────────────────────
# OTP STORE  (file-based, no extra DB needed)
# ─────────────────────────────────────────────
OTP_FILE = os.path.join("data", "otp_store.json")


def _load_otps() -> dict:
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(OTP_FILE):
        return {}
    try:
        with open(OTP_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_otps(store: dict):
    os.makedirs("data", exist_ok=True)
    with open(OTP_FILE, "w") as f:
        json.dump(store, f, indent=2)


# ─────────────────────────────────────────────
# LEGACY LOGIN
# ─────────────────────────────────────────────

def login_user(email, password):
    conn = get_conn()
    c = conn.cursor()
    c.execute(
        "SELECT * FROM users WHERE email=? AND password=?",
        (email, password)
    )
    user = c.fetchone()
    conn.close()
    return user


# ─────────────────────────────────────────────
# OTP — GENERATE & SEND
# ─────────────────────────────────────────────

def generate_otp(email: str) -> str:
    """
    Generate a 6-digit OTP for the given email, store it
    with a 10-minute expiry, and return the code.
    """
    code = "".join(random.choices(string.digits, k=6))
    store = _load_otps()

    # Remove any old OTP for this email
    store.pop(email, None)

    store[email] = {
        "code":    code,
        "expires": (datetime.now() + timedelta(minutes=10)).isoformat(),
        "used":    False,
    }
    _save_otps(store)
    return code


def verify_otp(email: str, code: str) -> tuple[bool, str]:
    """
    Check the OTP for this email.
    Returns (True, "ok") on success.
    Returns (False, reason) on failure.
    """
    store = _load_otps()
    entry = store.get(email)

    if not entry:
        return False, "No code was sent to this email. Request a new one."

    if entry.get("used"):
        return False, "This code has already been used. Request a new one."

    if datetime.now() > datetime.fromisoformat(entry["expires"]):
        store.pop(email, None)
        _save_otps(store)
        return False, "Code has expired. Request a new one."

    if entry["code"] != code.strip():
        return False, "Incorrect code. Please try again."

    # Mark as used
    store[email]["used"] = True
    _save_otps(store)
    return True, "ok"


def send_otp_email(to_email: str, code: str) -> tuple[bool, str]:
    """
    Send the OTP code to `to_email` via Gmail SMTP.
    Returns (True, "") on success or (False, error_message) on failure.

    Set these in your .env:
      MAIL_SENDER   = yourapp@gmail.com
      MAIL_PASSWORD = xxxx xxxx xxxx xxxx   (Gmail App Password)
    """
    sender   = os.environ.get("MAIL_SENDER", "")
    password = os.environ.get("MAIL_PASSWORD", "")

    if not sender or not password:
        return False, "MAIL_SENDER or MAIL_PASSWORD not set in .env"

    # Build HTML email
    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:480px;margin:auto;
                background:#0d1225;color:#eef2ff;border-radius:12px;
                padding:32px;border:1px solid rgba(255,255,255,0.08)">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:24px">
        <div style="width:36px;height:36px;background:linear-gradient(135deg,#0099cc,#818cf8);
                    border-radius:10px;display:flex;align-items:center;justify-content:center;
                    font-size:18px">🧠</div>
        <span style="font-size:22px;font-weight:800;
                     background:linear-gradient(90deg,#00d4ff,#818cf8);
                     -webkit-background-clip:text;-webkit-text-fill-color:transparent">MindTrack</span>
      </div>
      <h2 style="margin:0 0 8px;font-size:20px">Password Recovery</h2>
      <p style="color:#7a8799;font-size:14px;margin:0 0 24px">
        Your 6-digit recovery code is:
      </p>
      <div style="background:#131929;border:1px solid rgba(0,212,255,0.2);
                  border-radius:10px;padding:20px;text-align:center;margin-bottom:24px">
        <span style="font-size:38px;font-weight:900;letter-spacing:12px;
                     color:#00d4ff;font-family:monospace">{code}</span>
      </div>
      <p style="color:#7a8799;font-size:13px;margin:0">
        This code expires in <strong style="color:#eef2ff">10 minutes</strong>.<br>
        If you didn't request this, ignore this email.
      </p>
    </div>
    """

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"MindTrack — Your recovery code: {code}"
    msg["From"]    = sender
    msg["To"]      = to_email
    msg.attach(MIMEText(html, "html"))

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.sendmail(sender, to_email, msg.as_string())
        return True, ""
    except smtplib.SMTPAuthenticationError:
        return False, "Gmail authentication failed. Check MAIL_SENDER and MAIL_PASSWORD in .env"
    except Exception as e:
        return False, str(e)