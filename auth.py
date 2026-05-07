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


def verify_otp(email: str, code: str) -> tuple:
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
    entry["used"] = True
    _save_otps(store)
    return True, "ok"


# ─────────────────────────────────────────────
# SEND OTP VIA EMAIL
# ─────────────────────────────────────────────

def send_otp_email(email: str, code: str) -> bool:
    """
    Send the OTP code to the user's email via Gmail SMTP.
    Returns True if sent successfully, False otherwise.
    """
    sender   = os.environ.get("MAIL_SENDER", "")
    password = os.environ.get("MAIL_PASSWORD", "")

    if not sender or not password:
        print(f"[auth] SMTP not configured. OTP for {email}: {code}")
        return False

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = "MindTrack — Password Reset Code"
        msg["From"]    = sender
        msg["To"]      = email

        html = f"""
        <div style="font-family:sans-serif;max-width:400px;margin:auto;padding:30px;
                    background:#f8fafc;border-radius:12px;border:1px solid #e2e8f0">
            <h2 style="color:#0B1F3A;margin-bottom:8px">🧠 MindTrack</h2>
            <p style="color:#475569">Your password reset code is:</p>
            <div style="font-size:32px;font-weight:800;letter-spacing:6px;
                        color:#0096B4;text-align:center;padding:20px;
                        background:#fff;border-radius:8px;border:1px solid #e2e8f0;
                        margin:16px 0">{code}</div>
            <p style="color:#64748b;font-size:13px">
                This code expires in <b>10 minutes</b>.<br>
                If you didn't request this, ignore this email.
            </p>
        </div>
        """
        msg.attach(MIMEText(html, "html"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.sendmail(sender, email, msg.as_string())

        print(f"[auth] OTP sent to {email}")
        return True

    except Exception as e:
        print(f"[auth] Failed to send OTP email: {e}")
        return False


# ─────────────────────────────────────────────
# RESET TOKEN (legacy — for link-based reset)
# ─────────────────────────────────────────────

def create_reset_token(email: str) -> str:
    """Generate a reset token (reuses OTP infrastructure)."""
    return generate_otp(email)


def send_reset_email(email: str, token: str) -> bool:
    """Send reset link via email."""
    return send_otp_email(email, token)