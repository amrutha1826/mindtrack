"""
MindTrack — Flask App (Full Version)
=====================================
Roles:
  admin   → @sastra.edu, can see all mentors & mentees, send notifications to mentors
  mentor  → @sastra.edu, can see own mentees, send notifications, assign tasks/deadlines
  mentee  → @sastra.ac.in, analyze behavior, view tasks/notifications, to-do list

New in this version:
  - Admin role: see all mentors + all mentees system-wide
  - Admin notifications → individual mentor or all mentors
  - Mentor notifications → individual mentee or all mentees (under them)
  - Mentor tasks/deadlines → like Google Classroom (due date, title, description)
  - Mentee to-do list: tasks from mentor + personal tasks
  - Task status: pending / completed / overdue (auto-checked)
  - Notification inbox for mentees (unread badge)
  - Notification inbox for mentors (from admin)
"""
from dotenv import load_dotenv
load_dotenv()
from flask import Flask, render_template, request, jsonify, session, abort, redirect, url_for, send_file
from functools import wraps
import json, os, re
from datetime import datetime, timedelta

from history_manager import (
    save_session,
    get_history_summary,
    get_study_ratio_sequence,
    get_full_history,
    get_all_mentees_summary,
    get_daily_bars,
    get_today_session_count,
)

# ─────────────────────────────────────────────────────────────
# REAL AI ENGINE — LLM + RAG + LSTM
# Loaded at module level so it works even with Flask debug reloader.
# ─────────────────────────────────────────────────────────────
import sys as _sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in _sys.path:
    _sys.path.insert(0, _HERE)

_AI_ENGINE    = None
_AI_AVAILABLE = False

def _load_ai_engine():
    global _AI_ENGINE, _AI_AVAILABLE
    model_path     = os.path.join(_HERE, "models", "llm_model_best.pt")
    tokenizer_path = os.path.join(_HERE, "models", "tokenizer.pkl")
    rag_path       = os.path.join(_HERE, "rag",    "rag_index.pkl")
    lstm_path      = os.path.join(_HERE, "models", "lstm_trend.pt")

    print("\n" + "="*60)
    print("  MindTrack — Loading AI Engine")
    print("="*60)
    missing = []
    for label, path in [("LLM model",  model_path),
                         ("Tokenizer",  tokenizer_path),
                         ("RAG index",  rag_path)]:
        exists = os.path.exists(path)
        print(f"  {'✓' if exists else '✗'} {label}: {path}")
        if not exists:
            missing.append(path)
    lstm_ok = os.path.exists(lstm_path)
    print(f"  {'✓' if lstm_ok else '○'} LSTM trend: {lstm_path} {'(optional)' if not lstm_ok else ''}")
    if missing:
        print(f"\n  ⚠  AI disabled — {len(missing)} file(s) missing. Run steps 1–5 first.")
        print("="*60 + "\n")
        return
    try:
        from step6_inference import InsightEngine
        _AI_ENGINE = InsightEngine(
            model_path     = model_path,
            tokenizer_path = tokenizer_path,
            rag_path       = rag_path,
            lstm_path      = lstm_path if lstm_ok else None,
        )
        _AI_AVAILABLE = True
        print("  ✅ AI Engine ready — /analyze will use real LLM+RAG")
        print("="*60 + "\n")
    except Exception as _exc:
        import traceback
        print(f"\n  ❌ AI Engine failed to load: {_exc}")
        traceback.print_exc()
        print("="*60 + "\n")

def _ai_generate_insight(context: str) -> str:
    if not _AI_AVAILABLE or _AI_ENGINE is None:
        return ""
    try:
        result = _AI_ENGINE.generate_insight(context, use_rag=True,
                     max_new_tokens=120, temperature=0.75, top_k=40)
        return result.get("insight", "").strip()
    except Exception as _exc:
        print(f"[AI] generate_insight error: {_exc}")
        return ""

def _ai_predict_trend(history: list) -> str:
    if _AI_AVAILABLE and _AI_ENGINE and _AI_ENGINE.lstm and len(history) >= 3:
        try:
            return _AI_ENGINE.lstm.predict_trend(history)
        except Exception:
            pass
    if len(history) >= 2:
        import numpy as _np
        slope = float(_np.polyfit(range(len(history)), history, 1)[0])
        if slope > 0.005:    return "positive"
        elif slope < -0.005: return "negative"
    return "stable"

# Load engine immediately at module import time
# (Works correctly even with Flask debug reloader)
_load_ai_engine()

# ── Try to import Authlib for Google OAuth ──────────────────
try:
    from authlib.integrations.flask_client import OAuth
    _AUTHLIB = True
except ImportError:
    _AUTHLIB = False

# ─────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "mindtrack-super-secret-key-2024")

# ── Google OAuth ──────────────────────────────────────────────
if _AUTHLIB:
    oauth = OAuth(app)
    google = oauth.register(
        name="google",
        client_id=os.environ.get("GOOGLE_CLIENT_ID", ""),
        client_secret=os.environ.get("GOOGLE_CLIENT_SECRET", ""),
        server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
        client_kwargs={
            "scope": "openid email profile",
            "token_endpoint_auth_method": "client_secret_post",
        },
    )

# ─────────────────────────────────────────────────────────────
# DATA FILE PATHS
# ─────────────────────────────────────────────────────────────
USERS_FILE  = "users.json"
NOTIF_FILE  = os.path.join("data", "notifications.json")
TASKS_FILE  = os.path.join("data", "tasks.json")

os.makedirs("data", exist_ok=True)


def _read(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _write(path, obj):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ─────────────────────────────────────────────────────────────
# USERS
# ─────────────────────────────────────────────────────────────
def load_users():
    return _read(USERS_FILE, {})


def save_users(d):
    with open(USERS_FILE, "w") as f:
        json.dump(d, f, indent=2)


def get_users():
    return load_users()


# ─────────────────────────────────────────────────────────────
# AUTH DECORATORS
# ─────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "not_logged_in"}), 401
        return f(*args, **kwargs)
    return decorated


def mentor_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "not_logged_in"}), 401
        if session.get("role") not in ("mentor", "admin"):
            return jsonify({"error": "mentor_only"}), 403
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "not_logged_in"}), 401
        if session.get("role") != "admin":
            return jsonify({"error": "admin_only"}), 403
        return f(*args, **kwargs)
    return decorated


# ─────────────────────────────────────────────────────────────
# SERVE SPA
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    import os
    path = os.path.join(os.path.dirname(__file__), "templates", "student_dashboard.html")
    with open(path, encoding="utf-8") as f:
        return f.read()

# ─────────────────────────────────────────────────────────────
# REGISTER
# ─────────────────────────────────────────────────────────────
@app.route("/register", methods=["POST"])
def register():
    data     = request.json or {}
    user_id  = data.get("user_id",  "").strip().lower()
    password = data.get("password", "").strip()
    name     = data.get("name",     "").strip()
    email    = data.get("email",    "").strip().lower()
    role     = data.get("role",     "mentee").strip().lower()

    if not user_id or not password or not name:
        return jsonify({"error": "Name, user ID and password are all required"}), 400
    if not email or "@" not in email:
        return jsonify({"error": "A valid email address is required"}), 400
    if role not in ("mentor", "mentee", "admin"):
        return jsonify({"error": "role must be mentor or mentee"}), 400
    if len(user_id) < 3:
        return jsonify({"error": "User ID must be at least 3 characters"}), 400

    # Email domain enforcement
    MENTOR_DOMAINS = [
        "@cse.sastra.edu", "@it.sastra.edu", "@maths.sastra.edu",
        "@eie.sastra.edu", "@core.sastra.edu", "@ict.sastra.ac.in",
        "@ece.sastra.edu", "@mca.sastra.edu", "@eee.sastra.edu",
        "@civil.sastra.edu", "@mech.sastra.edu", "@biotech.sastra.edu",
        "@physics.sastra.edu", "@chem.sastra.edu", "@scbt.sastra.edu",
        "@law.sastra.edu", "@education.sastra.edu",
    ]

    def is_mentor_email(e):
        return any(e.endswith(d) for d in MENTOR_DOMAINS)

    if role == "mentee" and not email.endswith("@sastra.ac.in"):
        return jsonify({"error": "Student email must end with @sastra.ac.in"}), 400
    if role in ("mentor", "admin") and not is_mentor_email(email):
        return jsonify({"error": "Mentor/Admin email must be a SASTRA dept email like @cse.sastra.edu, @ece.sastra.edu, @eee.sastra.edu etc."}), 400

    # Password validation
    if len(password) < 8:
        return jsonify({"error": "Password must be at least 8 characters"}), 400
    if not re.search(r"[A-Z]", password):
        return jsonify({"error": "Password must contain at least 1 uppercase letter"}), 400
    if not re.search(r"[a-z]", password):
        return jsonify({"error": "Password must contain at least 1 lowercase letter"}), 400
    if not re.search(r"[0-9]", password):
        return jsonify({"error": "Password must contain at least 1 number"}), 400
    if not re.search(r"[!@#$%^&*()\-_=+\[\]{};:'\",.<>/?\\|~]", password):
        return jsonify({"error": "Password must contain at least 1 special character"}), 400

    users = get_users()
    if user_id in users:
        return jsonify({"error": "That user ID is already taken"}), 409

    for uid2, u2 in users.items():
        if u2.get("email", "").lower() == email:
            return jsonify({"error": "An account with that email already exists"}), 409

    base = {"password": password, "email": email, "role": role, "name": name, "requests": []}
    if role == "mentor":
        base["mentees"] = []
    else:
        base["mentor"] = ""

    users[user_id] = base
    save_users(users)
    return jsonify({"ok": True, "user_id": user_id, "name": name, "role": role})


# ─────────────────────────────────────────────────────────────
# LIST MENTORS (for registration / mentee lookup)
# ─────────────────────────────────────────────────────────────
@app.route("/mentors")
def list_mentors():
    users = get_users()
    return jsonify([
        {"user_id": uid, "name": u["name"]}
        for uid, u in users.items()
        if u["role"] == "mentor"
    ])


# ─────────────────────────────────────────────────────────────
# LOGIN / LOGOUT / ME
# ─────────────────────────────────────────────────────────────
@app.route("/login", methods=["POST"])
def login():
    """Login by user_id + password (kept for backward compat)."""
    data     = request.json or {}
    user_id  = data.get("user_id", "").strip().lower()
    password = data.get("password", "").strip()
    users    = get_users()
    user     = users.get(user_id)
    if not user or user.get("password") != password:
        return jsonify({"error": "invalid_credentials"}), 401
    session["user_id"] = user_id
    session["role"]    = user["role"]
    session["name"]    = user["name"]
    resp = {"user_id": user_id, "role": user["role"], "name": user["name"]}
    if user["role"] == "mentor":
        resp["mentees"] = user.get("mentees", [])
    if user["role"] == "mentee":
        mid = user.get("mentor", "")
        resp["mentor"]      = mid
        resp["mentor_name"] = users.get(mid, {}).get("name", "") if mid else ""
    return jsonify(resp)


@app.route("/login_by_email", methods=["POST"])
def login_by_email():
    """Login by email + password (used by the new login form)."""
    data     = request.json or {}
    email    = data.get("email", "").strip().lower()
    password = data.get("password", "").strip()

    if not email or not password:
        return jsonify({"error": "invalid_credentials"}), 401

    users = get_users()
    matched_uid  = None
    matched_user = None

    # Search by email
    for uid, u in users.items():
        if u.get("email", "").strip().lower() == email:
            matched_uid  = uid
            matched_user = u
            break

    # Fallback: treat input as user_id directly
    if not matched_user and email in users:
        matched_uid  = email
        matched_user = users[email]

    if not matched_user:
        return jsonify({"error": "Invalid email or password."}), 401
    if matched_user.get("password") != password:
        return jsonify({"error": "Invalid email or password."}), 401

    # Role mismatch check
    role_claim = (data.get("role") or "").strip().lower()
    if role_claim and matched_user.get("role", "") != role_claim:
        return jsonify({"error": f"This account is registered as a {matched_user.get('role','user')}, not {role_claim}."}), 403

    session["user_id"] = matched_uid
    session["role"]    = matched_user["role"]
    session["name"]    = matched_user["name"]

    resp = {"user_id": matched_uid, "role": matched_user["role"], "name": matched_user["name"]}
    if matched_user["role"] == "mentor":
        resp["mentees"] = matched_user.get("mentees", [])
    if matched_user["role"] == "mentee":
        mid = matched_user.get("mentor", "")
        resp["mentor"]      = mid
        resp["mentor_name"] = users.get(mid, {}).get("name", "") if mid else ""
    return jsonify(resp)


@app.route("/forgot_password", methods=["POST"])
def forgot_password():
    from auth import create_reset_token, send_reset_email
    data  = request.json or {}
    email = data.get("email", "").strip().lower()
    if not email:
        return jsonify({"error": "Email required"}), 400
    token = create_reset_token(email)
    if not token:
        return jsonify({"message": "If that email exists, a reset link has been generated."})
    sent = send_reset_email(email, token)
    if sent:
        return jsonify({"message": "Reset link sent to your email!"})
    reset_url = f"http://localhost:5000/reset_password?token={token}"
    return jsonify({"message": f"(SMTP not configured) Reset link: <a href='{reset_url}' target='_blank'>{reset_url}</a>"})


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"ok": True})


@app.route("/me")
@login_required
def me():
    uid   = session["user_id"]
    users = get_users()
    if uid not in users:
        session.clear()
        return jsonify({"error": "user_not_found"}), 401
    user  = users[uid]
    resp  = {"user_id": uid, "role": user["role"], "name": user["name"]}
    if user["role"] == "mentor":
        resp["mentees"] = user.get("mentees", [])
    if user["role"] == "mentee":
        mid = user.get("mentor", "")
        resp["mentor"]      = mid
        resp["mentor_name"] = users.get(mid, {}).get("name", "") if mid else ""
    return jsonify(resp)



@app.route("/admin/mentor_tree")
@login_required
def admin_mentor_tree():
    """Returns all mentors, each with their mentees nested inside."""
    if session.get("role") != "admin":
        return jsonify({"error": "forbidden"}), 403
    users = get_users()
    result = []
    for uid, u in users.items():
        if u.get("role") != "mentor":
            continue
        mentee_ids = u.get("mentees", [])
        mentees_data = []
        for mid in mentee_ids:
            m = users.get(mid)
            if not m:
                continue
            s = get_history_summary(mid)
            avg = round(s.get("avg_study_ratio", 0) * 100)
            risk = ("low" if avg >= 55 else "moderate" if avg >= 30 else "high" if s.get("total_sessions",0) > 0 else "no_data")
            mentees_data.append({
                "user_id":        mid,
                "name":           m.get("name", mid),
                "email":          m.get("email", ""),
                "avg_study":      avg,
                "total_sessions": s.get("total_sessions", 0),
                "risk":           risk,
                "last_session":   (s.get("last_session") or "")[:16],
            })
        avg_ratios = [md["avg_study"] for md in mentees_data if md["total_sessions"] > 0]
        result.append({
            "user_id":      uid,
            "name":         u.get("name", uid),
            "email":        u.get("email", ""),
            "mentee_count": len(mentee_ids),
            "avg_study":    round(sum(avg_ratios)/len(avg_ratios)) if avg_ratios else None,
            "at_risk":      sum(1 for md in mentees_data if md["risk"] == "high"),
            "mentees":      mentees_data,
        })
    result.sort(key=lambda x: x["name"])
    return jsonify(result)

# ─────────────────────────────────────────────────────────────
# GOOGLE OAUTH
# ─────────────────────────────────────────────────────────────
@app.route("/auth/google")
def auth_google():
    if not _AUTHLIB:
        return redirect("/?google_error=1")
    # Save the role the user picked on the login page
    role = request.args.get("role", "").strip().lower()
    if role in ("mentee", "mentor", "admin"):
        session["pending_role"] = role
    redirect_uri = url_for("auth_google_callback", _external=True)
    return google.authorize_redirect(redirect_uri)


@app.route("/auth/google/callback")
def auth_google_callback():
    if not _AUTHLIB:
        return redirect("/?google_error=1")
    try:
        token    = google.authorize_access_token()
        userinfo = token.get("userinfo") or google.userinfo()
        email    = (userinfo.get("email") or "").lower()
        name     = userinfo.get("name") or email.split("@")[0]

        # Only SASTRA emails allowed
        MENTOR_DOMAINS = [
            "@cse.sastra.edu", "@it.sastra.edu", "@maths.sastra.edu",
            "@eie.sastra.edu", "@core.sastra.edu", "@ict.sastra.ac.in",
            "@ece.sastra.edu", "@mca.sastra.edu", "@eee.sastra.edu",
            "@civil.sastra.edu", "@mech.sastra.edu", "@biotech.sastra.edu",
            "@physics.sastra.edu", "@chem.sastra.edu", "@scbt.sastra.edu",
            "@law.sastra.edu", "@education.sastra.edu",
        ]

        def is_mentor_email(e):
            return any(e.endswith(d) for d in MENTOR_DOMAINS)

        is_student = email.endswith("@sastra.ac.in")
        is_mentor  = is_mentor_email(email)

        if not (is_student or is_mentor):
            return redirect("/?google_error=domain")

        pending_role = session.pop("pending_role", None)

        # Students must use @sastra.ac.in
        if pending_role == "mentee" and not is_student:
            return redirect("/?google_error=wrong_domain_student")

        # Mentors and Admins must use a dept.sastra.edu email
        if pending_role in ("mentor", "admin") and not is_mentor:
            return redirect("/?google_error=wrong_domain_mentor")

        # Role assignment based on email domain
        if is_student:
            role = "mentee"
        else:
            role = "mentor"

        users   = load_users()
        user_id = email.replace("@", "_at_").replace(".", "_")

        if user_id not in users:
            # First login — auto-create using Google name + email
            base = {"password": "", "email": email, "role": role, "name": name, "requests": []}
            if role == "mentor":
                base["mentees"] = []
            else:
                base["mentor"] = ""
            users[user_id] = base
            save_users(users)
        # Returning users always keep stored role (preserves admin if manually set in users.json)

        user = users[user_id]
        session["user_id"] = user_id
        session["role"]    = user["role"]
        session["name"]    = user["name"]

        return redirect(f"/?google_login=1&role={user['role']}&name={user['name']}")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Google OAuth error: {e}")
        return redirect("/?google_error=1")

# ─────────────────────────────────────────────────────────────
# MENTOR REQUEST SYSTEM
# ─────────────────────────────────────────────────────────────
@app.route("/request_mentor", methods=["POST"])
@login_required
def request_mentor():
    uid = session["user_id"]
    if session.get("role") != "mentee":
        return jsonify({"error": "mentees_only"}), 403

    data      = request.json or {}
    mentor_id = data.get("mentor_id", "").strip().lower()
    users     = get_users()

    if mentor_id not in users or users[mentor_id]["role"] != "mentor":
        return jsonify({"error": "Mentor not found"}), 404

    mentee = users[uid]
    mentor = users[mentor_id]

    if mentee.get("mentor") == mentor_id:
        return jsonify({"error": "You are already under this mentor"}), 400

    existing = [r for r in mentee.get("requests", []) if r["mentor_id"] == mentor_id and r["status"] == "pending"]
    if existing:
        return jsonify({"error": "You already have a pending request to this mentor"}), 400

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mentee.setdefault("requests", []).append({"mentor_id": mentor_id, "mentor_name": mentor["name"], "status": "pending", "sent_at": now})
    mentor.setdefault("requests", []).append({"mentee_id": uid, "mentee_name": mentee["name"], "status": "pending", "sent_at": now})

    users[uid] = mentee
    users[mentor_id] = mentor
    save_users(users)
    return jsonify({"ok": True, "message": f"Request sent to {mentor['name']}"})


@app.route("/my_requests")
@login_required
def my_requests():
    uid   = session["user_id"]
    users = get_users()
    return jsonify(users[uid].get("requests", []))


@app.route("/cancel_request", methods=["POST"])
@login_required
def cancel_request():
    uid       = session["user_id"]
    data      = request.json or {}
    mentor_id = data.get("mentor_id", "").strip().lower()
    users     = get_users()

    for r in users[uid].get("requests", []):
        if r["mentor_id"] == mentor_id and r["status"] == "pending":
            r["status"] = "cancelled"
    if mentor_id in users:
        for r in users[mentor_id].get("requests", []):
            if r.get("mentee_id") == uid and r["status"] == "pending":
                r["status"] = "cancelled"

    save_users(users)
    return jsonify({"ok": True})


@app.route("/change_mentor", methods=["POST"])
@login_required
def change_mentor():
    uid = session["user_id"]
    if session.get("role") != "mentee":
        return jsonify({"error": "mentees_only"}), 403

    data      = request.json or {}
    mentor_id = data.get("mentor_id", "").strip().lower()
    users     = get_users()

    if mentor_id not in users or users[mentor_id]["role"] != "mentor":
        return jsonify({"error": "Mentor not found"}), 404

    mentee = users[uid]
    if mentee.get("mentor") == mentor_id:
        return jsonify({"error": "You are already under this mentor"}), 400

    existing = [r for r in mentee.get("requests", []) if r["mentor_id"] == mentor_id and r["status"] == "pending"]
    if existing:
        return jsonify({"error": "You already have a pending request to this mentor"}), 400

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mentor = users[mentor_id]
    mentee.setdefault("requests", []).append({"mentor_id": mentor_id, "mentor_name": mentor["name"], "status": "pending", "sent_at": now, "type": "change"})
    mentor.setdefault("requests", []).append({"mentee_id": uid, "mentee_name": mentee["name"], "status": "pending", "sent_at": now, "type": "change"})

    users[uid] = mentee
    users[mentor_id] = mentor
    save_users(users)
    return jsonify({"ok": True, "message": f"Change request sent to {mentor['name']}"})


@app.route("/mentor/requests")
@mentor_required
def mentor_requests():
    uid   = session["user_id"]
    users = get_users()
    reqs  = [r for r in users[uid].get("requests", []) if r["status"] == "pending"]
    return jsonify(reqs)


@app.route("/mentor/accept/<mentee_id>", methods=["POST"])
@mentor_required
def mentor_accept(mentee_id):
    mentor_id = session["user_id"]
    users     = get_users()

    if mentee_id not in users or users[mentee_id]["role"] != "mentee":
        return jsonify({"error": "Mentee not found"}), 404
    if mentee_id not in users.get(mentor_id, {}).get("mentees", []) if False else True:
        pass

    mentee = users[mentee_id]
    mentor = users[mentor_id]

    old_mentor = mentee.get("mentor", "")
    if old_mentor and old_mentor in users and old_mentor != mentor_id:
        old_list = users[old_mentor].get("mentees", [])
        if mentee_id in old_list:
            old_list.remove(mentee_id)
        users[old_mentor]["mentees"] = old_list

    mentee["mentor"] = mentor_id
    if mentee_id not in mentor.get("mentees", []):
        mentor.setdefault("mentees", []).append(mentee_id)

    for r in mentee.get("requests", []):
        if r["mentor_id"] == mentor_id and r["status"] == "pending":
            r["status"] = "accepted"
    for r in mentor.get("requests", []):
        if r.get("mentee_id") == mentee_id and r["status"] == "pending":
            r["status"] = "accepted"

    users[mentee_id] = mentee
    users[mentor_id] = mentor
    save_users(users)
    return jsonify({"ok": True, "mentee_name": mentee["name"]})


@app.route("/mentor/reject/<mentee_id>", methods=["POST"])
@mentor_required
def mentor_reject(mentee_id):
    mentor_id = session["user_id"]
    users     = get_users()

    if mentee_id not in users:
        return jsonify({"error": "Mentee not found"}), 404

    mentee = users[mentee_id]
    mentor = users[mentor_id]

    for r in mentee.get("requests", []):
        if r["mentor_id"] == mentor_id and r["status"] == "pending":
            r["status"] = "rejected"
    for r in mentor.get("requests", []):
        if r.get("mentee_id") == mentee_id and r["status"] == "pending":
            r["status"] = "rejected"

    users[mentee_id] = mentee
    users[mentor_id] = mentor
    save_users(users)
    return jsonify({"ok": True})


# ─────────────────────────────────────────────────────────────
# MENTEE — ANALYZE  (real LLM + RAG + LSTM)
# ─────────────────────────────────────────────────────────────
@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    uid = session["user_id"]
    if session["role"] != "mentee":
        return jsonify({"error": "mentees_only"}), 403

    data = request.json or {}
    ig   = float(data.get("instagram",     0))
    yt   = float(data.get("youtube",       0))
    sc   = float(data.get("snapchat",      0))
    nf   = float(data.get("netflix",       0))
    sa   = float(data.get("study_app",     0))
    of   = float(data.get("offline_study", 0))
    timeframe = data.get("timeframe", "daily")
    intent    = data.get("youtube_intent", "balanced")

    yt_study = yt * (0.8 if intent == "study" else 0.1 if intent == "entertainment" else 0.4)
    yt_ent   = yt - yt_study
    study_minutes       = sa + of + yt_study
    distraction_minutes = ig + sc + nf + yt_ent
    total               = max(study_minutes + distraction_minutes, 1)
    study_ratio         = round(study_minutes / total, 4)
    distraction_ratio   = round(distraction_minutes / total, 4)

    risk = ("low_risk"      if study_ratio >= 0.55 else
            "moderate_risk" if study_ratio >= 0.30 else "high_risk")
    performance = ("excellent"     if study_ratio > 0.75 else
                   "good"          if study_ratio > 0.55 else
                   "average"       if study_ratio > 0.38 else
                   "below_average" if study_ratio > 0.22 else "poor")

    # ── LSTM trend from history ──────────────────────────────
    seq_data = get_study_ratio_sequence(uid, timeframe)
    seq      = seq_data["sequence"]
    trend    = "stable" if timeframe == "daily" else _ai_predict_trend(seq)

    motivation = ("high_achiever"        if risk == "low_risk"  and study_ratio >= 0.70 else
                  "consistent_performer" if risk == "low_risk"  else
                  "at_risk_student"      if risk == "high_risk" and study_ratio < 0.15 else
                  "rising_star"          if risk == "high_risk" else "steady_learner")

    # ── LLM context string (identical format to training data) ──
    s_class  = "high" if study_ratio >= 0.55 else ("medium" if study_ratio >= 0.30 else "low")
    d_class  = "high" if distraction_ratio >= 0.55 else ("medium" if distraction_ratio >= 0.25 else "low")
    wm_label = "strong" if study_ratio > 0.5 else "weak"
    llm_context = (
        f"timeframe {timeframe} "
        f"study_ratio {s_class} "
        f"distraction_ratio {d_class} "
        f"weekly_mean {wm_label} "
        f"monthly_volatility low "
        f"yearly_trend {trend} "
        f"youtube_intent {intent} "
        f"risk_level {risk} "
        f"performance {performance} "
        f"motivation {motivation}"
    )

    # ── Call real LLM + RAG ───────────────────────────────────
    print(f"[analyze] uid={uid} context={llm_context}")
    ai_insight = _ai_generate_insight(llm_context)
    ai_powered = bool(ai_insight)
    print(f"[analyze] ai_powered={ai_powered} | '{ai_insight[:80] if ai_insight else 'EMPTY'}'")

    features = {
        "timeframe":           timeframe,
        "study_ratio":         study_ratio,
        "distraction_ratio":   distraction_ratio,
        "distract_ratio":      distraction_ratio,
        "study_minutes":       round(study_minutes),
        "distraction_minutes": round(distraction_minutes),
        "distract_minutes":    round(distraction_minutes),
        "total_minutes":       round(total),
        "risk_level":          risk,
        "risk":                risk,
        "performance":         performance,
        "motivation":          motivation,
        "trend_class":         trend,
        "youtube_intent":      intent,
        "missing_days":        seq_data["missing_days"],
        "missing_count":       seq_data["missing_count"],
        "ai_insight":          ai_insight,
        "ai_powered":          ai_powered,
        "llm_context":         llm_context,
    }
    save_session(uid, features)
    return jsonify(features)


# ─────────────────────────────────────────────────────────────
# HISTORY
# ─────────────────────────────────────────────────────────────
@app.route("/history_summary")
@login_required
def history_summary():
    uid  = session["user_id"]
    data = get_history_summary(uid)
    data["today_session_count"] = get_today_session_count(uid)
    return jsonify(data)


@app.route("/history")
@login_required
def history():
    uid       = session["user_id"]
    timeframe = request.args.get("timeframe", "monthly")
    return jsonify(get_study_ratio_sequence(uid, timeframe))


@app.route("/my_bars")
@login_required
def my_bars():
    uid         = session["user_id"]
    week_offset = int(request.args.get("week", 0))
    return jsonify(get_daily_bars(uid, week_offset))


# ─────────────────────────────────────────────────────────────
# MENTOR — MENTEE LIST & DETAIL
# ─────────────────────────────────────────────────────────────
@app.route("/mentor/mentees")
@mentor_required
def mentor_mentees():
    uid     = session["user_id"]
    users   = get_users()
    changed = False

    for uid2, u2 in users.items():
        if u2.get("role") == "mentee" and u2.get("mentor") == uid:
            if uid2 not in users[uid].get("mentees", []):
                users[uid].setdefault("mentees", []).append(uid2)
                changed = True

    clean_list = [
        mid for mid in users[uid].get("mentees", [])
        if mid in users and users[mid].get("role") == "mentee"
    ]
    if clean_list != users[uid].get("mentees", []):
        users[uid]["mentees"] = clean_list
        changed = True

    if changed:
        save_users(users)

    result = []
    for mid in users[uid]["mentees"]:
        u = users[mid]
        s = get_history_summary(mid)
        s["user_id"]             = mid
        s["name"]                = u.get("name", mid)
        s["today_session_count"] = get_today_session_count(mid)
        result.append(s)
    return jsonify(result)


@app.route("/mentor/student/<uid>")
@mentor_required
def mentor_student(uid):
    mentor_id = session["user_id"]
    users     = get_users()
    if uid not in users or users[uid].get("role") != "mentee":
        return jsonify({"error": "user_not_found"}), 404
    if uid not in users.get(mentor_id, {}).get("mentees", []):
        return jsonify({"error": "not_your_mentee"}), 403
    summary = get_history_summary(uid)
    summary["name"]                = users[uid].get("name", uid)
    summary["today_session_count"] = get_today_session_count(uid)
    return jsonify(summary)


@app.route("/mentor/trend/<uid>")
@mentor_required
def mentor_trend(uid):
    mentor_id = session["user_id"]
    users     = get_users()
    if uid not in users.get(mentor_id, {}).get("mentees", []):
        return jsonify({"error": "not_your_mentee"}), 403
    timeframe        = request.args.get("timeframe", "monthly")
    seq_data         = get_study_ratio_sequence(uid, timeframe)
    seq_data["name"] = users.get(uid, {}).get("name", uid)
    return jsonify(seq_data)


@app.route("/mentor/bars/<uid>")
@mentor_required
def mentor_bars(uid):
    mentor_id = session["user_id"]
    users     = get_users()
    if uid not in users.get(mentor_id, {}).get("mentees", []):
        return jsonify({"error": "not_your_mentee"}), 403
    week_offset = int(request.args.get("week", 0))
    return jsonify(get_daily_bars(uid, week_offset))


# ─────────────────────────────────────────────────────────────
# ADMIN ROUTES
# ─────────────────────────────────────────────────────────────
@app.route("/admin/stats")
@admin_required
def admin_stats():
    users = get_users()
    mentors  = [u for u in users.values() if u.get("role") == "mentor"]
    mentees  = [u for u in users.values() if u.get("role") == "mentee"]
    at_risk  = sum(1 for uid, u in users.items() if u.get("role") == "mentee"
                   and get_history_summary(uid).get("avg_study_ratio", 1) < 0.3)
    return jsonify({
        "total_mentors":  len(mentors),
        "total_mentees":  len(mentees),
        "at_risk_count":  at_risk,
    })


@app.route("/admin/mentors")
@admin_required
def admin_mentors():
    users = get_users()
    result = []
    for uid, u in users.items():
        if u.get("role") != "mentor":
            continue
        mentee_ids = u.get("mentees", [])
        mentee_summaries = [get_history_summary(m) for m in mentee_ids if m in users]
        avg_ratios = [s.get("avg_study_ratio", 0) for s in mentee_summaries if s.get("total_sessions", 0) > 0]
        at_risk    = sum(1 for s in mentee_summaries if s.get("avg_study_ratio", 1) < 0.3 and s.get("total_sessions", 0) > 0)
        result.append({
            "user_id":      uid,
            "name":         u.get("name", uid),
            "email":        u.get("email", ""),
            "mentee_count": len(mentee_ids),
            "avg_study":    round(sum(avg_ratios)/len(avg_ratios)*100) if avg_ratios else None,
            "at_risk":      at_risk,
        })
    return jsonify(result)


@app.route("/admin/mentees")
@admin_required
def admin_mentees():
    users = get_users()
    result = []
    for uid, u in users.items():
        if u.get("role") != "mentee":
            continue
        s = get_history_summary(uid)
        mentor_id   = u.get("mentor", "")
        mentor_name = users.get(mentor_id, {}).get("name", "Unassigned") if mentor_id else "Unassigned"
        result.append({
            "user_id":      uid,
            "name":         u.get("name", uid),
            "email":        u.get("email", ""),
            "mentor_name":  mentor_name,
            "total_sessions": s.get("total_sessions", 0),
            "avg_study":    round(s.get("avg_study_ratio", 0) * 100),
            "risk_level":   ("low" if s.get("avg_study_ratio", 0) >= 0.55 else
                             "moderate" if s.get("avg_study_ratio", 0) >= 0.30 else
                             "high" if s.get("total_sessions", 0) > 0 else "no_data"),
            "last_session": s.get("last_session"),
        })
    return jsonify(result)


@app.route("/admin/requests")
@admin_required
def admin_requests():
    users = get_users()
    result = []
    for uid, u in users.items():
        if u.get("role") != "mentor":
            continue
        for r in u.get("requests", []):
            if r.get("status") == "pending":
                result.append({**r, "mentor_name": u.get("name", uid), "mentor_id": uid})
    return jsonify(result)


# ─────────────────────────────────────────────────────────────
# NOTIFICATIONS — MENTOR → MENTEES
# ─────────────────────────────────────────────────────────────
def _load_notifs():
    return _read(NOTIF_FILE, {})


def _save_notifs(d):
    _write(NOTIF_FILE, d)


def _push_notif(recipient_uid, notif_dict):
    """Push a notification to a specific user's inbox."""
    db = _load_notifs()
    inbox = db.get(recipient_uid, [])
    inbox.append(notif_dict)
    db[recipient_uid] = inbox
    _save_notifs(db)


@app.route("/notify", methods=["POST"])
@login_required
def send_notification():
    uid  = session["user_id"]
    role = session.get("role")
    if role not in ("mentor", "admin"):
        return jsonify({"error": "forbidden"}), 403

    data      = request.json or {}
    title     = data.get("title",   "").strip()
    message   = data.get("message", "").strip()
    to_all    = data.get("to_all",  False)
    targets   = data.get("targets", [])
    role_filter = data.get("role", "all")   # 'all', 'mentor', 'mentee'

    if not title or not message:
        return jsonify({"error": "Title and message required"}), 400

    users  = get_users()
    sender = users.get(uid, {}).get("name", uid)
    now    = datetime.utcnow().isoformat()

    # Determine recipients
    if to_all:
        if role == "mentor":
            # mentor can only notify their own mentees
            recipient_ids = users[uid].get("mentees", [])
        else:
            # admin: filter by role_filter
            if role_filter == "mentor":
                recipient_ids = [k for k,v in users.items() if v.get("role")=="mentor" and k!=uid]
            elif role_filter == "mentee":
                recipient_ids = [k for k,v in users.items() if v.get("role")=="mentee"]
            else:  # 'all' - everyone except self
                recipient_ids = [k for k in users if k != uid]
    else:
        recipient_ids = [t for t in targets if t in users and t != uid]

    if not recipient_ids:
        return jsonify({"error": "No valid recipients found"}), 400

    db = _load_notifs()
    now_str = datetime.utcnow().isoformat()
    for rid in recipient_ids:
        inbox = db.get(rid, [])
        inbox.append({
            "id":        str(_uuid.uuid4()),
            "from":      uid,
            "from_name": sender,
            "title":     title,
            "message":   message,
            "sent_at":   now_str,
            "read":      False,
        })
        db[rid] = inbox
    _save_notifs(db)
    return jsonify({"ok": True, "sent_to": len(recipient_ids)})


@app.route("/notifications")
@login_required
def get_notifications():
    uid   = session["user_id"]
    db    = _load_notifs()
    inbox = db.get(uid, [])
    return jsonify(list(reversed(inbox)))


@app.route("/notifications/unread_count")
@login_required
def notif_unread_count():
    uid   = session["user_id"]
    db    = _load_notifs()
    inbox = db.get(uid, [])
    count = sum(1 for n in inbox if not n.get("read"))
    return jsonify({"count": count})


@app.route("/notifications/<nid>/read", methods=["POST"])
@login_required
def mark_notif_read(nid):
    uid = session["user_id"]
    db  = _load_notifs()
    for n in db.get(uid, []):
        if n.get("id") == nid:
            n["read"] = True
    _save_notifs(db)
    return jsonify({"ok": True})


@app.route("/notifications/read_all", methods=["POST"])
@login_required
def mark_all_read():
    uid = session["user_id"]
    db  = _load_notifs()
    for n in db.get(uid, []):
        n["read"] = True
    _save_notifs(db)
    return jsonify({"ok": True})


# ─────────────────────────────────────────────────────────────
# TASKS / DEADLINES (mentor → mentee, like Google Classroom)
# ─────────────────────────────────────────────────────────────
def _load_tasks():
    return _read(TASKS_FILE, {})


def _save_tasks(d):
    _write(TASKS_FILE, d)


import uuid as _uuid

@app.route("/tasks/assign", methods=["POST"])
@mentor_required
def assign_task():
    """Mentor creates a task/deadline for one or all mentees."""
    mentor_uid  = session["user_id"]
    mentor_name = session.get("name", mentor_uid)
    data  = request.json or {}
    title = data.get("title", "").strip()
    desc  = data.get("description", "").strip()
    due   = data.get("due_date", "").strip()      # YYYY-MM-DD
    to_all  = data.get("to_all", False)
    targets = data.get("targets", [])

    if not title:
        return jsonify({"error": "Task title required"}), 400
    if not due:
        return jsonify({"error": "Due date required"}), 400

    users   = get_users()
    allowed = set(users.get(mentor_uid, {}).get("mentees", []))

    if to_all:
        recipients = list(allowed)
    else:
        recipients = [t for t in targets if t in allowed]

    now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db   = _load_tasks()
    count = 0

    for rec in recipients:
        tid = str(_uuid.uuid4())
        task = {
            "id":           tid,
            "mentor_uid":   mentor_uid,
            "mentor_name":  mentor_name,
            "title":        title,
            "description":  desc,
            "due_date":     due,
            "created_at":   now,
            "status":       "pending",   # pending | completed | overdue
            "completed_at": None,
        }
        inbox = db.get(rec, [])
        inbox.append(task)
        db[rec] = inbox
        count += 1

        # Push a notification too
        _push_notif(rec, {
            "id":        f"task_{tid}",
            "from_uid":  mentor_uid,
            "from_name": mentor_name,
            "from_role": "mentor",
            "title":     f"📋 New Task: {title}",
            "message":   f"Due: {due}\n{desc}" if desc else f"Due: {due}",
            "sent_at":   now,
            "read":      False,
            "task_id":   tid,
        })

    _save_tasks(db)
    return jsonify({"ok": True, "assigned_to": count})


@app.route("/tasks")
@login_required
def get_tasks():
    """Mentee: get own tasks (auto-mark overdue)."""
    uid  = session["user_id"]
    db   = _load_tasks()
    tasks = db.get(uid, [])
    today = datetime.now().strftime("%Y-%m-%d")
    changed = False
    for t in tasks:
        if t["status"] == "pending" and t.get("due_date") and t["due_date"] < today:
            t["status"] = "overdue"
            changed = True
    if changed:
        _save_tasks(db)
    return jsonify(list(reversed(tasks)))


@app.route("/tasks/<tid>/complete", methods=["POST"])
@login_required
def complete_task(tid):
    uid = session["user_id"]
    db  = _load_tasks()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for t in db.get(uid, []):
        if t.get("id") == tid:
            t["status"] = "completed"
            t["completed_at"] = now
    _save_tasks(db)
    return jsonify({"ok": True})


@app.route("/tasks/<tid>/delete", methods=["POST"])
@login_required
def delete_task(tid):
    uid = session["user_id"]
    db  = _load_tasks()
    db[uid] = [t for t in db.get(uid, []) if t.get("id") != tid]
    _save_tasks(db)
    return jsonify({"ok": True})


@app.route("/tasks/add_personal", methods=["POST"])
@login_required
def add_personal_task():
    """Mentee adds a personal to-do task."""
    uid  = session["user_id"]
    data = request.json or {}
    title = data.get("title", "").strip()
    due   = data.get("due_date", "").strip()
    if not title:
        return jsonify({"error": "Title required"}), 400

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    db  = _load_tasks()
    tid = str(_uuid.uuid4())
    task = {
        "id":           tid,
        "mentor_uid":   None,
        "mentor_name":  None,
        "title":        title,
        "description":  data.get("description", "").strip(),
        "due_date":     due,
        "created_at":   now,
        "status":       "pending",
        "completed_at": None,
        "personal":     True,
    }
    inbox = db.get(uid, [])
    inbox.append(task)
    db[uid] = inbox
    _save_tasks(db)
    return jsonify({"ok": True, "task": task})


# Mentor: view tasks assigned to their mentees
@app.route("/mentor/tasks")
@mentor_required
def mentor_tasks_view():
    mentor_uid = session["user_id"]
    users      = get_users()
    allowed    = set(users.get(mentor_uid, {}).get("mentees", []))
    db         = _load_tasks()
    result     = {}
    today      = datetime.now().strftime("%Y-%m-%d")
    for mid in allowed:
        tasks = db.get(mid, [])
        # auto-mark overdue
        for t in tasks:
            if t["status"] == "pending" and t.get("due_date") and t["due_date"] < today:
                t["status"] = "overdue"
        # only tasks assigned by THIS mentor
        mine = [t for t in tasks if t.get("mentor_uid") == mentor_uid]
        if mine:
            name = users.get(mid, {}).get("name", mid)
            result[mid] = {"name": name, "tasks": list(reversed(mine))}
    if db:
        _save_tasks(db)
    return jsonify(result)


# ─────────────────────────────────────────────────────────────
# PDF REPORT
# ─────────────────────────────────────────────────────────────
def _pick_sessions_for_report(history, report_type):
    now   = datetime.now()
    today = now.strftime("%Y-%m-%d")
    if report_type == "daily":
        sessions = [r for r in history if (r.get("date") or "").startswith(today)]
        return sorted(sessions, key=lambda x: x.get("date", ""))
    cutoff_days = {"weekly": 7, "monthly": 30, "yearly": 365}
    cutoff = (now - timedelta(days=cutoff_days.get(report_type, 30))).strftime("%Y-%m-%d")
    in_window = [r for r in history if (r.get("date") or "") >= cutoff]
    if report_type == "yearly":
        by_week = {}
        for r in in_window:
            try:
                d  = datetime.strptime((r.get("date") or "")[:10], "%Y-%m-%d")
                wk = d.strftime("%Y-W%W")
            except ValueError:
                continue
            if wk not in by_week or r.get("date", "") > by_week[wk].get("date", ""):
                by_week[wk] = r
        return sorted(by_week.values(), key=lambda x: x.get("date", ""), reverse=True)
    by_date = {}
    for r in in_window:
        d = (r.get("date") or "")[:10]
        if d not in by_date or r.get("date", "") > by_date[d].get("date", ""):
            by_date[d] = r
    return sorted(by_date.values(), key=lambda x: x.get("date", ""), reverse=True)


def _short_insight(avg_ratio, risk, trend, sessions_count):
    pct = round(avg_ratio * 100)
    if sessions_count == 0:
        return "No session data has been recorded for this student yet."
    if risk == "high_risk":
        base = f"The student's average study engagement is {pct}%, placing them in the high-risk category."
        if trend == "negative":
            base += " The declining trend adds urgency — immediate support is recommended."
        elif trend == "positive":
            base += " However, a positive trend suggests early signs of self-correction."
    elif risk == "moderate_risk":
        base = f"The student is performing at a moderate level with an average study ratio of {pct}%."
        if trend == "positive":
            base += " The upward trend is encouraging."
        elif trend == "negative":
            base += " The downward trend warrants early intervention."
    else:
        base = f"Excellent academic discipline with an average study ratio of {pct}%."
        if trend == "positive":
            base += " This high-achiever is on a strong trajectory."
        elif trend == "negative":
            base += " A slight dip warrants a light check-in."
    return base


@app.route("/report/<uid>/<report_type>")
@mentor_required
def download_report(uid, report_type):
    if report_type not in ("daily", "weekly", "monthly", "yearly"):
        abort(400)

    mentor_id = session["user_id"]
    users     = get_users()
    if uid not in users.get(mentor_id, {}).get("mentees", []):
        abort(403)

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable)
        import io

        summary  = get_history_summary(uid)
        history  = get_full_history(uid)
        name     = users.get(uid, {}).get("name", uid)
        mentor   = users.get(mentor_id, {}).get("name", mentor_id)
        sessions = _pick_sessions_for_report(history, report_type)
        ratios   = [r.get("study_ratio", 0) for r in sessions if r.get("study_ratio") is not None]
        avg      = round(sum(ratios) / len(ratios), 4) if ratios else 0
        risk     = ("low_risk" if avg >= 0.55 else "moderate_risk" if avg >= 0.30 else
                    "high_risk" if ratios else "no_data")
        trend = "stable"
        if len(ratios) >= 2:
            trend = "positive" if ratios[-1] > ratios[0] else ("negative" if ratios[-1] < ratios[0] else "stable")
        insight_text = _short_insight(avg, risk, trend, len(sessions))

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=2*cm, bottomMargin=2*cm)

        NAVY  = colors.HexColor("#0B1F3A")
        CYAN  = colors.HexColor("#0096B4")
        GREEN = colors.HexColor("#0E7C5B")
        RED   = colors.HexColor("#C0392B")
        AMBER = colors.HexColor("#C47D0E")
        LGRAY = colors.HexColor("#6B7280")
        WHITE = colors.white

        def h1(txt):  return Paragraph(txt, ParagraphStyle("h1",  fontName="Helvetica-Bold",   fontSize=20, textColor=NAVY,  spaceAfter=6))
        def h2(txt):  return Paragraph(txt, ParagraphStyle("h2",  fontName="Helvetica-Bold",   fontSize=13, textColor=CYAN,  spaceAfter=4, spaceBefore=10))
        def body(txt):return Paragraph(txt, ParagraphStyle("body",fontName="Helvetica",         fontSize=10, textColor=colors.HexColor("#1F2937"), spaceAfter=4, leading=16))
        def ib(txt):  return Paragraph(f"<i>{txt}</i>", ParagraphStyle("ib", fontName="Helvetica-Oblique", fontSize=10, textColor=colors.HexColor("#1F2937"), spaceAfter=4, leading=16, leftIndent=10))
        def small(t): return Paragraph(t, ParagraphStyle("sm",  fontName="Helvetica", fontSize=8, textColor=LGRAY, spaceAfter=3))
        def sp(n=8):  return Spacer(1, n)
        def hr():     return HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=4)

        risk_color = {"low_risk": GREEN, "moderate_risk": AMBER, "high_risk": RED, "no_data": LGRAY}
        risk_label = {"low_risk": "Low Risk", "moderate_risk": "Moderate Risk", "high_risk": "High Risk", "no_data": "No Data"}
        rtype_label = {"daily": "Daily", "weekly": "Weekly", "monthly": "Monthly", "yearly": "Yearly"}

        story = []
        story.append(h1("MindTrack — Student Report"))
        story.append(body(f"<b>Student :</b> {name}  &nbsp;&nbsp; <b>ID:</b> {uid}"))
        story.append(body(f"<b>Mentor  :</b> {mentor}"))
        story.append(body(f"<b>Report  :</b> {rtype_label[report_type]} Report"))
        story.append(body(f"<b>Generated:</b> {datetime.now().strftime('%d %b %Y, %H:%M')}"))
        story.append(hr())
        story.append(h2("Performance Snapshot"))
        rc = risk_color.get(risk, LGRAY)
        snap_data = [
            ["Metric", "Value"],
            ["Report Period",        rtype_label[report_type]],
            ["Sessions in Report",   str(len(sessions))],
            ["Avg Study Ratio",      f"{round(avg * 100, 1)}%"],
            ["Risk Level",           risk_label.get(risk, "—")],
            ["Overall Trend",        trend.capitalize()],
            ["All-time Days Logged", str(summary.get("unique_days_logged", 0))],
        ]
        tbl = Table(snap_data, colWidths=[8*cm, 8*cm])
        tbl.setStyle(TableStyle([
            ("BACKGROUND",   (0,0), (-1,0), NAVY),
            ("TEXTCOLOR",    (0,0), (-1,0), WHITE),
            ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
            ("FONTNAME",     (0,1), (-1,-1), "Helvetica"),
            ("FONTSIZE",     (0,0), (-1,-1), 10),
            ("GRID",         (0,0), (-1,-1), 0.4, colors.HexColor("#D1D5DB")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#F8FAFC"), WHITE]),
            ("LEFTPADDING",  (0,0), (-1,-1), 10),
            ("RIGHTPADDING", (0,0), (-1,-1), 10),
            ("TOPPADDING",   (0,0), (-1,-1), 7),
            ("BOTTOMPADDING",(0,0), (-1,-1), 7),
            ("TEXTCOLOR",    (1, 4), (1, 4), rc),
            ("FONTNAME",     (1, 4), (1, 4), "Helvetica-Bold"),
        ]))
        story.append(tbl)
        story.append(sp(14))
        story.append(h2("AI Behavioral Insight"))
        story.append(ib(insight_text))
        story.append(sp(14))
        story.append(h2("Session Log"))
        story.append(small({"daily":"All entries today.","weekly":"Past 7 days.","monthly":"Past 30 days.","yearly":"Past 365 days."}[report_type]))
        story.append(sp(4))
        if sessions:
            log_data = [["Date", "Study %", "Distract %", "Risk", "Performance", "Trend"]]
            for r in sessions:
                log_data.append([
                    r.get("date","—")[:16], f"{round(r.get('study_ratio',0)*100)}%",
                    f"{round(r.get('distraction_ratio',0)*100)}%",
                    (r.get("risk_level","—") or "—").replace("_"," ").title(),
                    (r.get("performance","—") or "—").title(),
                    (r.get("trend_class","—") or "—").title(),
                ])
            lt = Table(log_data, colWidths=[4.8*cm, 1.9*cm, 2.2*cm, 2.8*cm, 2.8*cm, 1.8*cm])
            lt.setStyle(TableStyle([
                ("BACKGROUND",   (0,0), (-1,0), NAVY),
                ("TEXTCOLOR",    (0,0), (-1,0), WHITE),
                ("FONTNAME",     (0,0), (-1,0), "Helvetica-Bold"),
                ("FONTNAME",     (0,1), (-1,-1), "Helvetica"),
                ("FONTSIZE",     (0,0), (-1,-1), 9),
                ("GRID",         (0,0), (-1,-1), 0.3, colors.HexColor("#D1D5DB")),
                ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#F8FAFC"), WHITE]),
                ("LEFTPADDING",  (0,0), (-1,-1), 6),
                ("RIGHTPADDING", (0,0), (-1,-1), 6),
                ("TOPPADDING",   (0,0), (-1,-1), 5),
                ("BOTTOMPADDING",(0,0), (-1,-1), 5),
            ]))
            story.append(lt)
        else:
            story.append(body("No sessions found for the selected period."))
        story.append(sp(20))
        story.append(HRFlowable(width="100%", thickness=1, color=LGRAY, spaceAfter=8, spaceBefore=4))
        story.append(small("Auto-generated by MindTrack."))
        story.append(small(f"Mentor: {mentor}  |  Student: {name}  |  {datetime.now().strftime('%d %b %Y %H:%M')}"))

        doc.build(story)
        buf.seek(0)
        safe_name = name.replace(" ", "_")
        return send_file(buf, mimetype="application/pdf", as_attachment=True,
                         download_name=f"{report_type}_report_{safe_name}_{datetime.now().strftime('%Y%m%d')}.pdf")

    except ImportError:
        return jsonify({"error": "reportlab not installed. Run: pip install reportlab"}), 500
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


# ─────────────────────────────────────────────────────────────
# FILE UPLOADS — mentee submits work, mentor views/downloads
# ─────────────────────────────────────────────────────────────
from werkzeug.utils import secure_filename

UPLOAD_BASE = os.path.join("data", "uploads")
MAX_UPLOAD_MB = 20

def _upload_dir(uid: str) -> str:
    safe = "".join(c for c in uid if c.isalnum() or c in ("_", "-"))
    path = os.path.join(UPLOAD_BASE, safe)
    os.makedirs(path, exist_ok=True)
    return path

def _fmt_size(b: int) -> str:
    if b < 1024:       return f"{b} B"
    if b < 1024**2:    return f"{b/1024:.1f} KB"
    return f"{b/1024**2:.1f} MB"


@app.route("/upload_work", methods=["POST"])
@login_required
def upload_work():
    uid = session["user_id"]
    if session.get("role") != "mentee":
        return jsonify({"error": "mentees_only"}), 403

    if "file" not in request.files:
        return jsonify({"error": "No file in request"}), 400
    f = request.files["file"]
    if not f or not f.filename:
        return jsonify({"error": "Empty filename"}), 400

    if f.content_length and f.content_length > MAX_UPLOAD_MB * 1024 * 1024:
        return jsonify({"error": f"File too large (max {MAX_UPLOAD_MB}MB)"}), 400

    fname = secure_filename(f.filename)
    dest  = os.path.join(_upload_dir(uid), fname)
    f.save(dest)
    return jsonify({"ok": True, "name": fname, "size": _fmt_size(os.path.getsize(dest))})


@app.route("/my_uploads")
@login_required
def my_uploads():
    uid = session["user_id"]
    d   = _upload_dir(uid)
    files = []
    for fn in sorted(os.listdir(d), reverse=True):
        fp = os.path.join(d, fn)
        if os.path.isfile(fp):
            files.append({
                "name":        fn,
                "size":        _fmt_size(os.path.getsize(fp)),
                "uploaded_at": datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%d %b %Y %H:%M"),
            })
    return jsonify(files)


@app.route("/delete_upload/<path:fname>", methods=["POST"])
@login_required
def delete_upload(fname):
    uid  = session["user_id"]
    safe = secure_filename(fname)
    fp   = os.path.join(_upload_dir(uid), safe)
    if os.path.exists(fp):
        os.remove(fp)
    return jsonify({"ok": True})


@app.route("/mentor/uploads/<uid>")
@mentor_required
def mentor_view_uploads(uid):
    mentor_id = session["user_id"]
    users     = get_users()
    if uid not in users.get(mentor_id, {}).get("mentees", []):
        return jsonify({"error": "not_your_mentee"}), 403
    d     = _upload_dir(uid)
    files = []
    for fn in sorted(os.listdir(d), reverse=True):
        fp = os.path.join(d, fn)
        if os.path.isfile(fp):
            files.append({
                "name":        fn,
                "size":        _fmt_size(os.path.getsize(fp)),
                "uploaded_at": datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%d %b %Y %H:%M"),
            })
    return jsonify(files)


@app.route("/download_upload/<uid>/<path:fname>")
@mentor_required
def download_upload(uid, fname):
    mentor_id = session["user_id"]
    users     = get_users()
    if uid not in users.get(mentor_id, {}).get("mentees", []):
        abort(403)
    safe = secure_filename(fname)
    fp   = os.path.join(_upload_dir(uid), safe)
    if not os.path.exists(fp):
        abort(404)
    return send_file(fp, as_attachment=True, download_name=safe)


# ─────────────────────────────────────────────────────────────
# AI STATUS ENDPOINT
# ─────────────────────────────────────────────────────────────
@app.route("/ai_status")
def ai_status():
    return jsonify({
        "ai_available": _AI_AVAILABLE,
        "engine_loaded": _AI_ENGINE is not None,
        "lstm_loaded": bool(_AI_ENGINE and _AI_ENGINE.lstm),
        "files": {
            "llm":       os.path.exists(os.path.join(_HERE, "models", "llm_model_best.pt")),
            "tokenizer": os.path.exists(os.path.join(_HERE, "models", "tokenizer.pkl")),
            "rag":       os.path.exists(os.path.join(_HERE, "rag",    "rag_index.pkl")),
            "lstm":      os.path.exists(os.path.join(_HERE, "models", "lstm_trend.pt")),
        },
    })


# ─────────────────────────────────────────────────────────────
# STARTUP CLEANUP
# ─────────────────────────────────────────────────────────────
def startup_cleanup():
    import glob
    users   = load_users()
    changed = False

    for uid, u in list(users.items()):
        if u.get("role") != "mentor":
            continue
        clean = [m for m in u.get("mentees", [])
                 if m in users and users[m].get("role") == "mentee"]
        if clean != u.get("mentees", []):
            users[uid]["mentees"] = clean
            changed = True

    for uid, u in users.items():
        if u.get("role") != "mentee":
            continue
        m = u.get("mentor", "")
        if m and m in users and users[m].get("role") == "mentor":
            if uid not in users[m].get("mentees", []):
                users[m].setdefault("mentees", []).append(uid)
                changed = True

    if changed:
        save_users(users)
        print("MindTrack startup: cleaned up ghost/orphan mentee entries.")

    history_dir = os.path.join("data", "history")
    if os.path.exists(history_dir):
        valid_ids = set(users.keys())
        for fpath in glob.glob(os.path.join(history_dir, "*.json")):
            fname = os.path.splitext(os.path.basename(fpath))[0]
            if fname not in valid_ids:
                os.remove(fpath)
                print(f"MindTrack startup: removed orphan history file {fpath}")


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    startup_cleanup()
    print("MindTrack — starting on http://localhost:5000")
    print("Admin setup: manually set role='admin' in users.json for any @sastra.edu user")
    print("Install: pip install flask reportlab authlib")
    app.run(debug=True)