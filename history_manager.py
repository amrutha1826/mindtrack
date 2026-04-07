"""
history_manager.py
──────────────────
Manages per-student session history.
Each student's data lives in:   data/history/<user_id>.json

FULLY ISOLATED — student1's history NEVER touches student2's file.

Functions used by app.py:
  save_session(uid, features)
  get_history_summary(uid)
  get_study_ratio_sequence(uid, timeframe)
  get_full_history(uid)
  get_all_mentees_summary(uids)   ← used by mentor overview
"""

import json
import os
from datetime import datetime, timedelta

HISTORY_DIR = os.path.join("data", "history")


# ─────────────────────────────────────────────
# INTERNAL HELPERS
# ─────────────────────────────────────────────

def _history_path(uid: str) -> str:
    """Return path to this student's personal history file."""
    os.makedirs(HISTORY_DIR, exist_ok=True)
    # Sanitise uid so it can safely be used as a filename
    safe = "".join(c for c in uid if c.isalnum() or c in ("_", "-"))
    return os.path.join(HISTORY_DIR, f"{safe}.json")


def _load_history(uid: str) -> list:
    """Load list of session dicts for uid. Returns [] if none yet."""
    path = _history_path(uid)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, IOError):
        return []


def _save_history(uid: str, records: list):
    """Write the full list of session dicts for uid."""
    path = _history_path(uid)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────

def save_session(uid: str, features: dict):
    """
    Append one analysis session to uid's personal history file.
    Adds a timestamp automatically.
    """
    records = _load_history(uid)

    entry = {
        "date":               datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "timeframe":          features.get("timeframe", "daily"),
        "study_ratio":        features.get("study_ratio", 0),
        "distraction_ratio":  features.get("distraction_ratio", 0),
        "study_minutes":      features.get("study_minutes", 0),
        "distraction_minutes":features.get("distraction_minutes", 0),
        "total_minutes":      features.get("total_minutes", 0),
        "risk_level":         features.get("risk_level", ""),
        "performance":        features.get("performance", ""),
        "motivation":         features.get("motivation", ""),
        "trend_class":        features.get("trend_class", "stable"),
        "youtube_intent":     features.get("youtube_intent", "balanced"),
    }
    records.append(entry)
    _save_history(uid, records)


def get_full_history(uid: str) -> list:
    """Return the raw list of all session records for uid."""
    return _load_history(uid)


def get_history_summary(uid: str) -> dict:
    """
    Return a summary dict for uid:
      total_sessions, daily_sessions, unique_days_logged,
      avg_study_ratio, last_session, consistency_score,
      consistency_level, missing_days, burnout_risk,
      disengaged_student, trend_available,
      available_for_lstm, trend_series
    """
    records = _load_history(uid)

    if not records:
        return {
            "total_sessions":     0,
            "daily_sessions":     0,
            "unique_days_logged": 0,
            "avg_study_ratio":    0,
            "last_session":       None,
            "consistency_score":  None,
            "consistency_level":  "no_data",
            "missing_days":       0,
            "burnout_risk":       False,
            "disengaged_student": False,
            "trend_available":    False,
            "available_for_lstm": {"weekly": 0, "monthly": 0},
            "trend_series":       [],
            "risk_level_latest":  None,
        }

    # Daily records only (for trend / consistency analysis)
    daily = [r for r in records if r.get("timeframe") == "daily"]

    # Unique calendar days that have at least one entry
    unique_days = sorted(set(r["date"][:10] for r in daily))
    n_days = len(unique_days)

    # Average study ratio across ALL sessions
    ratios = [r["study_ratio"] for r in records if r.get("study_ratio") is not None]
    avg    = round(sum(ratios) / len(ratios), 4) if ratios else 0

    # Last session timestamp
    last = max((r["date"] for r in records), default=None)

    # Consistency: std-dev of daily study ratios (lower = more consistent)
    daily_ratios = [r["study_ratio"] for r in daily if r.get("study_ratio") is not None]
    if len(daily_ratios) >= 2:
        mean = sum(daily_ratios) / len(daily_ratios)
        variance = sum((x - mean) ** 2 for x in daily_ratios) / len(daily_ratios)
        std = variance ** 0.5
        consistency_score = round(std, 4)
        if std < 0.05:
            consistency_level = "very_consistent"
        elif std < 0.12:
            consistency_level = "consistent"
        elif std < 0.20:
            consistency_level = "moderate"
        else:
            consistency_level = "volatile"
    else:
        consistency_score = None
        consistency_level = "insufficient_data"

    # Missing days: gap between first and last date
    missing_count = 0
    if n_days >= 2:
        first_d = datetime.strptime(unique_days[0],  "%Y-%m-%d")
        last_d  = datetime.strptime(unique_days[-1], "%Y-%m-%d")
        all_days = set()
        d = first_d
        while d <= last_d:
            all_days.add(d.strftime("%Y-%m-%d"))
            d += timedelta(days=1)
        missing_count = len(all_days - set(unique_days))

    # Burnout: very high study ratio for 5+ consecutive days
    burnout_risk = False
    if len(daily_ratios) >= 5:
        if all(r > 0.85 for r in daily_ratios[-5:]):
            burnout_risk = True

    # Disengaged: study ratio < 0.10 for last 3+ days
    disengaged = False
    if len(daily_ratios) >= 3:
        if all(r < 0.10 for r in daily_ratios[-3:]):
            disengaged = True

    # Trend series for chart (date + ratio)
    trend_series = [{"date": d, "ratio": r["study_ratio"]}
                    for r in daily for d in [r["date"][:10]]]
    # Deduplicate — keep latest per day
    ts_dict = {}
    for item in trend_series:
        ts_dict[item["date"]] = item["ratio"]
    trend_series = [{"date": d, "ratio": ts_dict[d]}
                    for d in sorted(ts_dict.keys())]

    return {
        "total_sessions":     len(records),
        "daily_sessions":     len(daily),
        "unique_days_logged": n_days,
        "avg_study_ratio":    avg,
        "last_session":       last,
        "consistency_score":  consistency_score,
        "consistency_level":  consistency_level,
        "missing_days":       missing_count,
        "burnout_risk":       burnout_risk,
        "disengaged_student": disengaged,
        "trend_available":    n_days >= 3,
        "available_for_lstm": {
            "weekly":  min(n_days, 7),
            "monthly": min(n_days, 30),
        },
        "trend_series":      trend_series,
        "risk_level_latest": records[-1].get("risk_level") if records else None,
    }


def get_study_ratio_sequence(uid: str, timeframe: str = "monthly") -> dict:
    """
    Returns a sequence of daily study_ratio values for the given window,
    plus a list of missing days within that window.

    timeframe:
      daily   → today's entries only (no sequence / trend needed)
      weekly  → last 7 calendar days
      monthly → last 30 calendar days
      yearly  → last 365 calendar days
    """
    records = _load_history(uid)
    daily   = [r for r in records if r.get("timeframe") == "daily"]

    now   = datetime.now()
    today = now.strftime("%Y-%m-%d")

    windows = {
        "daily":   0,
        "weekly":  7,
        "monthly": 30,
        "yearly":  365,
    }
    days_back = windows.get(timeframe, 30)

    if days_back == 0:
        # daily — just return today's ratio if available
        today_recs = [r for r in daily if r["date"].startswith(today)]
        ratio = round(sum(r["study_ratio"] for r in today_recs) / len(today_recs), 4) if today_recs else None
        return {
            "sequence":     [ratio] if ratio is not None else [],
            "dates":        [today] if ratio is not None else [],
            "missing_days": [],
            "missing_count": 0,
        }

    # Build expected date range
    cutoff = (now - timedelta(days=days_back)).strftime("%Y-%m-%d")
    expected_dates = []
    d = datetime.strptime(cutoff, "%Y-%m-%d") + timedelta(days=1)
    while d <= now:
        expected_dates.append(d.strftime("%Y-%m-%d"))
        d += timedelta(days=1)

    # Latest study_ratio per day from the daily records
    day_ratio: dict = {}
    for r in daily:
        day = r["date"][:10]
        if day >= cutoff:
            # Keep latest entry per day (records are appended in order)
            day_ratio[day] = r["study_ratio"]

    sequence     = []
    dates_out    = []
    missing_days = []

    for day in expected_dates:
        if day in day_ratio:
            sequence.append(day_ratio[day])
            dates_out.append(day)
        else:
            missing_days.append(day)

    return {
        "sequence":     sequence,
        "dates":        dates_out,
        "missing_days": missing_days,
        "missing_count": len(missing_days),
    }


def get_all_mentees_summary(uids: list) -> list:
    """Return list of summary dicts for each uid in uids."""
    return [{"uid": uid, **get_history_summary(uid)} for uid in uids]


def get_today_session_count(uid: str) -> int:
    """Return how many sessions were recorded today for uid."""
    records = _load_history(uid)
    today   = datetime.now().strftime("%Y-%m-%d")
    return sum(1 for r in records if r.get("date","").startswith(today))


def get_daily_bars(uid: str, week_offset: int = 0) -> dict:
    """
    Return per-day study + distraction minutes for a 7-day window.
    week_offset=0  → current week (Mon–today or Mon–Sun)
    week_offset=-1 → previous week, etc.

    Returns:
      days      : list of 7 date strings  YYYY-MM-DD
      study     : list of 7 study-minute totals (latest session per day)
      distract  : list of 7 distraction-minute totals (latest session per day)
      has_data  : list of 7 booleans
    """
    records = _load_history(uid)
    # Use all records (daily + weekly etc.) — latest entry per day
    day_map: dict = {}
    for r in records:
        day = r.get("date","")[:10]
        if not day:
            continue
        # Keep latest (records appended in order, so last wins)
        day_map[day] = r

    now = datetime.now()
    # Find Monday of the current week
    monday_this = now - timedelta(days=now.weekday())
    monday = monday_this + timedelta(weeks=week_offset)
    monday = monday.replace(hour=0,minute=0,second=0,microsecond=0)

    days     = []
    study    = []
    distract = []
    has_data = []

    for i in range(7):
        d = monday + timedelta(days=i)
        ds = d.strftime("%Y-%m-%d")
        days.append(ds)
        rec = day_map.get(ds)
        if rec:
            study.append(float(rec.get("study_minutes", 0)))
            distract.append(float(rec.get("distraction_minutes", 0)))
            has_data.append(True)
        else:
            study.append(0.0)
            distract.append(0.0)
            has_data.append(False)

    return {
        "days":       days,
        "study":      study,
        "distract":   distract,
        "has_data":   has_data,
        "week_offset": week_offset,
        "week_label": f"{days[0]}  →  {days[6]}",
    }