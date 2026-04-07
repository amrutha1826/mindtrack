"""
STEP 7 — Interactive App (FINAL VERSION)
UPDATED:
  - Session history auto-saved after every entry
  - LSTM gets sequence from saved history automatically
  - User NEVER pastes study_ratio values manually
  - Trend shown with clear explanation of data source
  - History viewer added to menu

Run: python step7_app.py
"""

import os
import sys

REQUIRED = [
    ("models/llm_model_best.pt", "LLM model",  "python step4_train_llm.py"),
    ("models/tokenizer.pkl",     "Tokenizer",   "python step3_tokenizer.py"),
    ("rag/rag_index.pkl",        "RAG index",   "python step5_build_rag.py"),
]
LSTM_PATH = "models/lstm_trend.pt"

def check_requirements():
    ok = True
    for path, name, fix in REQUIRED:
        if not os.path.exists(path):
            print(f"  Missing {name} — run: {fix}")
            ok = False
    return ok

BANNER = """
+----------------------------------------------------------+
|   STUDENT BEHAVIORAL MONITORING & INSIGHT SYSTEM        |
|   LLM from Scratch  +  RAG  +  LSTM Trend Detection     |
+----------------------------------------------------------+"""


# ─────────────────────────────────────────────
# INPUT HELPERS
# ─────────────────────────────────────────────

def get_float(prompt, default=0.0):
    while True:
        try:
            raw = input(f"  {prompt} [default {default}]: ").strip()
            return float(raw) if raw else default
        except ValueError:
            print("  Please enter a number.")

def get_choice(prompt, choices):
    opts = " / ".join(choices)
    while True:
        raw = input(f"  {prompt} [{opts}]: ").strip().lower()
        if raw in choices:
            return raw
        for c in choices:
            if raw == c[0]:
                return c
        print(f"  Choose one of: {opts}")


def collect_app_usage(timeframe: str) -> dict:
    """Collect today's app usage. No trend question asked."""
    print(f"\n  --- Enter App Usage for {timeframe.upper()} ---")
    print("  (press ENTER to use 0 as default)\n")

    instagram_min     = get_float("Instagram minutes")
    youtube_min       = get_float("YouTube minutes (total)")
    snapchat_min      = get_float("Snapchat minutes")
    netflix_min       = get_float("Netflix / streaming minutes")
    study_app_min     = get_float("Study app minutes (Notion, Khan Academy, etc.)")
    offline_study_min = get_float("Offline study minutes (books, notes, no screen)")

    print()
    print("  YouTube usage intent:")
    print("    study       = mostly lectures / tutorials")
    print("    entertainment = mostly videos / entertainment")
    print("    balanced    = mix of both")
    youtube_intent = get_choice("YouTube intent", ["study", "entertainment", "balanced"])

    return {
        "instagram_min":      instagram_min,
        "youtube_min":        youtube_min,
        "snapchat_min":       snapchat_min,
        "netflix_min":        netflix_min,
        "study_app_min":      study_app_min,
        "offline_study_min":  offline_study_min,
        "youtube_intent":     youtube_intent,
    }


# ─────────────────────────────────────────────
# REPORT PRINTER
# ─────────────────────────────────────────────

RISK_DISPLAY = {
    "high_risk":     "!!! HIGH RISK !!!",
    "moderate_risk": "~ MODERATE RISK ~",
    "low_risk":      "*** LOW RISK ***",
}

MOTIVATION_MSGS = {
    "high_achiever":         "You are performing at the top level. Keep it up!",
    "consistent_performer":  "Consistency is your strength. Stay steady.",
    "rising_star":           "You are improving — keep that momentum going!",
    "steady_learner":        "You are on track. Small daily gains matter.",
    "recovering_student":    "You are turning things around. Keep going!",
    "at_risk_student":       "Urgent: a structured plan is needed right now.",
    "needs_attention":       "A bit more focus will make a big difference.",
}

def print_report(features, result):
    risk    = RISK_DISPLAY.get(features["risk_level"], features["risk_level"])
    motiv_m = MOTIVATION_MSGS.get(features["motivation"], "")
    trend_s = features.get("trend_source", "")

    print("\n" + "=" * 62)
    print("  STUDENT BEHAVIORAL INSIGHT REPORT")
    print("=" * 62)
    print(f"  Timeframe        : {features['timeframe'].upper()}")
    print(f"  Risk             : {risk}")
    print(f"  Performance      : {features['performance'].upper()}")
    print(f"  Profile          : {features['motivation'].replace('_',' ').title()}")

    if features["timeframe"] == "daily":
        print(f"  Trend            : N/A (daily — single data point)")
    else:
        print(f"  Trend (LSTM)     : {features['trend_class'].upper()}")
        print(f"  Trend Source     : {trend_s}")

    print("-" * 62)
    print(f"  Study App        : {features['study_app_min']} min")
    print(f"  Offline Study    : {features['offline_study_min']} min")
    print(f"  YouTube ({features['youtube_intent']:13s}): {features['youtube_min']} min")
    print(f"  Instagram        : {features['instagram_min']} min")
    print(f"  Snapchat         : {features['snapchat_min']} min")
    print(f"  Netflix          : {features['netflix_min']} min")
    print("-" * 62)
    soc_ent = features["social_minutes"] + features["entertainment_minutes"]
    print(f"  Total Study      : {features['study_minutes']} min  ({features['study_ratio']:.1%})")
    print(f"  Total Distract   : {soc_ent:.0f} min  ({features['distraction_ratio']:.1%})")
    print(f"  Total Screen     : {features['total_minutes']} min")
    print("=" * 62)
    print("  AI INSIGHT (LLM + RAG):")
    print()

    words, line = result["insight"].split(), ""
    for w in words:
        if len(line) + len(w) + 1 > 58:
            print(f"    {line}")
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        print(f"    {line}")

    print()
    if motiv_m:
        print(f"  Motivation: {motiv_m}")

    if result.get("similar_cases"):
        print("-" * 62)
        print("  RAG Similar Cases:")
        for i, c in enumerate(result["similar_cases"][:2], 1):
            print(f"  [{i}] Sim={c['similarity_score']:.3f} | {c['risk_level']}")
            print(f"      {c['insight'][:85]}...")
    print("=" * 62)


# ─────────────────────────────────────────────
# MENU ACTIONS
# ─────────────────────────────────────────────

def menu_enter_data(engine):
    from step6_inference import compute_context_from_raw
    from history_manager import get_study_ratio_sequence, save_session, get_history_summary

    print("\n  Select timeframe:")
    timeframe = get_choice("Timeframe", ["daily", "weekly", "monthly", "yearly"])

    # Show how much history is available for LSTM
    if timeframe != "daily":
        summary = get_history_summary()
        avail   = summary.get("available_for_lstm", {}).get(timeframe, 0)
        needed  = {"weekly": 7, "monthly": 30, "yearly": 90}[timeframe]
        print(f"\n  History available: {avail}/{needed} daily sessions saved")
        if avail < 3:
            print(f"  (Not enough history yet — trend will be 'stable' until")
            print(f"   you use the app for {3 - avail} more daily sessions)")
        elif avail < needed:
            print(f"  (LSTM will use {avail} sessions. More sessions = better trend accuracy)")
        else:
            print(f"  (LSTM will use last {needed} sessions for trend detection)")

    usage = collect_app_usage(timeframe)

    # Get sequence from saved history — NO manual input needed
    history = get_study_ratio_sequence(timeframe)

    if timeframe != "daily" and history:
        print(f"\n  LSTM using {len(history)} saved sessions for trend detection...")
    elif timeframe != "daily":
        print(f"\n  No history yet — trend set to stable.")

    print("\n  Generating insight...")

    features = compute_context_from_raw(
        timeframe  = timeframe,
        history    = history,           # from saved history file
        lstm_model = engine.lstm,       # LSTM predicts trend
        device     = engine.device,
        **usage,
    )

    result = engine.generate_insight(features["context"], use_rag=True)
    print_report(features, result)

    # AUTO-SAVE this session to history
    save_session(features)
    print(f"\n  Session saved to history. ({features['study_ratio']:.1%} study ratio recorded)")

    input("\n  Press ENTER to return to menu...")


def menu_demo(engine):
    from step6_inference import compute_context_from_raw

    CASES = [
        {
            "label":     "HIGH RISK — Daily (no trend, single point)",
            "timeframe": "daily",
            "usage": dict(instagram_min=95, youtube_min=130, snapchat_min=70,
                          netflix_min=80, study_app_min=25, offline_study_min=15,
                          youtube_intent="entertainment"),
            # Daily: empty history, trend = N/A
            "history": [],
            "note": "trend is N/A for daily — makes no sense for single day",
        },
        {
            "label":     "RISING STAR — Weekly (LSTM sees improving history)",
            "timeframe": "weekly",
            "usage": dict(instagram_min=40, youtube_min=90, snapchat_min=20,
                          netflix_min=30, study_app_min=150, offline_study_min=120,
                          youtube_intent="study"),
            # Last 7 days showing clear improvement
            "history": [0.28, 0.33, 0.37, 0.42, 0.47, 0.53, 0.58],
            "note": "LSTM reads 7-day history → predicts positive trend",
        },
        {
            "label":     "BURNOUT — Monthly (LSTM sees declining history)",
            "timeframe": "monthly",
            "usage": dict(instagram_min=80, youtube_min=110, snapchat_min=55,
                          netflix_min=60, study_app_min=60, offline_study_min=40,
                          youtube_intent="entertainment"),
            # Last 30 days showing decline
            "history": [round(0.70 - i*0.013, 3) for i in range(30)],
            "note": "LSTM reads 30-day history → predicts negative trend",
        },
        {
            "label":     "CONSISTENT — Yearly (LSTM sees stable history)",
            "timeframe": "yearly",
            "usage": dict(instagram_min=30, youtube_min=90, snapchat_min=15,
                          netflix_min=25, study_app_min=200, offline_study_min=150,
                          youtube_intent="balanced"),
            # Last 90 days flat around 0.60
            "history": [round(0.60 + (i%7)*0.01 - 0.03, 3) for i in range(90)],
            "note": "LSTM reads 90-day history → predicts stable trend",
        },
    ]

    print("\n  Running 4 demo cases showing the full flow...\n")
    for case in CASES:
        label = case["label"]
        note  = case["note"]
        print(f"\n{'─'*62}")
        print(f"  CASE: {label}")
        print(f"  Note: {note}")
        if case["history"]:
            seq_str = ", ".join(str(v) for v in case["history"][:7])
            if len(case["history"]) > 7:
                seq_str += f"... ({len(case['history'])} values)"
            print(f"  History passed to LSTM: [{seq_str}]")

        features = compute_context_from_raw(
            timeframe  = case["timeframe"],
            history    = case["history"],
            lstm_model = engine.lstm,
            device     = engine.device,
            **case["usage"],
        )
        result = engine.generate_insight(features["context"])
        print_report(features, result)

    input("\n  Press ENTER to return to menu...")


def menu_history(engine):
    from history_manager import get_history_summary, load_history, clear_history

    summary = get_history_summary()
    print("\n" + "=" * 62)
    print("  SESSION HISTORY")
    print("=" * 62)

    if summary.get("total") == 0 or summary.get("total_sessions", 0) == 0:
        print("  No sessions saved yet.")
        print("  Every time you enter data in option [1], it gets saved here.")
        print("  After 3+ daily sessions, LSTM can start detecting trends.")
    else:
        print(f"  Total sessions saved  : {summary['total_sessions']}")
        print(f"  Daily sessions        : {summary['daily_sessions']}")
        print(f"  Average study ratio   : {summary['avg_study_ratio']:.1%}")
        print(f"  Last session          : {summary['last_session']}")
        print()
        print(f"  LSTM data available:")
        avail = summary.get("available_for_lstm", {})
        print(f"    Weekly  (needs 7)  : {avail.get('weekly',0)} sessions")
        print(f"    Monthly (needs 30) : {avail.get('monthly',0)} sessions")
        print(f"    Yearly  (needs 90) : {avail.get('yearly',0)} sessions")
        print()
        if summary.get("trend_available"):
            print("  LSTM trend detection: ACTIVE (3+ sessions available)")
        else:
            print("  LSTM trend detection: NOT YET (need 3+ daily sessions)")

        # Show last 10 sessions
        history = load_history()
        if history:
            print()
            print(f"  Recent sessions (last {min(10, len(history))}):")
            print(f"  {'Date':20s} {'TF':8s} {'Study%':8s} {'Risk':16s} {'Trend'}")
            print("  " + "-"*60)
            for r in history[-10:]:
                print(f"  {r.get('date','?'):20s} "
                      f"{r.get('timeframe','?'):8s} "
                      f"{r.get('study_ratio',0):.1%}    "
                      f"{r.get('risk_level','?'):16s} "
                      f"{r.get('trend_class','?')}")

    print()
    choice = input("  [C] Clear all history   [ENTER] Back: ").strip().lower()
    if choice == "c":
        confirm = input("  Are you sure? This cannot be undone [yes/no]: ").strip().lower()
        if confirm == "yes":
            clear_history()
    input("\n  Press ENTER to return to menu...")


def menu_about(engine):
    lstm_ok  = os.path.exists(LSTM_PATH)
    lstm_str = "Loaded and active" if lstm_ok else "Not found (run step4b)"

    print(f"""
  +----------------------------------------------------------+
  |  HOW THIS SYSTEM WORKS                                  |
  |                                                         |
  |  STEP 1: You enter today's app usage                    |
  |    - Instagram, YouTube, Snapchat, Netflix minutes      |
  |    - Study app + Offline study minutes                  |
  |    - YouTube intent (study/entertainment/balanced)      |
  |                                                         |
  |  STEP 2: Feature engineering (automatic)                |
  |    - study_ratio = study_mins / total_mins              |
  |    - distraction_ratio = (social+ent) / total_mins      |
  |    - risk_level, performance, motivation computed        |
  |                                                         |
  |  STEP 3: Trend detection (automatic via LSTM)           |
  |    - Daily   → trend = N/A (one point = no trend)       |
  |    - Weekly  → LSTM reads last 7 saved daily sessions   |
  |    - Monthly → LSTM reads last 30 saved daily sessions  |
  |    - Yearly  → LSTM reads last 90 saved daily sessions  |
  |    - LSTM status: {lstm_str:<30s}  |
  |                                                         |
  |  STEP 4: RAG retrieval (automatic)                      |
  |    - Finds top-3 similar historical cases               |
  |    - Uses TF-IDF + cosine similarity                    |
  |                                                         |
  |  STEP 5: LLM generates insight (automatic)              |
  |    - Transformer reads context + RAG examples           |
  |    - Autoregressively generates insight text            |
  |                                                         |
  |  STEP 6: Session saved to history (automatic)           |
  |    - study_ratio saved for future LSTM trend detection  |
  |    - File: data/student_history.json                    |
  +----------------------------------------------------------+""")
    input("\n  Press ENTER to return to menu...")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print(BANNER)
    if not check_requirements():
        sys.exit(1)

    print("\n  Loading system...")
    from step6_inference import InsightEngine
    engine = InsightEngine(
        model_path     = "models/llm_model_best.pt",
        tokenizer_path = "models/tokenizer.pkl",
        rag_path       = "rag/rag_index.pkl",
        lstm_path      = LSTM_PATH,
    )
    print("  System ready!")

    while True:
        print("\n" + "-" * 50)
        print("  MAIN MENU")
        print("-" * 50)
        print("  [1]  Enter Today's Data → Generate Insight")
        print("  [2]  Run Demo (4 cases showing full flow)")
        print("  [3]  View Session History")
        print("  [4]  How This System Works")
        print("  [0]  Exit")
        print("-" * 50)
        ch = input("  Enter choice: ").strip()

        if ch == "1":   menu_enter_data(engine)
        elif ch == "2": menu_demo(engine)
        elif ch == "3": menu_history(engine)
        elif ch == "4": menu_about(engine)
        elif ch == "0":
            print("\n  Goodbye!\n")
            break
        else:
            print("  Invalid choice.")


if __name__ == "__main__":
    main()