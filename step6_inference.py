"""
STEP 6 — Inference Engine
UPDATED:
  - Daily: no trend computed (single point = meaningless)
  - Weekly/Monthly/Yearly: LSTM auto-predicts trend from history
  - User is NEVER asked to input a trend number manually

Run: python step6_inference.py
"""

import torch
import torch.nn.functional as F
import os
import numpy as np

from step3_tokenizer import WordTokenizer
from step4_train_llm import TransformerLLM
from step4b_train_lstm import LSTMTrendPredictor
from step5_build_rag import RAGRetriever


# ─────────────────────────────────────────────
# FEATURE CLASSIFICATION HELPERS
# ─────────────────────────────────────────────

def classify_study(r):
    return "high" if r >= 0.55 else ("medium" if r >= 0.30 else "low")

def classify_distraction(r):
    return "high" if r >= 0.55 else ("medium" if r >= 0.25 else "low")


# ─────────────────────────────────────────────
# CORE FEATURE ENGINEERING
# ─────────────────────────────────────────────

def compute_raw_features(
    instagram_min: float,
    youtube_min: float,
    snapchat_min: float,
    netflix_min: float,
    study_app_min: float,
    offline_study_min: float,
    youtube_intent: str,
) -> dict:
    """
    Computes study_ratio, distraction_ratio, and related values
    from raw app usage minutes.
    Returns a dict of computed values (no trend yet).
    """
    if youtube_intent == "study":
        yt_study, yt_ent = youtube_min * 0.80, youtube_min * 0.20
    elif youtube_intent == "entertainment":
        yt_study, yt_ent = youtube_min * 0.10, youtube_min * 0.90
    else:
        yt_study, yt_ent = youtube_min * 0.40, youtube_min * 0.60

    social_m   = instagram_min + snapchat_min
    ent_m      = netflix_min + yt_ent
    study_m    = study_app_min + offline_study_min + yt_study
    total_m    = social_m + ent_m + study_m or 1.0

    study_r      = study_m / total_m
    distract_r   = (social_m + ent_m) / total_m

    return {
        "study_minutes":         round(study_m, 1),
        "social_minutes":        round(social_m, 1),
        "entertainment_minutes": round(ent_m, 1),
        "total_minutes":         round(total_m, 1),
        "study_ratio":           round(study_r, 4),
        "distraction_ratio":     round(distract_r, 4),
    }


def build_context_and_features(
    timeframe: str,
    raw: dict,
    trend_class: str,          # computed externally — LSTM or "stable" for daily
    youtube_intent: str,
    instagram_min: float,
    youtube_min: float,
    snapchat_min: float,
    netflix_min: float,
    study_app_min: float,
    offline_study_min: float,
) -> dict:
    """
    Builds the full feature dict and LLM context string.
    trend_class is always passed in — computed by LSTM or set to 'stable' for daily.
    """
    s_class = classify_study(raw["study_ratio"])
    d_class = classify_distraction(raw["distraction_ratio"])

    if s_class == "high" and d_class == "low":
        risk = "low_risk"
    elif s_class == "low" and d_class == "high":
        risk = "high_risk"
    else:
        risk = "moderate_risk"

    score = raw["study_ratio"] * 50 - raw["distraction_ratio"] * 30
    if trend_class == "positive": score += 5
    elif trend_class == "negative": score -= 5

    if score >= 25:    perf = "excellent"
    elif score >= 10:  perf = "good"
    elif score >= 0:   perf = "average"
    elif score >= -10: perf = "below_average"
    else:              perf = "poor"

    if s_class == "high" and trend_class == "positive":    motiv = "high_achiever"
    elif s_class == "high" and trend_class == "stable":    motiv = "consistent_performer"
    elif s_class == "medium" and trend_class == "positive": motiv = "rising_star"
    elif s_class == "medium" and trend_class == "stable":  motiv = "steady_learner"
    elif s_class == "low" and trend_class == "positive":   motiv = "recovering_student"
    elif s_class == "low" and trend_class == "negative":   motiv = "at_risk_student"
    else:                                                   motiv = "needs_attention"

    wm_label  = "strong" if raw["study_ratio"] > 0.5 else "weak"
    vol_label = "low"

    context = (
        f"timeframe {timeframe} "
        f"study_ratio {s_class} "
        f"distraction_ratio {d_class} "
        f"weekly_mean {wm_label} "
        f"monthly_volatility {vol_label} "
        f"yearly_trend {trend_class} "
        f"youtube_intent {youtube_intent} "
        f"risk_level {risk} "
        f"performance {perf} "
        f"motivation {motiv}"
    )

    return {
        "timeframe":             timeframe,
        "instagram_min":         round(instagram_min, 1),
        "youtube_min":           round(youtube_min, 1),
        "snapchat_min":          round(snapchat_min, 1),
        "netflix_min":           round(netflix_min, 1),
        "study_app_min":         round(study_app_min, 1),
        "offline_study_min":     round(offline_study_min, 1),
        "youtube_intent":        youtube_intent,
        "study_minutes":         raw["study_minutes"],
        "social_minutes":        raw["social_minutes"],
        "entertainment_minutes": raw["entertainment_minutes"],
        "total_minutes":         raw["total_minutes"],
        "study_ratio":           raw["study_ratio"],
        "distraction_ratio":     raw["distraction_ratio"],
        "study_ratio_class":     s_class,
        "distraction_class":     d_class,
        "trend_class":           trend_class,
        "risk_level":            risk,
        "performance":           perf,
        "motivation":            motiv,
        "context":               context,
    }


# ─────────────────────────────────────────────
# HIGH-LEVEL ENTRY POINT (used by step7_app)
# ─────────────────────────────────────────────

def compute_context_from_raw(
    timeframe: str,
    instagram_min: float,
    youtube_min: float,
    snapchat_min: float,
    netflix_min: float,
    study_app_min: float,
    offline_study_min: float,
    youtube_intent: str,
    history: list = None,       # list of past study_ratio floats for LSTM
    lstm_model=None,            # LSTMTrendPredictor instance (optional)
    device: str = "cpu",
) -> dict:
    """
    Main feature engineering function.

    Trend logic:
      - daily   → always 'stable' (single point, no history meaningful)
      - weekly/monthly/yearly → if history provided + lstm loaded → LSTM predicts
                                else → 'stable' fallback
    """
    raw = compute_raw_features(
        instagram_min, youtube_min, snapchat_min,
        netflix_min, study_app_min, offline_study_min, youtube_intent
    )

    # ── Trend decision ──
    if timeframe == "daily":
        trend_class  = "stable"
        trend_source = "N/A (daily — single point)"
    elif lstm_model is not None and history and len(history) >= 3:
        trend_class  = lstm_model.predict_trend(history, device=device)
        trend_source = f"LSTM ({len(history)} history points)"
    else:
        # Fallback: simple slope on whatever history we have
        if history and len(history) >= 2:
            slope = float(np.polyfit(range(len(history)), history, 1)[0])
            if slope > 0.005:   trend_class = "positive"
            elif slope < -0.005: trend_class = "negative"
            else:                trend_class = "stable"
            trend_source = f"linear slope ({len(history)} pts)"
        else:
            trend_class  = "stable"
            trend_source = "default (no history)"

    features = build_context_and_features(
        timeframe, raw, trend_class, youtube_intent,
        instagram_min, youtube_min, snapchat_min,
        netflix_min, study_app_min, offline_study_min,
    )
    features["trend_source"] = trend_source
    return features


# ─────────────────────────────────────────────
# INFERENCE ENGINE
# ─────────────────────────────────────────────

class InsightEngine:
    def __init__(self, model_path, tokenizer_path, rag_path,
                 lstm_path=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print("  Loading tokenizer...")
        self.tokenizer = WordTokenizer.load(tokenizer_path)
        print(f"  Vocab size: {self.tokenizer.vocab_size}")

        print("  Loading LLM model...")
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        cfg  = ckpt["config"]
        self.model = TransformerLLM(
            vocab_size  = cfg["vocab_size"],
            embed_dim   = cfg["embed_dim"],
            num_heads   = cfg["num_heads"],
            num_layers  = cfg["num_layers"],
            ff_dim      = cfg["ff_dim"],
            max_seq_len = cfg["max_seq_len"],
            dropout     = 0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        print(f"  LLM loaded on {self.device}")

        # ── LSTM (optional) ──
        self.lstm = None
        if lstm_path and os.path.exists(lstm_path):
            print("  Loading LSTM trend predictor...")
            self.lstm = LSTMTrendPredictor.load(lstm_path, device=self.device)
            print("  LSTM loaded")
        else:
            print("  LSTM not found — trend will use linear fallback")

        print("  Loading RAG index...")
        self.rag = RAGRetriever.load(rag_path)
        print("  All components ready!\n")

    def generate_insight(self, context, use_rag=True,
                         max_new_tokens=100, temperature=0.75, top_k=40):
        similar_cases = []
        if use_rag:
            similar_cases = self.rag.retrieve(context, top_k=3)

        prompt_ids = self.tokenizer.encode(context, add_special=True)
        if prompt_ids and prompt_ids[-1] == self.tokenizer.eos_id:
            prompt_ids[-1] = self.tokenizer.sep_id

        generated = self.model.generate(
            prompt_ids, self.tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            device=self.device,
        )
        return {"insight": generated, "context": context, "similar_cases": similar_cases}


# ─────────────────────────────────────────────
# REPORT FORMATTER
# ─────────────────────────────────────────────

RISK_DISPLAY = {
    "high_risk":     "!!! HIGH RISK !!!",
    "moderate_risk": "~ MODERATE RISK ~",
    "low_risk":      "*** LOW RISK ***",
}

def format_report(features, result):
    lines = [
        "\n" + "=" * 62,
        "  STUDENT BEHAVIORAL INSIGHT REPORT",
        "=" * 62,
        f"  Timeframe        : {features['timeframe'].upper()}",
        f"  Risk             : {RISK_DISPLAY.get(features['risk_level'], features['risk_level'])}",
        f"  Performance      : {features['performance'].upper()}",
        f"  Profile          : {features['motivation'].replace('_',' ').title()}",
        f"  Trend            : {features['trend_class'].upper()}  [{features.get('trend_source','computed')}]",
        "-" * 62,
        f"  Study App        : {features['study_app_min']} min",
        f"  Offline Study    : {features['offline_study_min']} min",
        f"  YouTube ({features['youtube_intent']:13s}): {features['youtube_min']} min",
        f"  Instagram        : {features['instagram_min']} min",
        f"  Snapchat         : {features['snapchat_min']} min",
        f"  Netflix          : {features['netflix_min']} min",
        "-" * 62,
        f"  Total Study      : {features['study_minutes']} min  ({features['study_ratio']:.1%})",
        f"  Total Distract   : {features['social_minutes'] + features['entertainment_minutes']:.0f} min  ({features['distraction_ratio']:.1%})",
        f"  Total Screen     : {features['total_minutes']} min",
        "=" * 62,
        "  AI INSIGHT (LLM + RAG):",
        "",
    ]

    words, line = result["insight"].split(), ""
    for w in words:
        if len(line) + len(w) + 1 > 58:
            lines.append(f"    {line}")
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        lines.append(f"    {line}")

    lines.append("")
    if result.get("similar_cases"):
        lines += ["-" * 62, "  RAG Top Similar Cases:"]
        for i, c in enumerate(result["similar_cases"][:2], 1):
            lines.append(f"  [{i}] Sim={c['similarity_score']:.3f} | Risk={c['risk_level']}")
            lines.append(f"      {c['insight'][:90]}...")
    lines.append("=" * 62)
    return "\n".join(lines)


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────

def main():
    print("=" * 62)
    print("STEP 6 — Inference Demo")
    print("=" * 62)

    for path, name in [
        ("models/llm_model_best.pt", "LLM"),
        ("models/tokenizer.pkl",     "Tokenizer"),
        ("rag/rag_index.pkl",        "RAG"),
    ]:
        if not os.path.exists(path):
            print(f"  Missing {name}: {path}")
            return

    engine = InsightEngine(
        model_path     = "models/llm_model_best.pt",
        tokenizer_path = "models/tokenizer.pkl",
        rag_path       = "rag/rag_index.pkl",
        lstm_path      = "models/lstm_trend.pt",
    )

    # Daily — no trend
    print("\n  DEMO 1: Daily (no trend)")
    f1 = compute_context_from_raw(
        timeframe="daily",
        instagram_min=90, youtube_min=120, snapchat_min=60,
        netflix_min=80, study_app_min=30, offline_study_min=15,
        youtube_intent="entertainment",
        history=None,                  # daily — no history needed
        lstm_model=engine.lstm,
    )
    r1 = engine.generate_insight(f1["context"])
    print(format_report(f1, r1))

    # Weekly — LSTM gets last 7 days of study_ratio history
    print("\n  DEMO 2: Weekly (LSTM trend from 7-day history)")
    history_7 = [0.30, 0.33, 0.36, 0.40, 0.44, 0.48, 0.52]   # improving
    f2 = compute_context_from_raw(
        timeframe="weekly",
        instagram_min=60, youtube_min=90, snapchat_min=30,
        netflix_min=40, study_app_min=120, offline_study_min=80,
        youtube_intent="balanced",
        history=history_7,
        lstm_model=engine.lstm,
        device=engine.device,
    )
    r2 = engine.generate_insight(f2["context"])
    print(format_report(f2, r2))

    print("\n  Step 6 Complete!")


if __name__ == "__main__":
    main()
