"""
STEP 2 — Feature Engineering
Computes rolling statistics, volatility, and trend signals
from the raw dataset. Outputs enriched training data.
Run: python step2_feature_engineering.py
"""

import pandas as pd
import numpy as np
import os

def rolling_mean_std(series, window=7):
    """Compute rolling mean and standard deviation."""
    roll_mean = series.rolling(window=window, min_periods=1).mean()
    roll_std  = series.rolling(window=window, min_periods=1).std().fillna(0)
    return roll_mean, roll_std

def linear_trend_slope(values):
    """
    Compute slope of a linear regression line over values.
    Returns scalar slope — positive = improving, negative = declining.
    """
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n)
    x_mean = x.mean()
    y_mean = values.mean()
    numerator   = np.sum((x - x_mean) * (values - y_mean))
    denominator = np.sum((x - x_mean) ** 2)
    if denominator == 0:
        return 0.0
    return numerator / denominator

def compute_study_performance_label(row):
    """
    Composite performance label based on multiple features.
    """
    score = 0
    score += row["study_ratio"] * 50
    score -= row["distraction_ratio"] * 30
    score += row["yearly_trend_slope"] * 100
    score -= row["monthly_volatility"] * 20

    if score >= 25:
        return "excellent"
    elif score >= 10:
        return "good"
    elif score >= 0:
        return "average"
    elif score >= -10:
        return "below_average"
    else:
        return "poor"

def compute_suggestion(row):
    """
    Generate a structured suggestion string based on engineered features.
    """
    suggestions = []

    if row["study_ratio"] < 0.30:
        suggestions.append("increase study hours immediately")
    elif row["study_ratio"] < 0.50:
        suggestions.append("gradually increase daily study targets")

    if row["distraction_ratio"] > 0.60:
        suggestions.append("reduce social media and entertainment usage significantly")
    elif row["distraction_ratio"] > 0.40:
        suggestions.append("set specific entertainment time windows")

    if row["yearly_trend_slope"] < -0.02:
        suggestions.append("reverse declining trend with structured weekly goals")
    elif row["yearly_trend_slope"] > 0.02:
        suggestions.append("maintain positive trend with consistent habits")

    if row["monthly_volatility"] > 0.08:
        suggestions.append("improve consistency to reduce behavioral volatility")

    if row["youtube_intent"] == "entertainment":
        suggestions.append("redirect YouTube usage toward educational content")

    if not suggestions:
        suggestions.append("maintain current balanced approach")

    return " | ".join(suggestions)

def compute_motivation_tag(row):
    """Return a short motivational category tag."""
    if row["study_ratio_class"] == "high" and row["trend_class"] == "positive":
        return "high_achiever"
    elif row["study_ratio_class"] == "high" and row["trend_class"] == "stable":
        return "consistent_performer"
    elif row["study_ratio_class"] == "medium" and row["trend_class"] == "positive":
        return "rising_star"
    elif row["study_ratio_class"] == "medium" and row["trend_class"] == "stable":
        return "steady_learner"
    elif row["study_ratio_class"] == "low" and row["trend_class"] == "positive":
        return "recovering_student"
    elif row["study_ratio_class"] == "low" and row["trend_class"] == "negative":
        return "at_risk_student"
    else:
        return "needs_attention"

def main():
    os.makedirs("data", exist_ok=True)

    print("=" * 60)
    print("STEP 2 — Feature Engineering")
    print("=" * 60)

    # Load raw dataset
    df = pd.read_csv("data/raw_dataset.csv")
    print(f"  Loaded {len(df):,} samples from data/raw_dataset.csv")

    # ── Per-timeframe rolling statistics ──
    print("  Computing rolling statistics per timeframe...")

    enriched_dfs = []
    for tf, group in df.groupby("timeframe"):
        g = group.copy().reset_index(drop=True)

        # Rolling mean & std on study_ratio (simulates time-series behavior)
        roll_mean, roll_std = rolling_mean_std(g["study_ratio"], window=5)
        g["rolling_study_mean"] = roll_mean.round(4)
        g["rolling_study_std"]  = roll_std.round(4)

        # Rolling mean on distraction_ratio
        d_roll_mean, _ = rolling_mean_std(g["distraction_ratio"], window=5)
        g["rolling_distraction_mean"] = d_roll_mean.round(4)

        # Compute local trend slope over rolling windows of 10
        slopes = []
        for i in range(len(g)):
            start = max(0, i - 9)
            window_vals = g["study_ratio"].iloc[start:i+1].values
            slopes.append(linear_trend_slope(window_vals))
        g["local_trend_slope"] = [round(s, 6) for s in slopes]

        enriched_dfs.append(g)

    df = pd.concat(enriched_dfs, ignore_index=True)

    # ── Additional computed features ──
    print("  Computing performance labels and suggestions...")

    df["performance_label"] = df.apply(compute_study_performance_label, axis=1)
    df["suggestion"]        = df.apply(compute_suggestion, axis=1)
    df["motivation_tag"]    = df.apply(compute_motivation_tag, axis=1)

    # Normalized study efficiency (study per total app hour)
    df["study_efficiency"] = (df["study_minutes"] / (df["total_minutes"] + 1)).round(4)

    # Balance score: difference between study and distraction ratios
    df["balance_score"] = (df["study_ratio"] - df["distraction_ratio"]).round(4)

    # Enriched input context (for LLM prompt)
    def build_enriched_context(row):
        return (
            f"timeframe {row['timeframe']} "
            f"study_ratio {row['study_ratio_class']} "
            f"distraction_ratio {row['distraction_class']} "
            f"weekly_mean {'strong' if row['rolling_study_mean'] > 0.5 else 'weak'} "
            f"monthly_volatility {'high' if row['monthly_volatility'] > 0.05 else 'low'} "
            f"yearly_trend {row['trend_class']} "
            f"youtube_intent {row['youtube_intent']} "
            f"risk_level {row['risk_level']} "
            f"performance {row['performance_label']} "
            f"motivation {row['motivation_tag']}"
        )

    df["enriched_context"] = df.apply(build_enriched_context, axis=1)
    df["enriched_text"]    = df["enriched_context"] + " insight " + df["insight"]

    # ── Save ──
    df.to_csv("data/engineered_dataset.csv", index=False)

    # Training dataset = use enriched text column
    training_df = df[["enriched_context", "insight", "enriched_text",
                       "timeframe", "risk_level", "performance_label",
                       "study_ratio_class", "distraction_class",
                       "trend_class", "motivation_tag", "suggestion"]].copy()
    training_df.to_csv("data/training_dataset.csv", index=False)

    print(f"\n✅ Feature engineering complete!")
    print(f"   Engineered dataset → data/engineered_dataset.csv  [{df.shape}]")
    print(f"   Training dataset   → data/training_dataset.csv    [{training_df.shape}]")
    print(f"\n📊 Performance label distribution:")
    print(df["performance_label"].value_counts().to_string())
    print(f"\n📊 Motivation tag distribution:")
    print(df["motivation_tag"].value_counts().to_string())
    print("\n✅ Step 2 Complete! Run: python step3_tokenizer.py")


if __name__ == "__main__":
    main()
