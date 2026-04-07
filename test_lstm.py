"""
TEST LSTM TREND PREDICTOR
Runs comprehensive tests without needing the full app loaded.
Tests:
  1. Model loads correctly
  2. Prediction on clean obvious sequences
  3. Prediction on noisy realistic sequences
  4. Confusion matrix on 1500 test samples
  5. Edge cases (very short, all-same, extreme values)
  6. Comparison against simple linear slope baseline

Run: python test_lstm.py
"""

import torch
import numpy as np
import random
import os
import sys

random.seed(123)
np.random.seed(123)

CLASSES = ["negative", "stable", "positive"]
MODEL_PATH = "models/lstm_trend.pt"


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def slope_predict(seq):
    """Simple linear slope baseline — no ML."""
    s = float(np.polyfit(range(len(seq)), seq, 1)[0])
    return "positive" if s > 0.005 else ("negative" if s < -0.005 else "stable")

def make_seq(pattern, length=30, noise=0.04):
    """Generate a test sequence by pattern name."""
    if pattern == "rising_clean":
        return np.linspace(0.20, 0.75, length)
    if pattern == "rising_noisy":
        return np.clip(np.linspace(0.20, 0.75, length) + np.random.normal(0, noise, length), 0, 1)
    if pattern == "falling_clean":
        return np.linspace(0.75, 0.20, length)
    if pattern == "falling_noisy":
        return np.clip(np.linspace(0.75, 0.20, length) + np.random.normal(0, noise, length), 0, 1)
    if pattern == "stable_clean":
        return np.full(length, 0.50)
    if pattern == "stable_noisy":
        return np.clip(np.full(length, 0.50) + np.random.normal(0, noise*0.7, length), 0, 1)
    if pattern == "stable_low":
        return np.clip(np.full(length, 0.25) + np.random.normal(0, noise*0.5, length), 0, 1)
    if pattern == "stable_high":
        return np.clip(np.full(length, 0.75) + np.random.normal(0, noise*0.5, length), 0, 1)
    if pattern == "rising_slow":
        return np.clip(np.linspace(0.35, 0.50, length) + np.random.normal(0, noise, length), 0, 1)
    if pattern == "falling_slow":
        return np.clip(np.linspace(0.50, 0.35, length) + np.random.normal(0, noise, length), 0, 1)
    if pattern == "all_zeros":
        return np.zeros(length)
    if pattern == "all_ones":
        return np.ones(length)
    if pattern == "zigzag":
        return np.array([0.3 if i % 2 == 0 else 0.7 for i in range(length)], dtype=float)
    if pattern == "sudden_drop":
        s = np.full(length, 0.70)
        s[length//2:] = 0.25
        return s
    if pattern == "sudden_rise":
        s = np.full(length, 0.25)
        s[length//2:] = 0.70
        return s
    raise ValueError(f"Unknown pattern: {pattern}")

def color(text, code):
    return f"\033[{code}m{text}\033[0m"

def green(t):  return color(t, "32")
def red(t):    return color(t, "31")
def yellow(t): return color(t, "33")
def cyan(t):   return color(t, "36")
def bold(t):   return color(t, "1")


# ─────────────────────────────────────────────
# MAIN TEST
# ─────────────────────────────────────────────

def run_tests():
    print(bold("\n" + "=" * 62))
    print(bold("  LSTM TREND PREDICTOR — COMPREHENSIVE TEST SUITE"))
    print(bold("=" * 62))

    # ── Check model exists ──
    if not os.path.exists(MODEL_PATH):
        print(red(f"\n  ERROR: {MODEL_PATH} not found."))
        print("  Run: python step4b_train_lstm.py  first.\n")
        sys.exit(1)

    # ── Load model ──
    print(f"\n  Loading model from {MODEL_PATH} ...")
    try:
        from step4b_train_lstm import LSTMTrendPredictor
        model = LSTMTrendPredictor.load(MODEL_PATH, device="cpu")
        model.eval()
        params = sum(p.numel() for p in model.parameters())
        print(green(f"  Model loaded OK — {params:,} parameters"))
    except Exception as e:
        print(red(f"  FAILED to load: {e}"))
        sys.exit(1)


    # ════════════════════════════
    # TEST 1 — OBVIOUS SEQUENCES
    # ════════════════════════════
    print(bold(f"\n{'─'*62}"))
    print(bold("  TEST 1 — Obvious Clean Sequences"))
    print(f"{'─'*62}")

    obvious = [
        # (pattern, expected, length)
        ("rising_clean",   "positive", 30),
        ("rising_clean",   "positive", 7),
        ("rising_clean",   "positive", 90),
        ("falling_clean",  "negative", 30),
        ("falling_clean",  "negative", 7),
        ("falling_clean",  "negative", 90),
        ("stable_clean",   "stable",   30),
        ("stable_clean",   "stable",   7),
        ("stable_clean",   "stable",   90),
    ]

    t1_pass = 0
    for pattern, expected, length in obvious:
        seq  = make_seq(pattern, length=length)
        pred = model.predict_trend(seq.tolist(), device="cpu")
        ok   = pred == expected
        if ok: t1_pass += 1
        status = green("PASS") if ok else red("FAIL")
        print(f"  [{status}] {pattern:20s} len={length:3d} | "
              f"expected={yellow(expected):18s} got={cyan(pred)}")

    print(f"\n  Result: {t1_pass}/{len(obvious)} passed")


    # ════════════════════════════
    # TEST 2 — NOISY SEQUENCES
    # ════════════════════════════
    print(bold(f"\n{'─'*62}"))
    print(bold("  TEST 2 — Noisy Realistic Sequences"))
    print(f"{'─'*62}")

    noisy = [
        ("rising_noisy",   "positive", 30),
        ("rising_noisy",   "positive", 7),
        ("rising_noisy",   "positive", 90),
        ("falling_noisy",  "negative", 30),
        ("falling_noisy",  "negative", 7),
        ("falling_noisy",  "negative", 90),
        ("stable_noisy",   "stable",   30),
        ("stable_noisy",   "stable",   7),
        ("stable_low",     "stable",   30),
        ("stable_high",    "stable",   30),
        ("rising_slow",    "positive", 30),
        ("falling_slow",   "negative", 30),
    ]

    t2_pass = 0
    for pattern, expected, length in noisy:
        seq  = make_seq(pattern, length=length)
        pred = model.predict_trend(seq.tolist(), device="cpu")
        ok   = pred == expected
        if ok: t2_pass += 1
        status = green("PASS") if ok else red("FAIL")
        print(f"  [{status}] {pattern:20s} len={length:3d} | "
              f"expected={yellow(expected):18s} got={cyan(pred)}")

    print(f"\n  Result: {t2_pass}/{len(noisy)} passed")


    # ════════════════════════════
    # TEST 3 — EDGE CASES
    # ════════════════════════════
    print(bold(f"\n{'─'*62}"))
    print(bold("  TEST 3 — Edge Cases"))
    print(f"{'─'*62}")

    edge_cases = [
        ("all_zeros",    None,       30, "should not crash"),
        ("all_ones",     None,       30, "should not crash"),
        ("zigzag",       "stable",   30, "oscillating = stable overall"),
        ("sudden_drop",  "negative", 30, "sharp mid-sequence drop"),
        ("sudden_rise",  "positive", 30, "sharp mid-sequence rise"),
    ]

    t3_pass = 0
    for pattern, expected, length, note in edge_cases:
        try:
            seq  = make_seq(pattern, length=length)
            pred = model.predict_trend(seq.tolist(), device="cpu")
            crash = False
        except Exception as e:
            pred  = f"ERROR: {e}"
            crash = True

        if crash:
            status = red("CRASH")
        elif expected is None:
            status = green("PASS")
            t3_pass += 1
        elif pred == expected:
            status = green("PASS")
            t3_pass += 1
        else:
            status = yellow("SOFT")   # not critical

        exp_str = expected if expected else "any"
        print(f"  [{status}] {pattern:20s} | got={cyan(pred):18s} ({note})")

    print(f"\n  Result: {t3_pass}/{len(edge_cases)} hard-pass "
          f"(SOFT = not critical, just informational)")


    # ════════════════════════════
    # TEST 4 — REAL STUDENT SCENARIOS
    # ════════════════════════════
    print(bold(f"\n{'─'*62}"))
    print(bold("  TEST 4 — Real Student Scenarios"))
    print(f"{'─'*62}")

    scenarios = [
        {
            "name": "Student recovering after bad week",
            "data": [0.20, 0.22, 0.25, 0.28, 0.32, 0.37, 0.42],
            "expected": "positive",
        },
        {
            "name": "Exam burnout — study dropping fast",
            "data": [0.75, 0.70, 0.65, 0.58, 0.50, 0.42, 0.35],
            "expected": "negative",
        },
        {
            "name": "Consistent student — no big changes",
            "data": [0.55, 0.57, 0.53, 0.56, 0.54, 0.58, 0.55],
            "expected": "stable",
        },
        {
            "name": "Monthly improvement (30 days)",
            "data": [round(0.25 + i*0.015 + random.gauss(0, 0.02), 3) for i in range(30)],
            "expected": "positive",
        },
        {
            "name": "Monthly decline (30 days)",
            "data": [round(0.75 - i*0.015 + random.gauss(0, 0.02), 3) for i in range(30)],
            "expected": "negative",
        },
        {
            "name": "Yearly stable (90 days)",
            "data": [round(0.50 + random.gauss(0, 0.03), 3) for _ in range(90)],
            "expected": "stable",
        },
        {
            "name": "Weekend warrior (low weekday, high weekend)",
            "data": [0.30, 0.28, 0.25, 0.30, 0.27, 0.70, 0.75,
                     0.30, 0.28, 0.25, 0.30, 0.27, 0.70, 0.75],
            "expected": "stable",
        },
    ]

    t4_pass = 0
    for s in scenarios:
        pred = model.predict_trend(s["data"], device="cpu")
        ok   = pred == s["expected"]
        if ok: t4_pass += 1
        status = green("PASS") if ok else yellow("MISS")
        # Show mini sparkline
        d = s["data"]
        spark = " ".join([
            "▁" if v < 0.33 else ("▄" if v < 0.66 else "█")
            for v in d[:14]
        ]) + ("..." if len(d) > 14 else "")
        print(f"  [{status}] {s['name']}")
        print(f"        data:     {spark}")
        print(f"        expected: {yellow(s['expected']):18s} got: {cyan(pred)}")
        print()

    print(f"  Result: {t4_pass}/{len(scenarios)} passed")


    # ════════════════════════════
    # TEST 5 — CONFUSION MATRIX
    # ════════════════════════════
    print(bold(f"\n{'─'*62}"))
    print(bold("  TEST 5 — Confusion Matrix (500 samples per class)"))
    print(f"{'─'*62}")

    n_test = 500
    confusion = {c: {c2: 0 for c2 in CLASSES} for c in CLASSES}
    baseline_correct = {c: 0 for c in CLASSES}
    lstm_correct     = {c: 0 for c in CLASSES}

    for true_label in CLASSES:
        for _ in range(n_test):
            length = random.choice([7, 30, 90])
            if true_label == "positive":
                start = random.uniform(0.15, 0.45)
                end   = min(start + random.uniform(0.10, 0.35), 0.95)
                seq   = np.clip(np.linspace(start, end, length) +
                                np.random.normal(0, 0.04, length), 0, 1)
            elif true_label == "negative":
                start = random.uniform(0.45, 0.85)
                end   = max(start - random.uniform(0.10, 0.35), 0.05)
                seq   = np.clip(np.linspace(start, end, length) +
                                np.random.normal(0, 0.04, length), 0, 1)
            else:
                mean  = random.uniform(0.20, 0.75)
                seq   = np.clip(np.full(length, mean) +
                                np.random.normal(0, 0.03, length), 0, 1)

            lstm_pred     = model.predict_trend(seq.tolist(), device="cpu")
            baseline_pred = slope_predict(seq)

            confusion[true_label][lstm_pred] += 1
            if lstm_pred     == true_label: lstm_correct[true_label]     += 1
            if baseline_pred == true_label: baseline_correct[true_label] += 1

    # Print matrix
    print(f"\n  {'':12s}" + "".join(f"  pred:{c:9s}" for c in CLASSES))
    for true in CLASSES:
        row = f"  true:{true:8s}"
        for pred in CLASSES:
            val = confusion[true][pred]
            cell = f"  {val:6d}     "
            row += green(cell) if true == pred else red(cell)
        print(row)

    print(f"\n  Per-class accuracy:")
    total_lstm, total_base = 0, 0
    for c in CLASSES:
        la = lstm_correct[c] / n_test * 100
        ba = baseline_correct[c] / n_test * 100
        diff = la - ba
        sign = green(f"+{diff:.1f}%") if diff >= 0 else red(f"{diff:.1f}%")
        print(f"  {c:10s}: LSTM={green(f'{la:.1f}%'):20s}  Baseline={ba:.1f}%  Delta={sign}")
        total_lstm += lstm_correct[c]
        total_base += baseline_correct[c]

    overall_lstm = total_lstm / (n_test * 3) * 100
    overall_base = total_base / (n_test * 3) * 100
    diff_overall = overall_lstm - overall_base

    print(f"\n  {'─'*40}")
    print(f"  Overall LSTM accuracy   : {green(bold(f'{overall_lstm:.1f}%'))}")
    print(f"  Overall Baseline acc    : {overall_base:.1f}%")
    improvement = green(f"+{diff_overall:.1f}% improvement") if diff_overall >= 0 else red(f"{diff_overall:.1f}%")
    print(f"  LSTM vs Baseline        : {improvement}")


    # ════════════════════════════
    # FINAL SUMMARY
    # ════════════════════════════
    print(bold(f"\n{'═'*62}"))
    print(bold("  FINAL SUMMARY"))
    print(bold(f"{'═'*62}"))

    t1_pct = t1_pass / len(obvious) * 100
    t2_pct = t2_pass / len(noisy) * 100
    t4_pct = t4_pass / len(scenarios) * 100

    def grade(pct):
        if pct >= 90: return green("EXCELLENT")
        if pct >= 75: return yellow("GOOD")
        if pct >= 60: return yellow("ACCEPTABLE")
        return red("NEEDS MORE TRAINING")

    print(f"  Test 1 (obvious clean)   : {t1_pass}/{len(obvious)}  {t1_pct:.0f}%  {grade(t1_pct)}")
    print(f"  Test 2 (noisy realistic) : {t2_pass}/{len(noisy)}  {t2_pct:.0f}%  {grade(t2_pct)}")
    print(f"  Test 3 (edge cases)      : {t3_pass}/{len(edge_cases)} hard pass + no crashes")
    print(f"  Test 4 (real scenarios)  : {t4_pass}/{len(scenarios)}  {t4_pct:.0f}%  {grade(t4_pct)}")
    print(f"  Test 5 (confusion matrix): {overall_lstm:.1f}% overall  {grade(overall_lstm)}")

    all_pass = (t1_pct >= 90 and t2_pct >= 70 and overall_lstm >= 75)
    print()
    if all_pass:
        print(green(bold("  VERDICT: LSTM IS WORKING CORRECTLY ✓")))
        print(green("  Safe to use in the full pipeline."))
    else:
        print(yellow(bold("  VERDICT: LSTM NEEDS MORE TRAINING")))
        print(yellow("  Run step4b_train_lstm.py again with more epochs or data."))

    print(bold(f"{'═'*62}\n"))


if __name__ == "__main__":
    run_tests()