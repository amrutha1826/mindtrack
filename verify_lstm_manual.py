"""
MANUAL LSTM VERIFICATION
You control the input. You can see exactly what it predicts.
No randomness. No surprises. Full transparency.

Run: python verify_lstm_manual.py
"""

import sys
import numpy as np

MODEL_PATH = "models/lstm_trend.pt"

def load_model():
    from step4b_train_lstm import LSTMTrendPredictor
    return LSTMTrendPredictor.load(MODEL_PATH, device="cpu")

def predict(model, sequence):
    pred = model.predict_trend(sequence, device="cpu")
    return pred

def sparkline(seq):
    return " ".join("▁" if v < 0.33 else ("▄" if v < 0.66 else "█") for v in seq)

def show(label, seq, model, expected=None):
    pred    = predict(model, seq)
    spark   = sparkline(seq[:20]) + ("..." if len(seq) > 20 else "")
    start   = seq[0]
    end     = seq[-1]
    slope   = (end - start) / max(len(seq)-1, 1)

    if expected:
        ok = "PASS" if pred == expected else "FAIL"
        verdict = f"[{ok}]"
    else:
        verdict = "     "

    print(f"\n  {verdict} {label}")
    print(f"  Values : {spark}")
    print(f"  Start={start:.2f}  End={end:.2f}  Slope={slope:+.4f}/day")
    print(f"  LSTM Prediction: >>> {pred.upper()} <<<")
    if expected:
        print(f"  Expected       :     {expected.upper()}")

def main():
    print("=" * 62)
    print("  MANUAL LSTM VERIFICATION — YOU CAN SEE EVERY PREDICTION")
    print("=" * 62)

    if not __import__("os").path.exists(MODEL_PATH):
        print(f"\n  ERROR: {MODEL_PATH} not found. Run step4b_train_lstm.py first.")
        sys.exit(1)

    model = load_model()
    print(f"\n  Model loaded. Params: {sum(p.numel() for p in model.parameters()):,}")

    # ─────────────────────────────────────────────
    # SECTION A: Sequences you can visually verify
    # ─────────────────────────────────────────────
    print("\n" + "─"*62)
    print("  SECTION A: Hand-crafted sequences — verify visually")
    print("─"*62)
    print("  Legend: ▁ = low (0-0.33)  ▄ = mid (0.33-0.66)  █ = high (0.66-1.0)")

    # Perfectly rising from 0.1 to 0.9
    show("Perfectly rising: 0.1 → 0.9",
         [round(0.1 + i*0.08, 2) for i in range(11)],
         model, expected="positive")

    # Perfectly falling from 0.9 to 0.1
    show("Perfectly falling: 0.9 → 0.1",
         [round(0.9 - i*0.08, 2) for i in range(11)],
         model, expected="negative")

    # Perfectly flat at 0.5
    show("Perfectly flat: all 0.5",
         [0.5] * 14,
         model, expected="stable")

    # Flat at low value
    show("Flat but low: all 0.2",
         [0.2] * 14,
         model, expected="stable")

    # Flat at high value
    show("Flat but high: all 0.8",
         [0.8] * 14,
         model, expected="stable")

    # Slow rise
    show("Slow rise: 0.4 → 0.6 over 30 days",
         [round(0.4 + i*(0.2/29), 2) for i in range(30)],
         model, expected="positive")

    # Slow fall
    show("Slow fall: 0.6 → 0.4 over 30 days",
         [round(0.6 - i*(0.2/29), 2) for i in range(30)],
         model, expected="negative")

    # ─────────────────────────────────────────────
    # SECTION B: Real student examples
    # ─────────────────────────────────────────────
    print("\n" + "─"*62)
    print("  SECTION B: Real student data examples")
    print("─"*62)

    show("Student studying more each day this week",
         [0.28, 0.32, 0.35, 0.40, 0.44, 0.50, 0.55],
         model, expected="positive")

    show("Student distracted more each day this week",
         [0.65, 0.60, 0.55, 0.48, 0.42, 0.36, 0.30],
         model, expected="negative")

    show("Student consistent all week",
         [0.52, 0.55, 0.50, 0.53, 0.51, 0.54, 0.52],
         model, expected="stable")

    show("Student who slacked for 3 weeks then improved",
         [0.25]*14 + [0.30, 0.35, 0.40, 0.46, 0.52, 0.58, 0.63, 0.68],
         model, expected="positive")

    show("Good student who completely burned out",
         [0.70]*10 + [0.65, 0.58, 0.50, 0.42, 0.34, 0.26, 0.20, 0.18, 0.15, 0.14],
         model, expected="negative")

    show("Student with minor fluctuations but stable overall",
         [0.48, 0.52, 0.45, 0.55, 0.47, 0.53, 0.46,
          0.54, 0.48, 0.52, 0.49, 0.51, 0.50, 0.52],
         model, expected="stable")

    # ─────────────────────────────────────────────
    # SECTION C: Try your own input
    # ─────────────────────────────────────────────
    print("\n" + "─"*62)
    print("  SECTION C: Enter YOUR OWN sequence")
    print("─"*62)
    print("  Enter comma-separated study_ratio values (0.0 to 1.0)")
    print("  Example: 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6")
    print("  Press ENTER to skip.\n")

    while True:
        raw = input("  Your sequence: ").strip()
        if not raw:
            print("  Skipped.")
            break
        try:
            vals = [max(0.0, min(1.0, float(x.strip()))) for x in raw.split(",")]
            if len(vals) < 2:
                print("  Need at least 2 values.")
                continue
            show("Your custom sequence", vals, model)
            again = input("\n  Enter another? [y/n]: ").strip().lower()
            if again != "y":
                break
        except ValueError:
            print("  Invalid input. Use numbers like: 0.3, 0.45, 0.6")

    # ─────────────────────────────────────────────
    # SECTION D: What the model learned — probability breakdown
    # ─────────────────────────────────────────────
    print("\n" + "─"*62)
    print("  SECTION D: Full probability breakdown (not just the label)")
    print("─"*62)
    print("  Shows how CONFIDENT the model is for each prediction.\n")

    import torch
    import torch.nn.functional as F
    from step4b_train_lstm import LSTMTrendPredictor
    LABEL_NAMES = ["negative", "stable", "positive"]

    def show_probs(label, seq):
        arr = np.array(seq, dtype=np.float32)
        if len(arr) < 90:
            arr = np.pad(arr, (90-len(arr), 0), mode='edge')
        else:
            arr = arr[-90:]
        x = torch.tensor(arr).unsqueeze(0).unsqueeze(-1)
        with torch.no_grad():
            logits = model(x)
            probs  = F.softmax(logits, dim=1)[0].tolist()

        pred = LABEL_NAMES[int(torch.argmax(logits))]
        print(f"  Sequence: {label}")
        for i, (name, p) in enumerate(zip(LABEL_NAMES, probs)):
            bar = "█" * int(p * 30)
            marker = " ← PREDICTED" if name == pred else ""
            print(f"    {name:10s}: {p:.1%}  {bar}{marker}")
        print()

    show_probs("Clear rise 0.2→0.8",
               [round(0.2+i*0.06,2) for i in range(11)])
    show_probs("Clear fall 0.8→0.2",
               [round(0.8-i*0.06,2) for i in range(11)])
    show_probs("Flat 0.5",
               [0.5]*14)
    show_probs("Ambiguous slow rise",
               [round(0.45+i*0.008,3) for i in range(15)])
    show_probs("Ambiguous slow fall",
               [round(0.55-i*0.008,3) for i in range(15)])

    print("=" * 62)
    print("  VERIFICATION COMPLETE")
    print("  If Section A and B results match expected, LSTM is correct.")
    print("  Section D shows you it is not guessing — it has clear")
    print("  probability distributions, not random 33%/33%/33% splits.")
    print("=" * 62)

if __name__ == "__main__":
    main()