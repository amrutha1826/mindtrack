"""
QUICK SYSTEM CHECK
Tests everything without needing full training.
Uses whatever model checkpoint exists right now.

Run: python quick_check.py
"""

import os
import sys

print("=" * 62)
print("  QUICK SYSTEM CHECK")
print("=" * 62)

# ── 1. Check which files exist ──
print("\n  [1] Checking saved files...")
files = {
    "models/tokenizer.pkl":     "Tokenizer",
    "models/lstm_trend.pt":     "LSTM model",
    "models/llm_model_best.pt": "LLM best model",
    "rag/rag_index.pkl":        "RAG index",
    "data/training_dataset.csv":"Training data",
}
all_ok = True
for path, name in files.items():
    exists = os.path.exists(path)
    size   = f"{os.path.getsize(path)/1024/1024:.1f} MB" if exists else ""
    status = f"  FOUND" if exists else "  MISSING"
    print(f"  {status}  {name:25s} {path}  {size}")
    if not exists and "best" in path:
        all_ok = False

if not all_ok:
    print("\n  LLM model missing. Training not complete yet.")

# ── 2. Check tokenizer ──
print("\n  [2] Tokenizer check...")
try:
    from step3_tokenizer import WordTokenizer
    tok = WordTokenizer.load("models/tokenizer.pkl")
    enc = tok.encode("timeframe daily study_ratio low risk_level high_risk", add_special=True)
    dec = tok.decode(enc)
    print(f"  Vocab size : {tok.vocab_size}")
    print(f"  Encode test: {enc[:8]}...")
    print(f"  Decode test: {dec[:60]}...")
    print("  Tokenizer: OK")
except Exception as e:
    print(f"  Tokenizer FAILED: {e}")

# ── 3. Check LSTM ──
print("\n  [3] LSTM check...")
try:
    from step4b_train_lstm import LSTMTrendPredictor
    lstm = LSTMTrendPredictor.load("models/lstm_trend.pt", device="cpu")
    tests = [
        ([0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80], "positive"),
        ([0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20], "negative"),
        ([0.50, 0.51, 0.49, 0.50, 0.51, 0.50, 0.49], "stable"),
    ]
    lstm_ok = True
    for seq, expected in tests:
        pred = lstm.predict_trend(seq, device="cpu")
        ok   = pred == expected
        if not ok: lstm_ok = False
        print(f"  {'OK' if ok else 'FAIL'}  {expected:10s} → predicted: {pred}")
    print(f"  LSTM: {'OK' if lstm_ok else 'NEEDS MORE TRAINING'}")
except Exception as e:
    print(f"  LSTM FAILED: {e}")

# ── 4. Check RAG ──
print("\n  [4] RAG check...")
try:
    from step5_build_rag import RAGRetriever
    rag = RAGRetriever.load("rag/rag_index.pkl")
    r = rag.retrieve("timeframe daily study_ratio low distraction_ratio high risk_level high_risk", top_k=1)
    print(f"  Records in index : {len(rag.records):,}")
    print(f"  Top result sim   : {r[0]['similarity_score']:.4f}")
    print(f"  Top result risk  : {r[0]['risk_level']}")
    print(f"  Top insight      : {r[0]['insight'][:70]}...")
    print("  RAG: OK")
except Exception as e:
    print(f"  RAG FAILED: {e}")

# ── 5. Check LLM if it exists ──
print("\n  [5] LLM model check...")
if os.path.exists("models/llm_model_best.pt"):
    try:
        import torch
        ckpt = torch.load("models/llm_model_best.pt", map_location="cpu", weights_only=False)
        cfg  = ckpt["config"]
        print(f"  Saved at epoch   : {ckpt.get('epoch', '?')}")
        print(f"  Best val loss    : {ckpt.get('val_loss', '?')}")
        print(f"  Vocab size       : {cfg['vocab_size']}")
        print(f"  Layers/Heads     : {cfg['num_layers']} layers, {cfg['num_heads']} heads")

        from step4_train_llm import TransformerLLM
        model = TransformerLLM(**cfg, dropout=0.0)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        # Quick generation test
        prompt = "timeframe daily study_ratio low distraction_ratio high risk_level high_risk"
        ids    = tok.encode(prompt, add_special=True)
        if ids and ids[-1] == tok.eos_id:
            ids[-1] = tok.sep_id

        generated = model.generate(ids, tok, max_new_tokens=30,
                                   temperature=0.7, top_k=40, device="cpu")
        print(f"\n  Test generation:")
        print(f"  Context : study_ratio low, distraction high, high_risk")
        print(f"  Output  : {generated}")
        print(f"\n  LLM: OK")

        # Verdict on quality
        words = generated.split()
        real_words = [w for w in words if len(w) > 2 and w.isalpha()]
        if len(real_words) >= 5:
            print(f"  Quality : Generating real words ({len(real_words)} meaningful words)")
        else:
            print(f"  Quality : Still generating short/garbage text")
            print(f"  Reason  : Only epoch {ckpt.get('epoch','?')} completed — needs more training")
            print(f"  Fix     : Resume training (see below)")

    except Exception as e:
        print(f"  LLM check FAILED: {e}")
else:
    print("  LLM model not found yet — training still in progress")

# ── 6. History manager ──
print("\n  [6] History manager check...")
try:
    from history_manager import get_history_summary, save_session
    summary = get_history_summary()
    print(f"  Sessions saved: {summary.get('total_sessions', 0)}")
    print("  History manager: OK")
except Exception as e:
    print(f"  History manager FAILED: {e}")

# ── Summary ──
print("\n" + "=" * 62)
print("  WHAT TO DO NEXT")
print("=" * 62)

if os.path.exists("models/llm_model_best.pt"):
    import torch
    ckpt  = torch.load("models/llm_model_best.pt", map_location="cpu", weights_only=False)
    epoch = ckpt.get("epoch", 0)
    loss  = ckpt.get("val_loss", 999)
    print(f"\n  Training got to epoch {epoch}/50, val_loss={loss:.4f}")
    print(f"  Best model is saved and usable right now.")
    print()
    if loss > 1.5:
        print("  Output quality   : Poor (loss too high, not enough training)")
        print("  Recommendation   : Resume training — run python step4_train_llm.py")
        print("                     It will continue from where it left off IF")
        print("                     you add resume logic (see below)")
    elif loss > 0.8:
        print("  Output quality   : Acceptable (some coherent sentences)")
        print("  Recommendation   : More training will improve quality significantly")
    else:
        print("  Output quality   : Good (loss is low enough for real insights)")
        print("  Recommendation   : Try python step7_app.py")
else:
    print("\n  Training not started or no checkpoint saved yet.")
    print("  Run: python step4_train_llm.py")

print()
print("  To RESUME training from epoch 3 (not restart):")
print("  Open step4_train_llm.py and find the main() function.")
print("  Change:  start_epoch = 1")
print("  To:      start_epoch = load_checkpoint_epoch + 1")
print("  (We can add auto-resume — just ask!)")
print()
print("=" * 62)