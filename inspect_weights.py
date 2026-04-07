"""
MODEL WEIGHT INSPECTOR
Run this in D:\student_monitor\ to see all weight details.
"""
import torch
import os

def human_size(n):
    if n >= 1_000_000: return f"{n/1_000_000:.2f}M"
    if n >= 1_000:     return f"{n/1_000:.1f}K"
    return str(n)

def inspect_model(path, name):
    if not os.path.exists(path):
        print(f"  [MISSING] {path}")
        return
    
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    
    # Get state dict
    if "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        meta  = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    else:
        state = ckpt
        meta  = {}

    total_params = sum(p.numel() for p in state.values())
    total_bytes  = sum(p.numel() * p.element_size() for p in state.values())

    print(f"\n{'='*70}")
    print(f"  MODEL: {name}")
    print(f"  File : {path}  ({os.path.getsize(path)/1024/1024:.1f} MB on disk)")
    print(f"{'='*70}")

    # Metadata
    if meta:
        print(f"\n  TRAINING INFO:")
        for k, v in meta.items():
            if k not in ("optimizer_state_dict", "train_losses", "val_losses", "config"):
                print(f"    {k:25s} = {v}")
        if "config" in meta:
            print(f"\n  CONFIG:")
            for k, v in meta["config"].items():
                print(f"    {k:25s} = {v}")

    # Weight summary
    print(f"\n  WEIGHT SUMMARY:")
    print(f"    Total parameters     = {human_size(total_params)}  ({total_params:,})")
    print(f"    Memory (float32)     = {total_bytes/1024/1024:.1f} MB")
    print(f"    Total weight tensors = {len(state)}")

    # Per-layer breakdown
    print(f"\n  LAYER-BY-LAYER BREAKDOWN:")
    print(f"  {'Layer Name':50s} {'Shape':22s} {'Params':>10s}")
    print(f"  {'-'*50} {'-'*22} {'-'*10}")

    group_totals = {}
    for name_k, tensor in state.items():
        n = tensor.numel()
        shape = str(list(tensor.shape))
        print(f"  {name_k:50s} {shape:22s} {human_size(n):>10s}")

        # Group by component
        group = name_k.split(".")[0]
        group_totals[group] = group_totals.get(group, 0) + n

    # Group totals
    print(f"\n  COMPONENT TOTALS:")
    for g, n in sorted(group_totals.items(), key=lambda x: -x[1]):
        pct = 100 * n / total_params
        print(f"    {g:35s} {human_size(n):>8s}  ({pct:.1f}%)")

    # Weight stats for key layers
    print(f"\n  WEIGHT VALUE STATS (sample of key layers):")
    print(f"  {'Layer':45s} {'Min':>10s} {'Max':>10s} {'Mean':>10s} {'Std':>10s}")
    print(f"  {'-'*45} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    shown = 0
    for name_k, tensor in state.items():
        if tensor.dim() < 2: continue  # skip bias vectors
        t = tensor.float()
        print(f"  {name_k[:45]:45s} {t.min().item():10.4f} {t.max().item():10.4f} "
              f"{t.mean().item():10.4f} {t.std().item():10.4f}")
        shown += 1
        if shown >= 15: 
            remaining = sum(1 for n, t in state.items() if t.dim() >= 2) - shown
            if remaining > 0:
                print(f"  ... and {remaining} more weight matrices (run full output to see all)")
            break

print("STUDENT MONITORING SYSTEM — MODEL WEIGHT INSPECTOR")
print("="*70)

inspect_model("models/llm_model_best.pt",  "Transformer LLM")
inspect_model("models/lstm_trend.pt",       "LSTM Trend Predictor")

# RAG / Tokenizer info
print(f"\n{'='*70}")
print(f"  NON-NEURAL COMPONENTS")
print(f"{'='*70}")

if os.path.exists("models/tokenizer.pkl"):
    import pickle
    with open("models/tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)
    if isinstance(tok, dict):
        vocab = tok.get("word2idx", tok.get("vocab", {}))
        print(f"\n  TOKENIZER:")
        print(f"    Vocabulary size  = {len(vocab)}")
        print(f"    File size        = {os.path.getsize('models/tokenizer.pkl')/1024:.1f} KB")
    else:
        print(f"\n  TOKENIZER:")
        print(f"    Vocabulary size  = {tok.vocab_size}")
        print(f"    File size        = {os.path.getsize('models/tokenizer.pkl')/1024:.1f} KB")
else:
    print("  [MISSING] models/tokenizer.pkl")

if os.path.exists("rag/rag_index.pkl"):
    import pickle
    with open("rag/rag_index.pkl", "rb") as f:
        rag = pickle.load(f)
    print(f"\n  RAG INDEX (TF-IDF, no learned weights):")
    print(f"    File size        = {os.path.getsize('rag/rag_index.pkl')/1024/1024:.1f} MB")
    if hasattr(rag, 'records'):
        print(f"    Records indexed  = {len(rag.records):,}")
    if hasattr(rag, 'tfidf_matrix'):
        import numpy as np
        m = rag.tfidf_matrix
        print(f"    TF-IDF matrix    = {m.shape[0]:,} rows x {m.shape[1]} features")
        print(f"    Matrix density   = {m.nnz / (m.shape[0]*m.shape[1]):.4%} non-zero")
else:
    print("  [MISSING] rag/rag_index.pkl")

print(f"\n{'='*70}")
print("  DONE")
print(f"{'='*70}\n")