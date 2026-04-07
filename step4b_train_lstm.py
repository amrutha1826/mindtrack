"""
STEP 4b — Train LSTM Trend Predictor
Learns to classify trend (positive / stable / negative) from a
sequence of daily study_ratio values.

No user input needed for trend — the LSTM computes it automatically
from the student's history of past sessions.

Daily  → no trend (single point, meaningless)
Weekly → LSTM looks at last 7 days
Monthly→ LSTM looks at last 30 days
Yearly → LSTM looks at last 90 days (sampled)

Run: python step4b_train_lstm.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import pickle
import os
import math

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SEQ_LENGTHS = {
    "weekly":  7,
    "monthly": 30,
    "yearly":  90,
}
HIDDEN_DIM  = 64
NUM_LAYERS  = 2
DROPOUT     = 0.2
BATCH_SIZE  = 128
EPOCHS      = 40
LR          = 1e-3
CLASSES     = ["negative", "stable", "positive"]   # 3-class output


# ─────────────────────────────────────────────
# GENERATE SYNTHETIC SEQUENCES FOR LSTM
# ─────────────────────────────────────────────

def generate_sequences(n_per_class: int = 10000) -> tuple:
    """
    Generate synthetic daily study_ratio sequences labelled by trend.
    
    negative: starts high, drifts down with noise
    stable  : stays around a mean with noise
    positive: starts low, drifts up with noise
    """
    X_all, y_all = [], []

    for label_idx, label in enumerate(CLASSES):
        for _ in range(n_per_class):
            # Each timeframe uses different sequence lengths
            seq_len = random.choice([7, 30, 90])

            if label == "positive":
                start  = np.random.uniform(0.15, 0.45)
                end    = start + np.random.uniform(0.10, 0.35)
                end    = min(end, 0.95)
                trend  = np.linspace(start, end, seq_len)
                noise  = np.random.normal(0, 0.04, seq_len)

            elif label == "negative":
                start  = np.random.uniform(0.45, 0.85)
                end    = start - np.random.uniform(0.10, 0.35)
                end    = max(end, 0.05)
                trend  = np.linspace(start, end, seq_len)
                noise  = np.random.normal(0, 0.04, seq_len)

            else:  # stable
                mean   = np.random.uniform(0.20, 0.75)
                trend  = np.full(seq_len, mean)
                noise  = np.random.normal(0, 0.03, seq_len)

            seq = np.clip(trend + noise, 0.0, 1.0).astype(np.float32)

            # Pad or trim to max length (90)
            if len(seq) < 90:
                seq = np.pad(seq, (90 - len(seq), 0), mode='edge')
            else:
                seq = seq[:90]

            X_all.append(seq)
            y_all.append(label_idx)

    X = np.array(X_all, dtype=np.float32)
    y = np.array(y_all, dtype=np.int64)

    # Shuffle
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


import random

# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class TrendDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X).unsqueeze(-1)  # [N, 90, 1]
        self.y = torch.tensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────
# LSTM MODEL
# ─────────────────────────────────────────────

class LSTMTrendPredictor(nn.Module):
    """
    LSTM that reads a sequence of daily study_ratio values
    and classifies the overall trend as:
      0 = negative (declining)
      1 = stable
      2 = positive (improving)
    """

    def __init__(self, input_dim=1, hidden_dim=64, num_layers=2,
                 num_classes=3, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.norm       = nn.LayerNorm(hidden_dim)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        """
        x: [B, seq_len, 1]
        Returns logits: [B, num_classes]
        """
        # LSTM processes full sequence
        # out: [B, seq_len, hidden_dim]
        # h_n: [num_layers, B, hidden_dim]
        out, (h_n, c_n) = self.lstm(x)

        # Take the last hidden state of top layer
        last_hidden = h_n[-1]              # [B, hidden_dim]
        last_hidden = self.norm(last_hidden)
        last_hidden = self.dropout(last_hidden)
        logits      = self.classifier(last_hidden)   # [B, 3]
        return logits

    @torch.no_grad()
    def predict_trend(self, daily_ratios: list, device: str = "cpu") -> str:
        """
        Given a list of daily study_ratio floats (e.g. last 7/30/90 days),
        returns the predicted trend label: 'positive', 'stable', or 'negative'.
        """
        self.eval()
        seq = np.array(daily_ratios, dtype=np.float32)

        # Pad or trim to 90
        if len(seq) < 90:
            seq = np.pad(seq, (90 - len(seq), 0), mode='edge')
        else:
            seq = seq[-90:]  # take most recent 90

        x      = torch.tensor(seq).unsqueeze(0).unsqueeze(-1).to(device)  # [1, 90, 1]
        logits = self.forward(x)
        pred   = torch.argmax(logits, dim=1).item()
        return CLASSES[pred]

    def save(self, path: str, device: str = "cpu"):
        data = {
            "state_dict": self.state_dict(),
            "config": {
                "input_dim":   1,
                "hidden_dim":  self.hidden_dim,
                "num_layers":  self.num_layers,
                "num_classes": 3,
                "dropout":     0.0,
            },
            "classes": CLASSES,
        }
        torch.save(data, path)
        print(f"  LSTM saved -> {path}")

    @staticmethod
    def load(path: str, device: str = "cpu") -> "LSTMTrendPredictor":
        data   = torch.load(path, map_location=device, weights_only=False)
        cfg    = data["config"]
        model  = LSTMTrendPredictor(**cfg)
        model.load_state_dict(data["state_dict"])
        model.eval()
        return model


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

def train():
    os.makedirs("models", exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("STEP 4b — Training LSTM Trend Predictor")
    print("=" * 60)
    print(f"  Device: {device}")

    print("  Generating sequences...")
    X, y = generate_sequences(n_per_class=12000)   # 36,000 total
    print(f"  Dataset: {X.shape}  labels: {y.shape}")
    print(f"  Class balance: neg={np.sum(y==0):,}  stable={np.sum(y==1):,}  pos={np.sum(y==2):,}")

    split   = int(0.9 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_val,   y_val   = X[split:], y[split:]

    train_ds = TrendDataset(X_train, y_train)
    val_ds   = TrendDataset(X_val,   y_val)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)

    model     = LSTMTrendPredictor(hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, dropout=DROPOUT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {total_params:,}")
    print(f"  Training for {EPOCHS} epochs...\n")

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss   = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss    += loss.item()
            train_correct += (logits.argmax(1) == yb).sum().item()
            train_total   += len(yb)
        scheduler.step()

        # ── Validate ──
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                val_correct += (model(xb).argmax(1) == yb).sum().item()
                val_total   += len(yb)

        train_acc = train_correct / train_total * 100
        val_acc   = val_correct   / val_total   * 100
        avg_loss  = train_loss / len(train_dl)

        print(f"  Epoch {epoch:3d}/{EPOCHS} | "
              f"Loss: {avg_loss:.4f} | "
              f"Train Acc: {train_acc:.1f}% | "
              f"Val Acc: {val_acc:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model.save("models/lstm_trend.pt", device)
            print(f"    Saved best (val_acc={val_acc:.1f}%)")

    print(f"\n  Best validation accuracy: {best_val_acc:.1f}%")

    # ── Quick inference test ──
    print("\n  Testing predictions:")
    best_model = LSTMTrendPredictor.load("models/lstm_trend.pt", device=device)

    tests = [
        ([0.7, 0.72, 0.75, 0.73, 0.78, 0.80, 0.82],           "weekly positive"),
        ([0.6, 0.58, 0.55, 0.52, 0.50, 0.48, 0.45],           "weekly negative"),
        ([0.5, 0.51, 0.49, 0.50, 0.51, 0.50, 0.49],           "weekly stable"),
        ([0.3] * 15 + [0.35, 0.38, 0.42, 0.45, 0.50,
          0.52, 0.55, 0.58, 0.60, 0.62, 0.65, 0.67,
          0.68, 0.70, 0.72],                                   "monthly positive"),
    ]
    for ratios, expected in tests:
        pred = best_model.predict_trend(ratios, device=device)
        status = "OK" if expected.split()[-1] == pred else "MISS"
        print(f"  [{status}] expected={expected:25s} -> predicted={pred}")

    print(f"\n  Step 4b Complete!")
    print(f"  LSTM saved -> models/lstm_trend.pt")
    print(f"  Run: python step4_train_llm.py")


if __name__ == "__main__":
    train()
