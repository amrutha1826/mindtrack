"""
STEP 4 — Train Transformer LLM from Scratch
Trains a causal autoregressive Transformer language model.
Architecture: Transformer Decoder with Multi-Head Self-Attention.
Run: python step4_train_llm.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import pickle
import os
import math
import time
from tqdm import tqdm

from step3_tokenizer import WordTokenizer

# ─────────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────────
MAX_SEQ_LEN   = 256      # Max tokens per training sequence
EMBED_DIM     = 256      # Embedding dimension
NUM_HEADS     = 8        # Multi-head attention heads
NUM_LAYERS    = 6        # Transformer decoder layers
FF_DIM        = 1024     # Feed-forward hidden dimension
DROPOUT       = 0.15     # Slightly higher dropout for 100K dataset
BATCH_SIZE    = 64       # Larger batch = more stable gradients
EPOCHS        = 50       # 50 epochs for proper learning
LEARNING_RATE = 2e-4     # Slightly lower LR for stability
WARMUP_STEPS  = 1000     # More warmup for larger dataset
GRAD_CLIP     = 1.0      # Gradient clipping max norm
SAVE_EVERY    = 5        # Save checkpoint every N epochs


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────

class StudentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: WordTokenizer, max_len: int):
        self.tokenizer = tokenizer
        self.max_len   = max_len
        self.samples   = []

        print(f"  Encoding {len(df):,} samples...")
        for _, row in df.iterrows():
            context = str(row["enriched_context"])
            insight = str(row["insight"])
            ids = tokenizer.encode_context_and_insight(context, insight, max_len=max_len)
            self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids = torch.tensor(self.samples[idx], dtype=torch.long)
        x   = ids[:-1]   # input: all tokens except last
        y   = ids[1:]    # target: all tokens shifted right
        return x, y


# ─────────────────────────────────────────────
# POSITIONAL ENCODING
# ─────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [B, T, D]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ─────────────────────────────────────────────
# TRANSFORMER LLM — Decoder Only (GPT-style)
# ─────────────────────────────────────────────

class TransformerLLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        ff_dim: int,
        max_seq_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size  = vocab_size
        self.embed_dim   = embed_dim
        self.max_seq_len = max_seq_len

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(embed_dim, max_len=max_seq_len + 10, dropout=dropout)

        # Transformer decoder layers (with causal masking)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,       # Pre-norm for stability
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # Layer norm + output projection
        self.norm       = nn.LayerNorm(embed_dim)
        self.output_proj = nn.Linear(embed_dim, vocab_size, bias=False)

        # Tie weights between embedding and output projection (standard practice)
        self.output_proj.weight = self.token_embedding.weight

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)

    def _make_causal_mask(self, seq_len: int, device):
        """Upper-triangular mask to prevent attending to future tokens."""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
        return mask

    def forward(self, x, padding_mask=None):
        """
        x: [B, T] token IDs
        Returns logits: [B, T, vocab_size]
        """
        B, T = x.shape
        device = x.device

        # Embed + positional encode
        emb = self.token_embedding(x) * math.sqrt(self.embed_dim)
        emb = self.pos_encoding(emb)

        # Causal mask
        causal_mask = self._make_causal_mask(T, device)

        # Padding mask: True where PAD
        pad_mask = (x == 0) if padding_mask is None else padding_mask

        # In GPT-style decoder-only, we pass the same tensor as memory
        # We use a dummy memory of zeros
        memory = torch.zeros(B, 1, self.embed_dim, device=device)

        out = self.transformer(
            tgt=emb,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=pad_mask,
        )
        out = self.norm(out)
        logits = self.output_proj(out)  # [B, T, vocab_size]
        return logits

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: list,
        tokenizer: WordTokenizer,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int = 50,
        device: str = "cpu",
    ) -> str:
        """
        Autoregressive generation from a prompt.
        """
        self.eval()
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        for _ in range(max_new_tokens):
            # Truncate if too long
            if ids.shape[1] >= self.max_seq_len:
                ids = ids[:, -self.max_seq_len + 1:]

            logits = self.forward(ids)
            next_logits = logits[0, -1, :] / temperature

            # Top-k filtering
            if top_k > 0:
                top_vals, _ = torch.topk(next_logits, top_k)
                threshold = top_vals[-1]
                next_logits[next_logits < threshold] = float("-inf")

            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

            # Stop on EOS
            if next_id.item() == tokenizer.eos_id:
                break

            ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)

        # Decode only the generated part (after the SEP token)
        generated_ids = ids[0].tolist()
        try:
            sep_pos = generated_ids.index(tokenizer.sep_id)
            insight_ids = generated_ids[sep_pos + 1:]
        except ValueError:
            insight_ids = generated_ids

        return tokenizer.decode(insight_ids)


# ─────────────────────────────────────────────
# TRAINING UTILITIES
# ─────────────────────────────────────────────

class WarmupCosineLR:
    """Custom learning rate scheduler: linear warmup + cosine decay."""
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-5):
        self.optimizer    = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps
        self.min_lr       = min_lr
        self.base_lr      = optimizer.param_groups[0]["lr"]
        self.step_count   = 0

    def step(self):
        self.step_count += 1
        if self.step_count < self.warmup_steps:
            lr = self.base_lr * (self.step_count / self.warmup_steps)
        else:
            progress = (self.step_count - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

        for pg in self.optimizer.param_groups:
            pg["lr"] = lr
        return lr


def compute_loss(logits, targets, pad_id=0):
    """Cross-entropy loss ignoring PAD tokens."""
    B, T, V = logits.shape
    logits  = logits.reshape(B * T, V)
    targets = targets.reshape(B * T)
    loss    = F.cross_entropy(logits, targets, ignore_index=pad_id)
    return loss


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────

def main():
    os.makedirs("models", exist_ok=True)

    print("=" * 60)
    print("STEP 4 — Training Transformer LLM from Scratch")
    print("=" * 60)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Load tokenizer
    tokenizer = WordTokenizer.load("models/tokenizer.pkl")
    print(f"  Vocabulary size: {tokenizer.vocab_size:,}")

    # Load data
    df = pd.read_csv("data/training_dataset.csv")
    print(f"  Training samples: {len(df):,}")

    # Train/val split
    val_size  = int(0.05 * len(df))
    val_df    = df.iloc[:val_size].copy()
    train_df  = df.iloc[val_size:].copy()
    print(f"  Train: {len(train_df):,} | Val: {len(val_df):,}")

    # Build datasets
    print("\n  Building datasets...")
    train_ds = StudentDataset(train_df, tokenizer, MAX_SEQ_LEN)
    val_ds   = StudentDataset(val_df,   tokenizer, MAX_SEQ_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=(device == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=0)

    # Build model
    model = TransformerLLM(
        vocab_size  = tokenizer.vocab_size,
        embed_dim   = EMBED_DIM,
        num_heads   = NUM_HEADS,
        num_layers  = NUM_LAYERS,
        ff_dim      = FF_DIM,
        max_seq_len = MAX_SEQ_LEN,
        dropout     = DROPOUT,
    ).to(device)

    total_params = count_parameters(model)
    print(f"\n  Model parameters: {total_params:,}")

    # Optimizer + Scheduler
    optimizer    = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps  = EPOCHS * len(train_loader)
    scheduler    = WarmupCosineLR(optimizer, WARMUP_STEPS, total_steps)

    # ── AUTO-RESUME from best checkpoint if it exists ──
    start_epoch   = 1
    train_losses  = []
    val_losses    = []
    best_val_loss = float("inf")

    RESUME_PATH = "models/llm_model_best.pt"
    if os.path.exists(RESUME_PATH):
        print(f"\n  Found existing checkpoint: {RESUME_PATH}")
        try:
            ckpt        = torch.load(RESUME_PATH, map_location=device, weights_only=False)
            saved_epoch = ckpt.get("epoch", 0)
            saved_loss  = ckpt.get("val_loss", float("inf"))

            if saved_epoch >= EPOCHS:
                print(f"  Training already completed ({saved_epoch}/{EPOCHS} epochs).")
                print(f"  Delete {RESUME_PATH} to retrain from scratch.")
                return

            # Only resume if the saved vocab matches current tokenizer
            saved_vocab = ckpt.get("config", {}).get("vocab_size", 0)
            if saved_vocab != tokenizer.vocab_size:
                print(f"  Vocab mismatch (saved={saved_vocab} vs current={tokenizer.vocab_size})")
                print(f"  Starting fresh (not resuming).")
            else:
                model.load_state_dict(ckpt["model_state_dict"])
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                start_epoch   = saved_epoch + 1
                best_val_loss = saved_loss
                train_losses  = ckpt.get("train_losses", [])
                val_losses    = ckpt.get("val_losses", [])
                # Fast-forward scheduler to correct step
                for _ in range(saved_epoch * len(train_loader)):
                    scheduler.step()
                print(f"  Resuming from epoch {start_epoch}/{EPOCHS}  "
                      f"(best val_loss so far: {best_val_loss:.4f})")
        except Exception as e:
            print(f"  Could not load checkpoint ({e}). Starting fresh.")

    # ── Training Loop ──
    print(f"\n{'─' * 60}")
    if start_epoch == 1:
        print(f"  Starting training for {EPOCHS} epochs...")
    else:
        print(f"  Resuming training: epoch {start_epoch} → {EPOCHS}")
    print(f"{'─' * 60}")

    for epoch in range(start_epoch, EPOCHS + 1):
        # ── Train ──
        model.train()
        epoch_train_loss = 0.0
        t_start = time.time()

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]", leave=False):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss   = compute_loss(logits, y, pad_id=tokenizer.pad_id)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()

            epoch_train_loss += loss.item()

        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # ── Validate ──
        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss   = compute_loss(logits, y, pad_id=tokenizer.pad_id)
                epoch_val_loss += loss.item()

        avg_val_loss = epoch_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        elapsed = time.time() - t_start
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"  Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | "
              f"LR: {current_lr:.2e} | "
              f"Time: {elapsed:.1f}s")

        # Save best model (includes loss history for resume)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "train_losses": train_losses,   # full history for resume
                "val_losses": val_losses,       # full history for resume
                "config": {
                    "vocab_size": tokenizer.vocab_size,
                    "embed_dim": EMBED_DIM,
                    "num_heads": NUM_HEADS,
                    "num_layers": NUM_LAYERS,
                    "ff_dim": FF_DIM,
                    "max_seq_len": MAX_SEQ_LEN,
                    "dropout": DROPOUT,
                },
            }, "models/llm_model_best.pt")
            print(f"    ✅ Best model saved (val_loss={best_val_loss:.4f})")

        # Periodic checkpoint
        if epoch % SAVE_EVERY == 0:
            torch.save(model.state_dict(), f"models/llm_checkpoint_epoch{epoch}.pt")

    # Save final model
    torch.save({
        "epoch": EPOCHS,
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": tokenizer.vocab_size,
            "embed_dim": EMBED_DIM,
            "num_heads": NUM_HEADS,
            "num_layers": NUM_LAYERS,
            "ff_dim": FF_DIM,
            "max_seq_len": MAX_SEQ_LEN,
            "dropout": DROPOUT,
        },
    }, "models/llm_model.pt")

    # Save loss history
    loss_df = pd.DataFrame({"epoch": range(1, EPOCHS+1), "train_loss": train_losses, "val_loss": val_losses})
    loss_df.to_csv("models/training_loss.csv", index=False)

    # Quick generation test
    print(f"\n{'─' * 60}")
    print("  Generation Test (using best model):")
    print(f"{'─' * 60}")
    checkpoint = torch.load("models/llm_model_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_context = "timeframe daily study_ratio low distraction_ratio high weekly_mean weak monthly_volatility high yearly_trend negative youtube_intent entertainment risk_level high_risk performance poor motivation at_risk_student"
    prompt_ids   = tokenizer.encode(test_context, add_special=True)
    # Add SEP to tell model to start generating insight
    prompt_ids.pop()  # remove EOS
    prompt_ids.append(tokenizer.sep_id)

    generated = model.generate(prompt_ids, tokenizer, max_new_tokens=80,
                                temperature=0.8, top_k=40, device=device)
    print(f"\n  Input: {test_context[:80]}...")
    print(f"\n  Generated Insight:\n  {generated}")

    print(f"\n{'=' * 60}")
    print(f"✅ Training Complete!")
    print(f"   Best Val Loss : {best_val_loss:.4f}")
    print(f"   Model saved   → models/llm_model_best.pt")
    print(f"   Loss history  → models/training_loss.csv")
    print("✅ Step 4 Complete! Run: python step5_build_rag.py")


if __name__ == "__main__":
    main()