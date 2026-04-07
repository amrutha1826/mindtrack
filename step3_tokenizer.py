"""
STEP 3 — Tokenizer
Builds a word-level vocabulary from training data.
Handles <PAD>, <UNK>, <BOS>, <EOS>, <SEP> tokens properly.

FIXED: saves as plain dict so any script can reload without AttributeError.

Run: python step3_tokenizer.py
"""

import pandas as pd
import pickle
import os
from collections import Counter

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"
SEP_TOKEN = "<SEP>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, SEP_TOKEN]

DOMAIN_TOKENS = [
    "daily", "weekly", "monthly", "yearly",
    "timeframe", "study_ratio", "distraction_ratio", "weekly_mean",
    "monthly_volatility", "yearly_trend", "youtube_intent", "risk_level",
    "performance", "motivation", "insight",
    "high", "medium", "low", "strong", "weak",
    "positive", "negative", "stable",
    "study", "entertainment", "balanced",
    "high_risk", "moderate_risk", "low_risk",
    "excellent", "good", "average", "below_average", "poor",
    "high_achiever", "consistent_performer", "rising_star",
    "steady_learner", "recovering_student", "at_risk_student",
    "needs_attention",
    "the", "student", "shows", "demonstrates", "detected", "observed",
    "engagement", "performance", "behavior", "academic",
    "risk", "distraction", "improvement", "recommended", "pattern",
    "hours", "time", "social", "media", "usage", "level", "trend",
    "ratio", "moderate", "severe", "consistent",
    "declining", "improving", "critical",
    "alert", "intervention", "counseling", "habit",
    "schedule", "goals", "targets", "progress", "trajectory",
    "focus", "discipline", "mindset", "learning", "mental", "health",
    "is", "and", "with", "for", "has", "an", "a", "of", "in", "to",
    "are", "this", "that", "not", "but", "may", "be", "as", "at",
    "or", "by", "on", "from", "it", "its", "have", "been", "their",
    "very", "also", "further", "more", "less", "while", "which",
    "should", "must", "can", "will", "could", "would",
    "significantly", "immediately", "gradually", "overall",
    "current", "previous", "high_achiever", "at_risk_student",
]


def preprocess_text(text: str) -> list:
    return text.lower().strip().split()


class WordTokenizer:
    def __init__(self, min_freq: int = 1):
        self.min_freq   = min_freq
        self.word2idx   = {}
        self.idx2word   = {}
        self.vocab_size = 0
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3
        self.sep_id = 4

    def build_vocab(self, texts: list):
        counter = Counter()
        for text in texts:
            counter.update(preprocess_text(text))

        self.word2idx = {}
        for i, tok in enumerate(SPECIAL_TOKENS):
            self.word2idx[tok] = i

        idx = len(SPECIAL_TOKENS)
        for tok in DOMAIN_TOKENS:
            t = tok.lower()
            if t not in self.word2idx:
                self.word2idx[t] = idx
                idx += 1

        for word, freq in counter.most_common():
            if word not in self.word2idx and freq >= self.min_freq:
                self.word2idx[word] = idx
                idx += 1

        self.idx2word   = {v: k for k, v in self.word2idx.items()}
        self.vocab_size = len(self.word2idx)
        self.pad_id = self.word2idx[PAD_TOKEN]
        self.unk_id = self.word2idx[UNK_TOKEN]
        self.bos_id = self.word2idx[BOS_TOKEN]
        self.eos_id = self.word2idx[EOS_TOKEN]
        self.sep_id = self.word2idx[SEP_TOKEN]

    def encode(self, text: str, max_len: int = None, add_special: bool = True) -> list:
        tokens = preprocess_text(text)
        ids    = [self.word2idx.get(t, self.unk_id) for t in tokens]
        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]
        if max_len is not None:
            ids = ids[:max_len] if len(ids) >= max_len else ids + [self.pad_id] * (max_len - len(ids))
        return ids

    def decode(self, ids: list, skip_special: bool = True) -> str:
        skip = {self.pad_id, self.bos_id, self.eos_id, self.sep_id} if skip_special else set()
        return " ".join(self.idx2word.get(i, UNK_TOKEN) for i in ids if i not in skip)

    def encode_context_and_insight(self, context: str, insight: str, max_len: int = 256) -> list:
        ctx_ids = [self.word2idx.get(t, self.unk_id) for t in preprocess_text(context)]
        ins_ids = [self.word2idx.get(t, self.unk_id) for t in preprocess_text(insight)]
        ids     = [self.bos_id] + ctx_ids + [self.sep_id] + ins_ids + [self.eos_id]
        if len(ids) < max_len:
            ids = ids + [self.pad_id] * (max_len - len(ids))
        else:
            ids = ids[:max_len]
        return ids

    def save(self, path: str):
        """Save as plain dict — works when loaded from ANY module."""
        data = {
            "word2idx":   self.word2idx,
            "idx2word":   self.idx2word,
            "vocab_size": self.vocab_size,
            "pad_id":     self.pad_id,
            "unk_id":     self.unk_id,
            "bos_id":     self.bos_id,
            "eos_id":     self.eos_id,
            "sep_id":     self.sep_id,
            "min_freq":   self.min_freq,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"  Tokenizer saved -> {path}")

    @staticmethod
    def load(path: str) -> "WordTokenizer":
        """
        Load from any script without AttributeError.
        Works whether called from step6, step7, or anywhere else.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        # If somehow old-format object was saved, return it directly
        if isinstance(data, WordTokenizer):
            return data

        # Normal path: reconstruct from dict
        tok = WordTokenizer()
        tok.word2idx   = data["word2idx"]
        tok.idx2word   = {int(k): v for k, v in data["idx2word"].items()}
        tok.vocab_size = data["vocab_size"]
        tok.pad_id     = data["pad_id"]
        tok.unk_id     = data["unk_id"]
        tok.bos_id     = data["bos_id"]
        tok.eos_id     = data["eos_id"]
        tok.sep_id     = data["sep_id"]
        tok.min_freq   = data.get("min_freq", 1)
        return tok


def main():
    os.makedirs("models", exist_ok=True)
    print("=" * 60)
    print("STEP 3 — Building Tokenizer & Vocabulary")
    print("=" * 60)

    df = pd.read_csv("data/training_dataset.csv")
    print(f"  Loaded {len(df):,} samples")

    all_texts = df["enriched_text"].tolist()
    print("  Building vocabulary...")
    tokenizer = WordTokenizer(min_freq=1)
    tokenizer.build_vocab(all_texts)

    print(f"\n  Vocab size : {tokenizer.vocab_size:,} tokens")
    print(f"  PAD={tokenizer.pad_id}  UNK={tokenizer.unk_id}  "
          f"BOS={tokenizer.bos_id}  EOS={tokenizer.eos_id}  SEP={tokenizer.sep_id}")

    test_ctx = ("timeframe daily study_ratio low distraction_ratio high "
                "weekly_mean weak monthly_volatility high yearly_trend negative "
                "youtube_intent entertainment risk_level high_risk "
                "performance poor motivation at_risk_student")
    test_ins = "The student shows declining engagement and requires immediate intervention."

    unk_in_ctx = [t for t in preprocess_text(test_ctx) if t not in tokenizer.word2idx]
    if unk_in_ctx:
        print(f"\n  UNK tokens in context: {unk_in_ctx}")
    else:
        print(f"\n  0 UNK tokens in context -- all domain tokens guaranteed!")

    tokenizer.save("models/tokenizer.pkl")

    # Verify reload from scratch
    tok2 = WordTokenizer.load("models/tokenizer.pkl")
    assert tok2.vocab_size == tokenizer.vocab_size
    print(f"  Reload verified -- vocab_size: {tok2.vocab_size}")

    with open("models/vocabulary.txt", "w", encoding="utf-8") as f:
        for word, idx in sorted(tokenizer.word2idx.items(), key=lambda x: x[1]):
            f.write(f"{idx}\t{word}\n")

    print("\n  Step 3 Complete! Run: python step4_train_llm.py")


if __name__ == "__main__":
    main()
