"""
STEP 5 — Build RAG Knowledge Base
FIXED: saves as plain dict so any module can load without AttributeError.
Run: python step5_build_rag.py
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RAGRetriever:
    def __init__(self, top_k: int = 3):
        self.top_k      = top_k
        self.vectorizer = TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2),
            max_features=10000, sublinear_tf=True, min_df=1,
        )
        self.context_vectors = None
        self.records         = []

    def fit(self, df: pd.DataFrame):
        self.records = df[["enriched_context", "insight", "risk_level",
                           "performance_label", "study_ratio_class",
                           "distraction_class", "trend_class"]].to_dict("records")
        contexts = [r["enriched_context"] for r in self.records]
        print(f"  Fitting TF-IDF on {len(contexts):,} contexts...")
        self.context_vectors = self.vectorizer.fit_transform(contexts)
        print(f"  TF-IDF matrix shape: {self.context_vectors.shape}")

    def retrieve(self, query_context: str, top_k: int = None) -> list:
        k         = top_k if top_k is not None else self.top_k
        query_vec = self.vectorizer.transform([query_context])
        sims      = cosine_similarity(query_vec, self.context_vectors)[0]
        top_idx   = np.argsort(sims)[::-1][:k]
        results   = []
        for idx in top_idx:
            r = self.records[idx]
            results.append({
                "context":           r["enriched_context"],
                "insight":           r["insight"],
                "risk_level":        r["risk_level"],
                "performance_label": r["performance_label"],
                "study_ratio_class": r["study_ratio_class"],
                "distraction_class": r["distraction_class"],
                "trend_class":       r["trend_class"],
                "similarity_score":  round(float(sims[idx]), 4),
            })
        return results

    def build_augmented_prompt(self, query_context: str) -> str:
        cases = self.retrieve(query_context)
        lines = ["similar cases:"]
        for c in cases:
            lines.append(
                f"- {c['context']} | risk: {c['risk_level']} | "
                f"insight: {c['insight'][:100]}..."
            )
        lines += ["", "current case:", query_context, "insight"]
        return "\n".join(lines)

    # ── Save as plain dict — works from ANY importing module ──
    def save(self, path: str):
        import scipy.sparse
        data = {
            "top_k":          self.top_k,
            "records":        self.records,
            "vectorizer":     self.vectorizer,
            "context_vectors": self.context_vectors,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"  RAG index saved -> {path}")

    @staticmethod
    def load(path: str) -> "RAGRetriever":
        with open(path, "rb") as f:
            data = pickle.load(f)

        # Old format: direct object
        if isinstance(data, RAGRetriever):
            return data

        # New format: reconstruct from dict
        r = RAGRetriever(top_k=data["top_k"])
        r.records         = data["records"]
        r.vectorizer      = data["vectorizer"]
        r.context_vectors = data["context_vectors"]
        return r


def main():
    os.makedirs("rag", exist_ok=True)

    print("=" * 60)
    print("STEP 5 — Building RAG Knowledge Base")
    print("=" * 60)

    df = pd.read_csv("data/training_dataset.csv")
    print(f"  Loaded {len(df):,} samples")

    retriever = RAGRetriever(top_k=3)
    retriever.fit(df)

    # Test
    test_query = ("timeframe daily study_ratio low distraction_ratio high "
                  "weekly_mean weak monthly_volatility high yearly_trend negative "
                  "youtube_intent entertainment risk_level high_risk "
                  "performance poor motivation at_risk_student")
    results = retriever.retrieve(test_query, top_k=3)
    print(f"\n  Top-3 retrieval test:")
    for i, r in enumerate(results, 1):
        print(f"  [{i}] sim={r['similarity_score']:.4f} | risk={r['risk_level']}")
        print(f"      {r['insight'][:80]}...")

    retriever.save("rag/rag_index.pkl")

    # Verify reload
    r2 = RAGRetriever.load("rag/rag_index.pkl")
    test2 = r2.retrieve(test_query, top_k=1)
    print(f"\n  Reload verified — top result sim={test2[0]['similarity_score']:.4f}")
    print("\n  Step 5 Complete! Run: python step6_inference.py")


if __name__ == "__main__":
    main()
