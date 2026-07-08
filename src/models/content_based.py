"""
Variant B: content-based recommendations, used as the cold-start fallback.

Approach: represent each item as a TF-IDF vector over its category + tags,
and recommend items similar to the categories a user says they prefer (or,
for a returning user with some history, similar to items they've already
engaged with). This needs no other users' data, so it works from a user's
very first session.
"""

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "content_model.pkl"


class ContentBasedModel:
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self.item_vectors = None
        self.items = None

    def fit(self, items: pd.DataFrame):
        self.items = items.reset_index(drop=True)
        corpus = self.items["category"] + " " + self.items["tags"]
        self.item_vectors = self.vectorizer.fit_transform(corpus)
        return self

    def recommend_for_categories(self, preferred_categories: list[str], top_k: int = 10) -> list[str]:
        """Cold-start path: no interaction history yet, just stated/inferred preferences."""
        query = " ".join(preferred_categories)
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, self.item_vectors).ravel()
        top_idx = sims.argsort()[::-1][:top_k]
        return self.items.iloc[top_idx]["item_id"].tolist()

    def recommend_similar_to_item(self, item_id: str, top_k: int = 10) -> list[str]:
        """Warm path: recommend items similar to one the user just viewed."""
        idx = self.items.index[self.items["item_id"] == item_id]
        if len(idx) == 0:
            return []
        sims = cosine_similarity(self.item_vectors[idx[0]], self.item_vectors).ravel()
        top_idx = sims.argsort()[::-1]
        top_idx = [i for i in top_idx if i != idx[0]][:top_k]
        return self.items.iloc[top_idx]["item_id"].tolist()

    def save(self, path: Path = MODEL_PATH):
        path.parent.mkdir(exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path = MODEL_PATH) -> "ContentBasedModel":
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()

    if args.train:
        items = pd.read_csv(DATA_DIR / "items.csv")
        model = ContentBasedModel().fit(items)
        model.save()
        print(f"Trained content-based model on {len(items)} items -> {MODEL_PATH}")
