"""
Variant A: item-based collaborative filtering.

Approach: build a user-item interaction matrix, weight events (purchase >
click > view), then use cosine similarity between items to recommend items
similar to what a user has already engaged with.

This is intentionally simple (no matrix factorization / ALS) so it's easy
to explain in an interview, but the interface is written so you could swap
in `implicit`'s ALS or a proper matrix factorization model without changing
the API layer.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "cf_model.pkl"

EVENT_WEIGHTS = {"view": 1.0, "click": 3.0, "purchase": 5.0}


class CollaborativeFilteringModel:
    def __init__(self):
        self.item_similarity = None
        self.user_index = None
        self.item_index = None
        self.interaction_matrix = None

    def fit(self, interactions: pd.DataFrame):
        interactions = interactions.copy()
        interactions["weight"] = interactions["event_type"].map(EVENT_WEIGHTS)

        self.user_index = {u: i for i, u in enumerate(interactions["user_id"].unique())}
        self.item_index = {it: i for i, it in enumerate(interactions["item_id"].unique())}
        self.item_index_rev = {i: it for it, i in self.item_index.items()}

        rows = interactions["user_id"].map(self.user_index)
        cols = interactions["item_id"].map(self.item_index)
        data = interactions["weight"]

        self.interaction_matrix = csr_matrix(
            (data, (rows, cols)),
            shape=(len(self.user_index), len(self.item_index)),
        )

        # item-item similarity from co-interaction patterns
        self.item_similarity = cosine_similarity(self.interaction_matrix.T, dense_output=False)
        return self

    def recommend(self, user_id: str, top_k: int = 10) -> list[str]:
        if user_id not in self.user_index:
            # cold-start user with no history -> caller should fall back
            # to the content-based model instead of calling this
            return []

        u_idx = self.user_index[user_id]
        user_vector = self.interaction_matrix[u_idx]

        scores = user_vector.dot(self.item_similarity).toarray().ravel()

        # zero out items the user already interacted with
        already_seen = user_vector.nonzero()[1]
        scores[already_seen] = -1

        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        return [self.item_index_rev[i] for i in top_idx if scores[i] > 0]

    def save(self, path: Path = MODEL_PATH):
        path.parent.mkdir(exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path = MODEL_PATH) -> "CollaborativeFilteringModel":
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()

    if args.train:
        interactions = pd.read_csv(DATA_DIR / "interactions.csv")
        model = CollaborativeFilteringModel().fit(interactions)
        model.save()
        print(f"Trained CF model on {len(interactions)} interactions -> {MODEL_PATH}")
