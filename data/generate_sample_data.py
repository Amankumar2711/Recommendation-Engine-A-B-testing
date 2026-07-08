"""
Generates a synthetic e-commerce-style dataset:
  - users.csv        (user_id, signup_day)
  - items.csv         (item_id, category, tags, price)
  - interactions.csv  (user_id, item_id, event_type, timestamp)

This stands in for a real dataset. Swap this out for a real product/user
interaction table (e.g. exported from a warehouse) when you're ready to
make this genuinely "real" for your portfolio.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

N_USERS = 2000
N_ITEMS = 500
N_INTERACTIONS = 40000
CATEGORIES = ["electronics", "books", "fashion", "home", "sports", "beauty", "toys"]

OUT_DIR = Path(__file__).parent / "raw"
OUT_DIR.mkdir(exist_ok=True)


def generate_items() -> pd.DataFrame:
    categories = RNG.choice(CATEGORIES, size=N_ITEMS)
    prices = RNG.gamma(shape=2.0, scale=500, size=N_ITEMS).round(2)
    tags = [
        f"{cat}-tag{RNG.integers(1, 5)} {cat}-tag{RNG.integers(1, 5)}"
        for cat in categories
    ]
    return pd.DataFrame(
        {
            "item_id": [f"item_{i}" for i in range(N_ITEMS)],
            "category": categories,
            "tags": tags,
            "price": prices,
        }
    )


def generate_users() -> pd.DataFrame:
    signup_day = RNG.integers(0, 180, size=N_USERS)
    # give each user a latent preference for 1-2 categories so collaborative
    # filtering has real signal to learn
    n_pref = RNG.integers(1, 3, size=N_USERS)
    preferences = [
        list(RNG.choice(CATEGORIES, size=n, replace=False)) for n in n_pref
    ]
    return pd.DataFrame(
        {
            "user_id": [f"user_{i}" for i in range(N_USERS)],
            "signup_day": signup_day,
            "preferred_categories": [",".join(p) for p in preferences],
        }
    )


def generate_interactions(users: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    rows = []
    item_categories = items.set_index("item_id")["category"]

    for _ in range(N_INTERACTIONS):
        user = users.iloc[RNG.integers(0, len(users))]
        prefs = user["preferred_categories"].split(",")

        # 80% of the time, interact with an item matching the user's taste
        if RNG.random() < 0.8:
            candidate_items = items[items["category"].isin(prefs)]
            if candidate_items.empty:
                candidate_items = items
        else:
            candidate_items = items

        item = candidate_items.iloc[RNG.integers(0, len(candidate_items))]
        event_type = RNG.choice(
            ["view", "click", "purchase"], p=[0.6, 0.3, 0.1]
        )
        timestamp = RNG.integers(0, 180 * 24 * 3600)

        rows.append(
            {
                "user_id": user["user_id"],
                "item_id": item["item_id"],
                "event_type": event_type,
                "timestamp": timestamp,
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    users = generate_users()
    items = generate_items()
    interactions = generate_interactions(users, items)

    users.to_csv(OUT_DIR / "users.csv", index=False)
    items.to_csv(OUT_DIR / "items.csv", index=False)
    interactions.to_csv(OUT_DIR / "interactions.csv", index=False)

    print(f"Generated {len(users)} users, {len(items)} items, "
          f"{len(interactions)} interactions -> {OUT_DIR}")
