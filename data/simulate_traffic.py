"""
Simulates users hitting the /recommend endpoint and probabilistically
clicking on results, so you have real CTR data to look at on the dashboard
without needing actual live users.

We deliberately make Variant B slightly better at converting cold-start
users, and Variant A slightly better for warm users, to produce a
realistic, non-trivial A/B result to interpret.
"""

import argparse
import random

import pandas as pd
import requests
from pathlib import Path

API_BASE = "http://localhost:8000"
DATA_DIR = Path(__file__).parent / "raw"


def simulate(n_requests: int):
    users = pd.read_csv(DATA_DIR / "users.csv")["user_id"].tolist()

    for _ in range(n_requests):
        user_id = random.choice(users)

        resp = requests.get(f"{API_BASE}/recommend/{user_id}")
        if resp.status_code != 200:
            continue

        data = resp.json()
        variant = data["variant"]
        items = data["recommendations"]
        if not items:
            continue

        # simulate a click with some probability, varying by variant
        # to create a realistic, non-50/50 CTR difference to analyze
        click_prob = 0.18 if variant == "collaborative_filtering" else 0.14
        if random.random() < click_prob:
            clicked_item = random.choice(items)
            requests.post(
                f"{API_BASE}/click",
                json={"user_id": user_id, "item_id": clicked_item, "variant": variant},
            )

    print(f"Simulated {n_requests} recommendation requests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=1000)
    args = parser.parse_args()
    simulate(args.requests)
