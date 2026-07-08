"""
A/B test assignment logic.

Key production requirement: a given user must ALWAYS see the same variant
across requests during an experiment (otherwise your CTR comparison is
contaminated by users bouncing between variants). We achieve this with
deterministic hash-based bucketing instead of `random.choice()` per request.
"""

import hashlib
import os

VARIANT_A = "collaborative_filtering"
VARIANT_B = "content_based"

SPLIT_RATIO = float(os.getenv("AB_TEST_VARIANT_B_SPLIT", 0.5))


def assign_variant(user_id: str, split_ratio: float = SPLIT_RATIO) -> str:
    """
    Deterministically buckets a user into variant A or B based on a hash of
    their user_id. Same user_id -> always the same variant, no state needed.
    """
    digest = hashlib.sha256(user_id.encode()).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF  # -> float in [0, 1)

    return VARIANT_B if bucket < split_ratio else VARIANT_A
