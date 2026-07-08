"""
A minimal feature store: caches per-user and per-item features in Redis so
the API doesn't recompute them on every request. In a real system this
would be populated by an offline batch job (e.g. daily Spark/Airflow run);
here we populate it lazily on first read for simplicity.
"""

import json
import os
from functools import lru_cache

import redis

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))

USER_FEATURE_PREFIX = "feat:user:"
ITEM_FEATURE_PREFIX = "feat:item:"
FEATURE_TTL_SECONDS = 60 * 60 * 24  # 24h cache


@lru_cache
def get_redis_client() -> redis.Redis:
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=REDIS_DB, decode_responses=True)


class FeatureStore:
    def __init__(self, client: redis.Redis | None = None):
        self.client = client or get_redis_client()

    def get_user_features(self, user_id: str) -> dict | None:
        raw = self.client.get(USER_FEATURE_PREFIX + user_id)
        return json.loads(raw) if raw else None

    def set_user_features(self, user_id: str, features: dict):
        self.client.setex(
            USER_FEATURE_PREFIX + user_id, FEATURE_TTL_SECONDS, json.dumps(features)
        )

    def get_item_features(self, item_id: str) -> dict | None:
        raw = self.client.get(ITEM_FEATURE_PREFIX + item_id)
        return json.loads(raw) if raw else None

    def set_item_features(self, item_id: str, features: dict):
        self.client.setex(
            ITEM_FEATURE_PREFIX + item_id, FEATURE_TTL_SECONDS, json.dumps(features)
        )

    def is_known_user(self, user_id: str) -> bool:
        """Used to decide cold-start routing: has this user got any cached history?"""
        return self.client.exists(USER_FEATURE_PREFIX + user_id) == 1
