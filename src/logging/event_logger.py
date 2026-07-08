"""
Logs every recommendation impression and click event, tagged with the
variant that served it. The results dashboard reads these events to
compute CTR by variant.

Uses Redis lists for simplicity here (append-only log). In a real system
you'd stream this to Kafka -> a warehouse table, but the interface stays
the same, which is the point: the dashboard doesn't care where events
physically live.
"""

import json
import time

from src.feature_store.redis_store import get_redis_client

EVENT_LOG_KEY = "events:log"


def log_impression(user_id: str, variant: str, item_ids: list[str]):
    event = {
        "type": "impression",
        "user_id": user_id,
        "variant": variant,
        "item_ids": item_ids,
        "timestamp": time.time(),
    }
    get_redis_client().rpush(EVENT_LOG_KEY, json.dumps(event))


def log_click(user_id: str, variant: str, item_id: str):
    event = {
        "type": "click",
        "user_id": user_id,
        "variant": variant,
        "item_id": item_id,
        "timestamp": time.time(),
    }
    get_redis_client().rpush(EVENT_LOG_KEY, json.dumps(event))


def read_all_events() -> list[dict]:
    raw_events = get_redis_client().lrange(EVENT_LOG_KEY, 0, -1)
    return [json.loads(e) for e in raw_events]
