"""
FastAPI service. Endpoints:
  GET  /recommend/{user_id}   -> returns recommendations + logs an impression
  POST /click                 -> logs a click event (call this from your
                                  frontend when a user clicks a recommended item)
  GET  /health                -> liveness check
"""

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.api.ab_router import assign_variant, VARIANT_A, VARIANT_B
from src.feature_store.redis_store import FeatureStore
from src.logging.event_logger import log_click, log_impression
from src.models.collaborative_filtering import CollaborativeFilteringModel
from src.models.content_based import ContentBasedModel

app = FastAPI(title="Hybrid recommendation engine")

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# Load models once at startup rather than per-request
cf_model: CollaborativeFilteringModel | None = None
content_model: ContentBasedModel | None = None
users_df: pd.DataFrame | None = None
feature_store = FeatureStore()


@app.on_event("startup")
def load_models():
    global cf_model, content_model, users_df
    cf_model = CollaborativeFilteringModel.load()
    content_model = ContentBasedModel.load()
    users_df = pd.read_csv(DATA_DIR / "users.csv").set_index("user_id")


class ClickEvent(BaseModel):
    user_id: str
    item_id: str
    variant: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend/{user_id}")
def recommend(user_id: str, top_k: int = 10):
    if cf_model is None or content_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet")

    variant = assign_variant(user_id)

    if variant == VARIANT_A:
        item_ids = cf_model.recommend(user_id, top_k=top_k)
        # cold-start safety net: if CF has no history for this user,
        # silently fall back to content-based rather than returning nothing
        if not item_ids:
            variant = VARIANT_B
            item_ids = _content_based_for_user(user_id, top_k)
    else:
        item_ids = _content_based_for_user(user_id, top_k)

    log_impression(user_id, variant, item_ids)

    return {
        "user_id": user_id,
        "variant": variant,
        "recommendations": item_ids,
    }


@app.post("/click")
def click(event: ClickEvent):
    log_click(event.user_id, event.variant, event.item_id)
    return {"status": "logged"}


def _content_based_for_user(user_id: str, top_k: int) -> list[str]:
    if users_df is not None and user_id in users_df.index:
        preferred = users_df.loc[user_id, "preferred_categories"].split(",")
    else:
        preferred = ["electronics"]  # unknown user fallback default
    return content_model.recommend_for_categories(preferred, top_k=top_k)
