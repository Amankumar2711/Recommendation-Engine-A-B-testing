import pandas as pd
from pathlib import Path
from src.models.collaborative_filtering import CollaborativeFilteringModel, MODEL_PATH as CF_MODEL_PATH
from src.models.content_based import ContentBasedModel, MODEL_PATH as CB_MODEL_PATH

DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"

def main():
    print("Training CF model...")
    interactions = pd.read_csv(DATA_DIR / "interactions.csv")
    cf_model = CollaborativeFilteringModel().fit(interactions)
    cf_model.save(CF_MODEL_PATH)
    print(f"Trained CF model on {len(interactions)} interactions -> {CF_MODEL_PATH}")

    print("Training CB model...")
    items = pd.read_csv(DATA_DIR / "items.csv")
    cb_model = ContentBasedModel().fit(items)
    cb_model.save(CB_MODEL_PATH)
    print(f"Trained content-based model on {len(items)} items -> {CB_MODEL_PATH}")

if __name__ == "__main__":
    main()
