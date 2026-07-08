# Hybrid recommendation engine with A/B testing

A production-style recommendation system that combines collaborative filtering
with a content-based fallback for cold-start users, served behind an API,
tested via a built-in A/B framework, and monitored on a results dashboard.

## Architecture

```
User request
     |
     v
A/B test router  -->  Model A: Collaborative filtering
     |                       (uses Redis feature store)
     |
     +---------------->  Model B: Content-based fallback
                                (cold start)
     |
     v
Serve + log event (variant shown, items shown, click/no-click)
     |
     v
Results dashboard (CTR by variant, statistical significance)
```

## Project structure

```
reco-engine-ab-test/
├── README.md
├── requirements.txt
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── data/
│   └── generate_sample_data.py   # synthetic users/items/interactions
├── src/
│   ├── models/
│   │   ├── collaborative_filtering.py
│   │   └── content_based.py
│   ├── feature_store/
│   │   └── redis_store.py
│   ├── api/
│   │   ├── main.py               # FastAPI app
│   │   └── ab_router.py          # variant assignment logic
│   ├── logging/
│   │   └── event_logger.py       # writes impressions/clicks to Redis + file
│   └── dashboard/
│       └── app.py                # Streamlit results dashboard
└── tests/
    └── test_ab_router.py
```

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start Redis (feature store + event log)
docker run -d -p 6379:6379 redis:7-alpine

# 3. Generate synthetic data and train both models
python data/generate_sample_data.py
python -m src.models.collaborative_filtering --train
python -m src.models.content_based --train

# 4. Run the API
uvicorn src.api.main:app --reload --port 8000

# 5. In another terminal, simulate traffic
python data/simulate_traffic.py --requests 2000

# 6. Launch the results dashboard
streamlit run src/dashboard/app.py
```

Then hit `http://localhost:8000/recommend/{user_id}` or open the dashboard
at `http://localhost:8501` to see CTR by variant update live.

## What makes this "production-grade" rather than a notebook demo

- **Deterministic, sticky A/B assignment** — a user always sees the same
  variant across a session (hash-based bucketing), which is how real
  experimentation platforms avoid contaminating results.
- **Cold-start handling** — new users automatically get content-based
  recommendations until they have enough interaction history.
- **Feature store** — user/item features are precomputed and cached in
  Redis instead of recomputed per-request.
- **Structured event logging** — every impression and click is logged with
  a variant tag, enabling the CTR-by-variant comparison.
- **Model versioning** — trained models are saved with a timestamp/version
  so you can roll back or compare across training runs.
- **Tests** — the A/B router's bucketing logic is unit tested for
  determinism and split ratio.

## Next steps to extend this further

- Swap the naive CTR comparison for a proper statistical significance test
  (e.g. a chi-squared or sequential test) before declaring a winner.
- Add a real feature store schema (user embeddings, item embeddings,
  recency-weighted interaction counts).
- Containerize with the included `Dockerfile` + `docker-compose.yml` and
  deploy to a free-tier host (Render, Railway, or a single EC2/GCP VM).
- Add authentication and rate limiting to the API before calling it
  "production ready" in an interview — be ready to say what's missing too.
