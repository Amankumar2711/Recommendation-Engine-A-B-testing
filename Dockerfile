FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Generate data and train models at build time so the image is ready to serve.
# In a real pipeline, trained model artifacts would be pulled from a model
# registry (MLflow, S3) instead of trained inside the image.
RUN python data/generate_sample_data.py \
    && python -m src.models.collaborative_filtering --train \
    && python -m src.models.content_based --train

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
