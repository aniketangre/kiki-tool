#!/usr/bin/env bash
set -e

MODEL_FILE="/app/src/serving/model/extra_trees_model.pkl"

if [ ! -f "$MODEL_FILE" ]; then
    echo "ERROR: Model file not found at $MODEL_FILE"
    echo "Download it to the host and mount it via Docker volume."
    echo "  gcloud storage cp gs://kiki-agent-data/models/extra_trees_model.pkl ./models/"
    echo "  gcloud storage cp gs://kiki-agent-data/models/normalizer.csv ./models/"
    exit 1
fi

echo "Model found. Starting API server..."
exec uvicorn src.app.main:app --host 0.0.0.0 --port 8000
