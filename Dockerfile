# -----------------------------------------------------------------------
# KIKI Lattice Structure Optimizer — Dockerfile
#
# Build:
#   docker build -t kiki-tool .
#
# Run:
#   docker run -p 8000:8000 -v ./models:/app/src/serving/model kiki-tool
#
# The trained model must be mounted into /app/src/serving/model/ at runtime.
# Download from GCS:
#   gcloud storage cp gs://kiki-agent-data/models/extra_trees_model.pkl ./models/
#   gcloud storage cp gs://kiki-agent-data/models/normalizer.csv ./models/
# -----------------------------------------------------------------------

FROM python:3.11-slim

WORKDIR /app

# Install Python dependencies
COPY pyproject.toml .
COPY src/ ./src/
RUN pip install --no-cache-dir .

# Copy entrypoint script
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

EXPOSE 8000

CMD ["./entrypoint.sh"]
