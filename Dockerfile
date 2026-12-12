FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp/fraudguard
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o 65534 -g 65534 /tmp/fraudguard

COPY requirements-lock.txt requirements-serving.txt requirements-dashboard.txt ./
# Keep persisted model dependencies aligned with the training environment.
RUN grep -E '^(joblib|numpy|pandas|pyarrow|scikit-learn|scipy|threadpoolctl|xgboost)==' \
        requirements-lock.txt | sed 's/^xgboost==/xgboost-cpu==/' > /tmp/model-requirements.txt \
    && pip install --no-cache-dir --timeout 120 --retries 10 -r /tmp/model-requirements.txt \
        -r requirements-serving.txt -r requirements-dashboard.txt

COPY api api
COPY configs configs
COPY dashboard dashboard
COPY streaming streaming
COPY src src
COPY .streamlit .streamlit

USER 65534:65534
