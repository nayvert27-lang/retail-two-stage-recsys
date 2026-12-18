# Lightweight image for the FastAPI recommender.
# Build:  docker build -t recsys-semantic-ids .
# Run:    docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" recsys-semantic-ids
# The container serves trained artifacts (run `make all` first); it does not train.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# CPU-only torch keeps the image ~1 GB smaller than the default CUDA wheel.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir .
COPY configs ./configs

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

ENV RECSYS_CONFIG=configs/default.yaml PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "recsys.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
