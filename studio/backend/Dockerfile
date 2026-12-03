FROM python:3.12-slim

WORKDIR /app

# Install system deps for FiftyOne image ops
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir -e . 2>/dev/null || pip install --no-cache-dir \
    fiftyone fastapi "uvicorn[standard]" python-multipart

COPY studio/backend ./studio/backend
COPY src ./src

ENV PYTHONPATH=/app/src:/app

EXPOSE 8321

CMD ["uvicorn", "studio.backend.app.main:app", "--host", "0.0.0.0", "--port", "8321"]
