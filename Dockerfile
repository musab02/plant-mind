FROM python:3.11-slim AS gateway

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    LLM_PROVIDER=mock

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so downstream packages do not pull CUDA builds
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch \
        torchvision

# Upgrade pip (26.x supports resuming interrupted downloads cleanly)
RUN pip install --no-cache-dir --default-timeout=60 --retries 15 --upgrade pip

# Install runtime dependencies with sklearn/numpy/joblib pinned to match saved artifacts
RUN pip install --no-cache-dir --default-timeout=60 --retries 15 \
        fastapi \
        uvicorn \
        "pydantic>=2" \
        httpx \
        python-multipart \
        "pandas>=2.1" \
        "numpy==2.0.2" \
        "scikit-learn==1.6.1" \
        "joblib==1.5.1" \
        "matplotlib>=3.8" \
        "pillow>=10.0" \
        "pyyaml>=6.0" \
        "reportlab>=4.0,<4.5" \
        "pypdf>=4.0" \
        "google-genai>=1.0" \
        "python-dotenv>=1.0"

RUN pip install --no-cache-dir --default-timeout=60 --retries 15 \
        "ortools>=9.8" \
        "chromadb>=0.5" \
        "numpy==2.0.2"

RUN pip install --no-cache-dir --default-timeout=60 --retries 15 \
        "sentence-transformers>=3.0" \
        "ultralytics>=8.1" \
        "numpy==2.0.2" \
    && pip uninstall -y opencv-python || true \
    && pip install --no-cache-dir --default-timeout=60 --retries 15 opencv-python-headless

COPY . .

EXPOSE 8000

CMD ["uvicorn", "gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]


FROM python:3.11-slim AS dashboard

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY dashboard/requirements.txt /tmp/dashboard-requirements.txt
RUN pip install --no-cache-dir --default-timeout=60 --retries 15 --upgrade pip \
    && pip install --no-cache-dir --default-timeout=60 --retries 15 -r /tmp/dashboard-requirements.txt "pydantic>=2" \
    && rm -f /tmp/dashboard-requirements.txt

COPY shared /app/shared
COPY dashboard /app/dashboard
COPY services/vision/replay_frames /app/services/vision/replay_frames

EXPOSE 8501

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
