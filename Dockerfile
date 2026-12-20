# ---------------------------------------------------------------------------
# Transformer Text Processing API - Docker image
# ---------------------------------------------------------------------------
# Official, small Python 3.11 base image.
FROM python:3.11-slim

# PYTHONDONTWRITEBYTECODE: do not create .pyc files inside the container.
# PYTHONUNBUFFERED: print logs immediately (useful for `docker logs`).
# HF_HOME: where Hugging Face stores the downloaded model files.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/hf_cache

WORKDIR /app

# Create a normal (non-root) user to run the application.
RUN useradd --create-home --uid 1000 appuser

# Copy only the requirements first. Docker caches this layer, so the slow
# dependency installation is skipped when only the application code changes.
COPY requirements.txt .

# The extra index provides the CPU-only build of PyTorch. It is much smaller
# than the default build, which bundles GPU (CUDA) libraries we do not need.
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

# Copy the application code (tests, venv and .git are excluded by .dockerignore).
COPY app ./app

# Create the model cache folder and give the non-root user ownership.
RUN mkdir -p /app/hf_cache && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# Docker checks this every 30s. The long start period gives the model time to
# download on the first start. (curl is not installed in slim images, so we
# use Python's built-in urllib instead.)
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
