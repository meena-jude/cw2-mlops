# Containerised serving image for the aiops-ew early-warning model.
# Same inference server (azmlinfsrv), same score.py and same library pins as the
# Azure managed endpoint, so a model that passes here behaves the same in the cloud.
# The model is NOT baked in: mount any registered version read-only at /model.
#
#   docker build -t aiops-ew-serve .
#   docker run --rm -p 5001:5001 -v "$PWD/model:/model:ro" -e MODEL_VERSION=2 aiops-ew-serve
FROM python:3.12.16-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    AZUREML_MODEL_DIR=/model \
    MODEL_NAME=aiops-ew \
    MODEL_VERSION=local \
    WORKER_TIMEOUT=60

WORKDIR /app

# Dependencies first, so code changes reuse the cached pip layer.
COPY docker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY endpoints/code/ ./code/

# Non-root user; gunicorn keeps its control socket in $HOME/.gunicorn.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin app
USER 10001:10001

EXPOSE 5001
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5001/', timeout=4)"]

CMD ["azmlinfsrv", "--entry_script", "code/score.py", "--model_dir", "/model", "--port", "5001"]
