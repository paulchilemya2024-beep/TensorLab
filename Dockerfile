FROM python:3.12-slim
ARG TORCH_VERSION=2.7.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TENSORLAB_STATE_DIR=/state
WORKDIR /app
RUN python -m pip install --no-cache-dir --index-url ${TORCH_INDEX} torch==${TORCH_VERSION}
COPY pyproject.toml README.md ./
COPY tensorlab ./tensorlab
RUN python -m pip install --no-cache-dir '.[api,kube]' &&     useradd --create-home --uid 10001 tensorlab && mkdir /state && chown -R tensorlab:tensorlab /state
USER tensorlab
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["python","-m","uvicorn","tensorlab.api:create_app","--factory","--host","0.0.0.0","--port","8000","--workers","1"]


