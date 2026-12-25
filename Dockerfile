FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VANISTREAM_HOST=0.0.0.0 \
    VANISTREAM_PORT=8000 \
    VANISTREAM_CACHE_DIR=/data/vanistream_cache \
    VANISTREAM_TELEMETRY_FILE=/data/vanistream_cache/telemetry.jsonl

WORKDIR /app

# Create non-root runtime user and writable persistent data directory
RUN groupadd --system app && useradd --system --gid app app \
    && mkdir -p /data/vanistream_cache && chown -R app:app /data

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY vanistream/ ./vanistream/
COPY web/ ./web/
COPY scripts/ ./scripts/

RUN chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["uvicorn", "vanistream.server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
