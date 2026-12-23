FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHROMA_PERSIST_DIRECTORY=/app/chroma_db

WORKDIR /app

RUN addgroup --system vira && adduser --system --ingroup vira vira

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY alembic.ini /app/alembic.ini
COPY alembic /app/alembic
COPY app.py /app/app.py
COPY data /app/data
COPY scripts /app/scripts
COPY src /app/src

RUN mkdir -p /app/logs /app/chroma_db /app/backups \
    && chown -R vira:vira /app

USER vira

EXPOSE 8000 8501

STOPSIGNAL SIGTERM

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3)"

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
