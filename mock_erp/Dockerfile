# mock-erp image: slim Python, no OCR / document dependencies.
# Layer order: dependencies (change rarely) before application code (changes often).
FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser
WORKDIR /app

COPY requirements.txt .
# Slow or unreliable internet: wait up to 5 minutes on a stalled download, retry 10 times, and keep
# finished downloads in a BuildKit cache that lives OUTSIDE the image, so a re-run continues where it
# stopped instead of downloading everything again. (The cache never ends up in the image.)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries 10 -r requirements.txt

COPY app/ ./app/

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# Credentials (POSTGRES_USER / POSTGRES_PASSWORD) come from the environment at run time.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
