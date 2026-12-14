# streamlit-ui image: slim Python with Streamlit, an HTTP client and a PostgreSQL driver.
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

COPY .streamlit/ ./.streamlit/
COPY app.py ./
COPY ui/ ./ui/
COPY views/ ./views/

USER appuser
EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

# Binds 0.0.0.0 (also set in .streamlit/config.toml) so the host can reach it on port 8501.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
