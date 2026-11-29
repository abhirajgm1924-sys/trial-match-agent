# Web demo: FastAPI + live ClinicalTrials.gov search (needs no benchmark data files).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

COPY trialmatch ./trialmatch

# Run as a normal user; the app writes its caches to /app/data.
RUN useradd --create-home app && mkdir -p /app/data && chown -R app /app/data
USER app

EXPOSE 8000
CMD ["uvicorn", "trialmatch.api:app", "--host", "0.0.0.0", "--port", "8000"]
