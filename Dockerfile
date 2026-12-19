# Campaign targeting: simulator app + scoring API image
# Build:  docker build -t criteo-uplift .
# Run:    docker compose up        (app on :8501, API on :8000)
FROM python:3.13-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY app/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt fastapi uvicorn

COPY configs/ configs/
COPY src/ src/
COPY app/ app/
# The committed demo bundle (models + binned test results + sample users); no raw data in the image
COPY demo/ demo/

ENV PYTHONUNBUFFERED=1
EXPOSE 8501 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
