FROM python:3.12.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY migrations ./migrations
COPY alembic.ini ./
RUN mkdir -p /data/videos /data/clips && chown -R 10001:10001 /data /srv
USER 10001
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
