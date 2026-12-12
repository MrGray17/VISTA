FROM python:3.12.10-slim
WORKDIR /srv
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
RUN pip install --no-cache-dir safetensors==0.5.3
COPY ml /opt/vista-ml
RUN pip install --no-cache-dir --no-deps /opt/vista-ml
COPY backend/app ./app
COPY backend/migrations ./migrations
COPY backend/alembic.ini ./
RUN mkdir -p /data/videos /data/clips /models && chown -R 10001:10001 /data /models /srv
USER 10001
CMD ["python", "-m", "app.worker"]
