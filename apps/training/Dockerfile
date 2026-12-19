FROM python:3.11-slim@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app HOME=/tmp
WORKDIR /app
COPY apps/training/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY apps/__init__.py /app/apps/__init__.py
COPY apps/training /app/apps/training
COPY apps/monitoring /app/apps/monitoring
COPY apps/modeling /app/apps/modeling
RUN useradd --uid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin appuser
USER 10001:10001
CMD ["python", "-m", "apps.training.train"]
