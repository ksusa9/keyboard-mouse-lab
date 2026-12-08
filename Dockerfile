
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_NUM_INTRAOP_THREADS=2 \
    TF_NUM_INTEROP_THREADS=2

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install --no-cache-dir -r requirements.txt

COPY app_devices.py model.keras classes.json ./

COPY templates/devices_index.html ./templates/devices_index.html

USER 10001:10001

EXPOSE 8000

CMD ["sh", "-c", "exec uvicorn app_devices:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
