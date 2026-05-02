FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY whisper_server.py .

ENV WHISPER_HOST=0.0.0.0
ENV WHISPER_PORT=8881
ENV WHISPER_MODEL=base
ENV WHISPER_DEVICE=cpu
ENV WHISPER_COMPUTE_TYPE=int8
ENV WHISPER_MAX_CONCURRENT=2

EXPOSE 8881

CMD ["python", "whisper_server.py"]
