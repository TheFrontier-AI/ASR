FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY asr_app ./asr_app
RUN pip install --no-cache-dir .
ENV ASR_HOST=0.0.0.0 ASR_PORT=8200 ASR_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 8200
CMD ["asr", "serve"]
