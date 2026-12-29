FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install FFmpeg, OpenCV runtime libs, and build tools needed for insightface Cython extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip cython && \
    pip install -r /app/requirements.txt

COPY config.yaml /app/config.yaml
COPY prompts/ /app/prompts/
COPY src/ /app/src/

ENTRYPOINT ["python", "-m", "src.cli"]
CMD ["--help"]
