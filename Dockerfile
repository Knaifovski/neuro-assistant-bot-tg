# syntax=docker/dockerfile:1

# Deno нужен yt-dlp для решения YouTube JS-челленджей (опционально, но сильно повышает
# надёжность скачивания). Бинарник маленький, копируем из официального образа.
FROM denoland/deno:bin-2.5.0 AS deno

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates tzdata \
       fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY --from=deno /deno /usr/local/bin/deno

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY config.example.yaml ./config.example.yaml

RUN useradd --create-home --uid 1000 bot \
    && mkdir -p /app/data /app/logs /app/tmp_media \
    && chown -R bot:bot /app

USER bot

EXPOSE 8080

CMD ["python", "-m", "src.main"]
