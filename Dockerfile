# Build stage: resolve dependencies and compile the native scorer.
FROM python:3.12-slim AS build

# Build-only stage on a pinned base image, so distro package versions are not pinned here.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY pyproject.toml ./
RUN python -c "import tomllib; d = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; open('/tmp/requirements.txt', 'w').write(chr(10).join(d))" \
    && pip install --no-cache-dir --prefix=/install -r /tmp/requirements.txt

COPY native ./native
RUN mkdir -p build && gcc -O3 -shared -fPIC -o build/libfastscore.so native/fastscore.c

# Runtime stage: no compiler, non-root user, index on a volume.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    INDEX_PATH=/data/index.json

COPY --from=build /install /usr/local
WORKDIR /srv
COPY --from=build /src/build/libfastscore.so ./build/libfastscore.so
COPY app ./app
COPY static ./static
COPY data/docs ./data/docs

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data \
    && chown appuser /data
USER 10001

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD ["python", "-c", "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"]
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
