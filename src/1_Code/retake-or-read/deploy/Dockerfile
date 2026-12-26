# Retake or Read: the web service (API and browser client) in one image.
#
#   docker build -f deploy/Dockerfile -t retake-or-read .                      # handcrafted-feature bundle
#   docker build -f deploy/Dockerfile --build-arg WITH_DEEP=1 -t retake-or-read .   # CNN bundle (adds PyTorch, CPU only)
#
# The model bundle is not baked in. Mount the frozen bundle read-only at /bundle.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

ARG WITH_DEEP=0
RUN if [ "$WITH_DEEP" = "1" ]; then \
      pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu; \
    fi \
 && pip install .

# An unprivileged account. The spool is the only place the service writes to (SDD 6.3).
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin rr \
 && mkdir -p /bundle /run/rr-spool \
 && chown rr:rr /run/rr-spool \
 && chmod 700 /run/rr-spool
USER rr

ENV RR_BUNDLE_DIR=/bundle \
    RR_SPOOL_DIR=/run/rr-spool

EXPOSE 8000

# Healthy only when the model is loaded, verified and warmed up.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status == 200 else 1)"]

# One process: the bounded queue and the single inference worker live in it (SDD 7.1).
CMD ["rr", "serve", "--host", "0.0.0.0", "--port", "8000"]
