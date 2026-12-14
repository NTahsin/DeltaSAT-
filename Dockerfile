# syntax=docker/dockerfile:1
# DeltaSAT WebGIS toolkit — server image
# Works on Hugging Face Spaces (Docker) and on any Docker host. See DEPLOY.md.
#
#   docker build -t deltasat .
#   docker run -p 7860:7860 deltasat        → http://localhost:7860/toolkit.html
#
# Build arguments
#   PREFETCH_KINDS  water-index folders baked into the image:
#                   "fused mndwi" (default, ≈ 5.7 GB), "fused" (≈ 3.2 GB),
#                   or "none" (nothing baked; data is downloaded on demand —
#                   then also run with -e DATA_OFFLINE=0)
#   CONTAINER_USER  "user" (default) or "root" (Render, persistent disk)
FROM python:3.12-slim

ARG PREFETCH_KINDS="fused mndwi"
# User the server runs as. "user" (uid 1000) suits Hugging Face; Render sets
# CONTAINER_USER=root so the server can write to its mounted persistent disk.
ARG CONTAINER_USER=user
RUN apt-get update \
 && apt-get install -y --no-install-recommends libexpat1 libstdc++6 \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user I am running a few minutes late; my previous meeting is running over.
    WORK_DIR=/home/user/work \
    HOST=0.0.0.0 \
    PORT=7860 \
    MOCK_MODE=0 \
    DATA_OFFLINE=1 \
    MAX_CONCURRENT_JOBS=1 \
    MAX_QUEUED_JOBS=10 \
    JOB_TTL_HOURS=24

# Hugging Face runs containers as user 1000; this also works elsewhere.
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# Dependencies first, so code changes don't reinstall them.
COPY demo/requirements.txt demo/requirements.txt
RUN pip install -r demo/requirements.txt

COPY --chown=user . .
USER ${CONTAINER_USER}
WORKDIR /home/user/app/demo

# Bake the database into the image: visitors never wait for downloads and
# the running server never calls the GitHub API. An optional build secret
# GITHUB_TOKEN (Hugging Face: Space settings → Secrets; Docker:
# --secret id=GITHUB_TOKEN,env=GITHUB_TOKEN) avoids GitHub's rate limit
# without storing the token in the image.
RUN --mount=type=secret,id=GITHUB_TOKEN,mode=0444,required=false \
    mkdir -p "$WORK_DIR" && \
    if [ -s /run/secrets/GITHUB_TOKEN ]; then \
        export GITHUB_TOKEN="$(cat /run/secrets/GITHUB_TOKEN)"; \
    fi && \
    if [ "$PREFETCH_KINDS" != "none" ]; then \
        python prefetch_data.py --kinds $PREFETCH_KINDS; \
    fi

EXPOSE 7860
# One worker only: jobs are kept in this process's memory.
CMD ["sh", "-c", "uvicorn app:app --host \"$HOST\" --port \"$PORT\" --workers 1"]
