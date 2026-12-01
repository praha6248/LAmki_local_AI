FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    QT_X11_NO_MITSHM=1 \
    HOME=/tmp

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libfontconfig1 \
        libdbus-1-3 \
        libxkbcommon-x11-0 \
        libxcb-cursor0 \
        libxcb-icccm4 \
        libxcb-image0 \
        libxcb-keysyms1 \
        libxcb-randr0 \
        libxcb-render-util0 \
        libxcb-shape0 \
        libxcb-xinerama0 \
        libxcb-xkb1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# uv installs from pyproject.toml + uv.lock (reproducible, no requirements.txt)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# dependency layer only: rebuilt when the lock changes, not on every code edit
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --extra cpu

COPY ev_pipeline ./ev_pipeline

ENV PATH="/app/.venv/bin:$PATH"
USER 1000:1000

ENTRYPOINT ["python", "-m", "ev_pipeline"]
CMD ["--help"]
