# Official OpenVINO image (Ubuntu 24.04): user-space Intel iGPU drivers (also under WSL2)
FROM openvino/ubuntu24_dev:2026.0.0

USER root
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    QT_X11_NO_MITSHM=1

# OpenCV + X11/Qt libraries and fonts for the desktop app (WSLg on Windows / X11 on Linux)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libfontconfig1 fonts-dejavu-core libdbus-1-3 libegl1 \
        libx11-xcb1 libxkbcommon0 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
        libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxcb-util1 \
        libxcb-shm0 libxcb-sync1 libxcb-xfixes0 \
    && rm -rf /var/lib/apt/lists/*

# uv: same dependencies as on Windows (pyproject.toml + uv.lock), environment in /opt/venv
RUN python3 -m pip install --break-system-packages --no-cache-dir uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_PYTHON=python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app
COPY pyproject.toml uv.lock* ./
RUN if [ -f uv.lock ]; then uv sync --locked --no-dev; else uv sync --no-dev; fi && uv cache clean

COPY src ./src
COPY tools ./tools
COPY configs ./configs
COPY run.py ./

# models, videos and outputs are mounted as volumes (docker-compose.yml)
CMD ["python", "-m", "src.evd.app"]
