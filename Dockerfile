# Official OpenVINO image (Ubuntu 24.04): OpenVINO Runtime + user-space Intel iGPU drivers (also under WSL2)
FROM openvino/ubuntu24_dev:2026.0.0

USER root
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# system libraries for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch + torchvision from the SAME index (mismatched builds fail with "torchvision::nms does not exist")
RUN python3 -m pip install --break-system-packages torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN python3 -m pip install --break-system-packages -r requirements.txt

# X11/Qt libraries and fonts for the desktop app (WSLg on Windows / X11 on Linux)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsm6 libxext6 libxrender1 libfontconfig1 fonts-dejavu-core libdbus-1-3 libegl1 libx11-xcb1 \
        libxkbcommon0 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
        libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxcb-util1 \
        libxcb-shm0 libxcb-sync1 libxcb-xfixes0 \
    && rm -rf /var/lib/apt/lists/*
ENV QT_X11_NO_MITSHM=1

COPY src ./src
COPY scripts ./scripts

# models, videos and outputs are mounted as volumes (docker-compose.yml)
CMD ["python3", "-m", "src.evd.app"]
