# Python backend (CLI). Official OpenVINO runtime image (Ubuntu 24.04) that ships the user-space
# Intel iGPU (Level Zero / OpenCL) and NPU drivers, so models run on GPU and NPU like on the host.
# The first layers are identical to Dockerfile.evd, so both images share them.
FROM openvino/ubuntu24_runtime:2026.0.0

USER root
# Use the OpenVINO wheel pinned in pyproject.toml / uv.lock (2026.5) instead of
# the image's own 2026.0 Python package, which PYTHONPATH and LD_LIBRARY_PATH point to.
ENV PYTHONPATH=/app \
    LD_LIBRARY_PATH= \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Newer Intel GPU compute runtime from Intel's Ubuntu graphics PPA (kobuk-team/intel-graphics,
# key in docker/): the image's 24.48 runs YOLO on the Meteor Lake iGPU about 1.5x slower.
# The image's NPU driver stays; it works with the newer Level Zero loader (libze1).
# Plus the system libraries for OpenCV.
COPY docker/intel-graphics-ppa.asc /etc/apt/keyrings/intel-graphics-ppa.asc
RUN printf 'Types: deb\nURIs: https://ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu/\nSuites: noble\nComponents: main\nSigned-By: /etc/apt/keyrings/intel-graphics-ppa.asc\n' \
        > /etc/apt/sources.list.d/intel-graphics.sources \
    && apt-get update \
    && apt-get purge -y level-zero intel-level-zero-gpu intel-opencl-icd intel-igc-core-2 intel-igc-opencl-2 \
    && apt-get install -y --no-install-recommends libze1 libze-intel-gpu1 intel-opencl-icd libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# uv installs from pyproject.toml + uv.lock (reproducible, no requirements.txt). The `cpu` extra
# pins torch and torchvision to the same CPU index: no ~8 GB of CUDA libraries, and no
# mismatched builds ("torchvision::nms does not exist").
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# dependency layer only: rebuilt when the lock changes, not on every code edit
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --extra cpu --no-cache
ENV PATH="/app/.venv/bin:$PATH"

COPY ev_pipeline ./ev_pipeline

ENV HOME=/tmp
USER 1000:1000

ENTRYPOINT ["python", "-m", "ev_pipeline"]
CMD ["--help"]
