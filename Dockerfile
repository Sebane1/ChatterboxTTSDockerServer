FROM nvidia/cuda:13.2.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    python3-pip \
    git \
    libsndfile1 \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set python3.12 as default python
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 && \
    rm -f /usr/lib/python3.12/EXTERNALLY-MANAGED

WORKDIR /workspace

# Install torch nightly for Blackwell support
RUN pip install --pre --default-timeout=1000 --no-cache-dir torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/nightly/cu132

# Copy repository
COPY . /workspace

# Install API dependencies
RUN pip install --no-cache-dir fastapi uvicorn python-multipart

# Install chatterbox (Standard install, not editable)
RUN pip install .

EXPOSE 8308

CMD ["python", "api_server.py"]
