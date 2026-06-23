FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

# evdev等のビルドに必要
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    linux-headers-generic \
 && rm -rf /var/lib/apt/lists/*

# lerobot を先にインストールして huggingface-hub 等の互換バージョンを確定させる
RUN pip install --no-cache-dir lerobot

# lerobot が引き込んだ huggingface-hub (0.35.x) と互換性のある transformers を追加
# SmolVLA policy は transformers が必須だが lerobot の依存に含まれていない
RUN pip install --no-cache-dir "transformers>=4.45.0,<4.51.0"

RUN pip install --no-cache-dir \
    einops \
    timm \
    accelerate \
    num2words \
    Pillow \
    opencv-python-headless \
    pyzmq \
    msgpack \
    msgpack-numpy \
    ikpy

WORKDIR /workspace
