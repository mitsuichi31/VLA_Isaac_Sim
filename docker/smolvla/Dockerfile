FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

RUN pip install --no-cache-dir \
    transformers \
    huggingface_hub \
    lerobot \
    Pillow \
    numpy \
    opencv-python-headless \
    pyzmq \
    msgpack \
    msgpack-numpy \
    accelerate

WORKDIR /workspace

COPY scripts/ /workspace/scripts/
