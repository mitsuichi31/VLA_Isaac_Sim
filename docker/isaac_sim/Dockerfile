FROM nvcr.io/nvidia/isaac-sim:5.1.0

# Install additional Python dependencies for our scripts
RUN pip install --no-cache-dir \
    numpy \
    opencv-python-headless \
    Pillow \
    scipy \
    pyzmq \
    msgpack \
    msgpack-numpy

WORKDIR /workspace

COPY scripts/ /workspace/scripts/
COPY config/ /workspace/config/

ENV ACCEPT_EULA=Y
ENV PRIVACY_CONSENT=Y
