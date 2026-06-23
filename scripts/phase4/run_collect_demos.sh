#!/bin/bash
# Phase 4: Isaac Sim デモ収集
# Franka pick-place の軌跡を録画して SmolVLA の訓練データを作る

ISAAC_IMAGE="nvcr.io/nvidia/isaac-sim:5.1.0"
WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
ISAAC_CACHE="${WORKSPACE}/isaac_sim"

echo "=== Isaac Sim デモ収集 ==="
echo "ワークスペース: $WORKSPACE"
echo "出力先: ${WORKSPACE}/assets/isaac_demos/"
echo "エピソード数: 50"
echo ""

xhost +local:docker 2>/dev/null || true

mkdir -p "${WORKSPACE}/assets/isaac_demos"
chmod -R 777 "${WORKSPACE}/assets/isaac_demos" 2>/dev/null || true
mkdir -p "${ISAAC_CACHE}/cache/main"
mkdir -p "${ISAAC_CACHE}/cache/computecache"
mkdir -p "${ISAAC_CACHE}/logs"
mkdir -p "${ISAAC_CACHE}/config"
mkdir -p "${ISAAC_CACHE}/data"

docker run --rm -it \
  --gpus all \
  --privileged \
  --network host \
  --ipc host \
  -e ACCEPT_EULA=Y \
  -e PRIVACY_CONSENT=Y \
  -e DISPLAY="${DISPLAY}" \
  -e QT_X11_NO_MITSHM=1 \
  -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  --device /dev/dri/card1 \
  --device /dev/dri/renderD128 \
  -v "${ISAAC_CACHE}/cache/main:/root/.cache:rw" \
  -v "${ISAAC_CACHE}/cache/computecache:/root/.nv/ComputeCache:rw" \
  -v "${ISAAC_CACHE}/logs:/root/.nvidia-omniverse/logs:rw" \
  -v "${ISAAC_CACHE}/config:/root/.nvidia-omniverse/config:rw" \
  -v "${ISAAC_CACHE}/data:/root/.local/share/ov/data:rw" \
  -v "${WORKSPACE}/scripts":/workspace/scripts \
  -v "${WORKSPACE}/assets":/workspace/assets \
  --entrypoint /bin/bash \
  "${ISAAC_IMAGE}" \
  -c "cd /isaac-sim && source setup_python_env.sh && \
      ./kit/kit ./apps/isaacsim.exp.full.kit \
      --exec /workspace/scripts/phase4/isaac_collect_demos.py \
      --allow-root \
      --/app/extensions/registryEnabled=false \
      --/persistent/exts/omni.kit.registry.nucleus/registries/0/url=''"
