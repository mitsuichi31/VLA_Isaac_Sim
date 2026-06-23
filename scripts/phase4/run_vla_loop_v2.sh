#!/bin/bash
# Phase 4 v2: SmolVLA × Franka 直接関節制御ループ
#
# 起動順序:
#   ターミナル1: bash scripts/phase4/run_smolvla_server.sh smolvla_server_franka.py
#   ターミナル2: bash scripts/phase4/run_vla_loop_v2.sh

ISAAC_IMAGE="nvcr.io/nvidia/isaac-sim:5.1.0"
WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
ISAAC_CACHE="${WORKSPACE}/isaac_sim"

echo "=== SmolVLA × Franka VLA ループ v2 (直接関節制御) ==="
echo "ワークスペース: $WORKSPACE"
echo ""
echo "【注意】先に別ターミナルで以下を実行してください:"
echo "  bash scripts/phase4/run_smolvla_server.sh smolvla_server_franka.py"
echo ""

xhost +local:docker 2>/dev/null || true

mkdir -p "${WORKSPACE}/assets/phase4/obs"
mkdir -p "${WORKSPACE}/assets/phase4/action"
mkdir -p "${WORKSPACE}/assets/phase4/flags"
chmod -R 777 "${WORKSPACE}/assets/phase4" 2>/dev/null || true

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
  -v "${WORKSPACE}/config":/workspace/config \
  -v "${WORKSPACE}/assets":/workspace/assets \
  --entrypoint /bin/bash \
  "${ISAAC_IMAGE}" \
  -c "cd /isaac-sim && source setup_python_env.sh && \
      ./kit/kit ./apps/isaacsim.exp.full.kit \
      --exec /workspace/scripts/phase4/isaac_vla_loop_v2.py \
      --allow-root \
      --/app/extensions/registryEnabled=false \
      --/persistent/exts/omni.kit.registry.nucleus/registries/0/url=''"
