#!/bin/bash
# Isaac Sim コンテナで Phase 3 カメラキャプチャスクリプトを実行する
# 出力画像: assets/phase3_capture/{cam_top,cam_front,cam_wrist}.npy (.png)

SCRIPT=${1:-capture_scene.py}
ISAAC_IMAGE="nvcr.io/nvidia/isaac-sim:5.1.0"
WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
ISAAC_CACHE="${WORKSPACE}/isaac_sim"

echo "実行スクリプト: $SCRIPT"
echo "ワークスペース: $WORKSPACE"

xhost +local:docker 2>/dev/null || true

mkdir -p "${WORKSPACE}/assets/phase3_capture"
chmod 777 "${WORKSPACE}/assets/phase3_capture"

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
      --exec /workspace/scripts/phase3/${SCRIPT} \
      --allow-root"
