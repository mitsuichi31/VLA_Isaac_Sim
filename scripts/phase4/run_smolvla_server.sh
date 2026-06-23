#!/bin/bash
# Phase 4: SmolVLA 推論サーバーを起動する
# Isaac Sim より先に起動しておくこと（Isaac Sim の起動を待って自動開始）

SCRIPT=${1:-smolvla_server.py}
SMOLVLA_IMAGE="smolvla:latest"
WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
HF_CACHE="${HOME}/.cache/huggingface"

echo "=== Phase 4: SmolVLA 推論サーバー ==="
echo "実行スクリプト: $SCRIPT"
echo "ワークスペース: $WORKSPACE"
echo ""

mkdir -p "${HF_CACHE}"
mkdir -p "${WORKSPACE}/assets/phase4/obs"
mkdir -p "${WORKSPACE}/assets/phase4/action"
mkdir -p "${WORKSPACE}/assets/phase4/flags"
chmod -R 777 "${WORKSPACE}/assets/phase4" 2>/dev/null || true

docker run --rm -i \
  --gpus all \
  --network host \
  --ipc host \
  -e HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface \
  -v "${HF_CACHE}":/root/.cache/huggingface \
  -v "${WORKSPACE}/scripts":/workspace/scripts \
  -v "${WORKSPACE}/assets":/workspace/assets \
  "${SMOLVLA_IMAGE}" \
  python /workspace/scripts/phase4/${SCRIPT}
