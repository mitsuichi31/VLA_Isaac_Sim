#!/bin/bash
# SmolVLA Franka ファインチューニング
# isaac_collect_demos.py で収集したデータで再訓練する

set -e

SMOLVLA_IMAGE="smolvla:latest"
WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
HF_CACHE="${HOME}/.cache/huggingface"

echo "=== SmolVLA Franka ファインチューニング ==="
echo "ワークスペース: $WORKSPACE"
echo "訓練データ: ${WORKSPACE}/assets/isaac_demos/"
echo "ベースモデル: assets/smolvla_finetune/final (SO-101 ファインチューニング済み)"
echo "出力先: ${WORKSPACE}/assets/smolvla_franka/"
echo ""

mkdir -p "${HF_CACHE}"
mkdir -p "${WORKSPACE}/assets/smolvla_franka"

docker run --rm -it \
  --gpus all \
  --network host \
  --ipc host \
  --shm-size=8g \
  -e HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface \
  -v "${HF_CACHE}":/root/.cache/huggingface \
  -v "${WORKSPACE}/scripts":/workspace/scripts \
  -v "${WORKSPACE}/assets":/workspace/assets \
  "${SMOLVLA_IMAGE}" \
  python /workspace/scripts/phase4/train_smolvla_franka.py
