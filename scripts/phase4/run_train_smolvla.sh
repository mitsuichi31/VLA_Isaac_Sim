#!/bin/bash
# SmolVLA ファインチューニング実行スクリプト
# 実行: bash scripts/phase4/run_train_smolvla.sh

set -e

SMOLVLA_IMAGE="smolvla:latest"
WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
HF_CACHE="${HOME}/.cache/huggingface"
OUTPUT_DIR="${WORKSPACE}/assets/smolvla_finetune"

echo "=== SmolVLA ファインチューニング ==="
echo "ワークスペース: ${WORKSPACE}"
echo "出力先: ${OUTPUT_DIR}"
echo "ベースモデル: lerobot/smolvla_base"
echo "データセット: lerobot/svla_so101_pickplace"
echo ""

mkdir -p "${HF_CACHE}"
mkdir -p "${OUTPUT_DIR}"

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
  python /workspace/scripts/phase4/train_smolvla.py
