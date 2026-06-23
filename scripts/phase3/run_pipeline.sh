#!/bin/bash
# SmolVLA コンテナで Phase 3 パイプラインテストを実行する
# 事前に run_capture.sh でカメラ画像を取得しておくこと

SCRIPT=${1:-test_pipeline.py}
SMOLVLA_IMAGE="smolvla:latest"
WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
HF_CACHE="${HOME}/.cache/huggingface"

echo "実行スクリプト: $SCRIPT"
echo "ワークスペース: $WORKSPACE"
echo "キャプチャ画像: ${WORKSPACE}/assets/phase3_capture/"

mkdir -p "${HF_CACHE}"

docker run --rm -i \
  --gpus all \
  --network host \
  --ipc host \
  -e HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface \
  -v "${HF_CACHE}":/root/.cache/huggingface \
  -v "${WORKSPACE}/scripts":/workspace/scripts \
  -v "${WORKSPACE}/assets":/workspace/assets \
  "${SMOLVLA_IMAGE}" \
  python /workspace/scripts/phase3/${SCRIPT}
