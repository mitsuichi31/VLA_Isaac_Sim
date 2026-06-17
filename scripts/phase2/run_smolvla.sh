#!/bin/bash
# SmolVLAコンテナでPhase2スクリプトを実行する

SCRIPT=${1:-test_smolvla.py}
SMOLVLA_IMAGE="smolvla:latest"
WORKSPACE="$(cd "$(dirname "$0")/../.." && pwd)"
HF_CACHE="${HOME}/.cache/huggingface"

echo "実行スクリプト: $SCRIPT"
echo "ワークスペース: $WORKSPACE"
echo "HuggingFaceキャッシュ: $HF_CACHE"

# キャッシュディレクトリを作成しておく
mkdir -p "${HF_CACHE}"

docker run --rm -it \
  --gpus all \
  --network host \
  --ipc host \
  -e HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface \
  -v "${HF_CACHE}":/root/.cache/huggingface \
  -v "${WORKSPACE}/scripts":/workspace/scripts \
  -v "${WORKSPACE}/assets":/workspace/assets \
  "${SMOLVLA_IMAGE}" \
  python /workspace/scripts/phase2/${SCRIPT}
