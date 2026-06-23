"""
SmolVLA ファインチューニング (lerobot/svla_so101_pickplace)

訓練データ:
  lerobot/svla_so101_pickplace
  - 50エピソード / 11939フレーム / 30fps
  - カメラ: observation.images.up, observation.images.side
  - タスク: "pink lego brick into the transparent box"
  - アクション: SO-101 関節角 6軸 (度数, chunk_size=50)

実行:
  bash scripts/phase4/run_train_smolvla.sh

出力:
  /workspace/assets/smolvla_finetune/  (チェックポイント)
"""

import logging
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── 設定 ─────────────────────────────────────────────────────────────────

DATASET_REPO_ID  = "lerobot/svla_so101_pickplace"
PRETRAINED_MODEL = "lerobot/smolvla_base"
OUTPUT_DIR       = Path("/workspace/assets/smolvla_finetune")

# データセットのカメラキー → smolvla_base のカメラキー
RENAME_MAP = {
    "observation.images.up":   "observation.images.camera1",
    "observation.images.side": "observation.images.camera2",
}

BATCH_SIZE   = 4       # RTX 5070 Ti 15GB 向け
STEPS        = 5000    # 50ep × ~240frame = 12000frame → 5000stepで約1.7エポック
LR           = 1e-4
WEIGHT_DECAY = 1e-10
GRAD_CLIP    = 10.0
LOG_FREQ     = 50
SAVE_FREQ    = 500
NUM_WORKERS  = 2
WARMUP_STEPS = 300


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"デバイス: {device}")
    if device.type == "cuda":
        log.info(f"GPU: {torch.cuda.get_device_name(0)}")
        log.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory // 1024**3} GB")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── データセット ──
    log.info(f"データセットロード中: {DATASET_REPO_ID}")
    step_s = 1.0 / 30
    delta_timestamps = {
        "observation.state":       [0.0],
        "observation.images.up":   [0.0],
        "observation.images.side": [0.0],
        "action": [step_s * (i + 1) for i in range(50)],  # chunk_size=50
    }
    ds = LeRobotDataset(
        repo_id=DATASET_REPO_ID,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )
    log.info(f"エピソード数: {ds.num_episodes}, フレーム数: {len(ds)}")

    dataloader = torch.utils.data.DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # ── モデル ──
    log.info(f"ベースモデルロード中: {PRETRAINED_MODEL}")
    policy = SmolVLAPolicy.from_pretrained(PRETRAINED_MODEL)
    policy = policy.to(device).train()

    # 訓練対象パラメータ数の確認
    total_p  = sum(p.numel() for p in policy.parameters()) / 1e6
    train_p  = sum(p.numel() for p in policy.parameters() if p.requires_grad) / 1e6
    log.info(f"総パラメータ: {total_p:.0f}M / 訓練対象: {train_p:.0f}M")

    # ── 前処理パイプライン (rename + normalize + tokenize) ──
    policy.config.device = device.type
    preprocessor, _ = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=PRETRAINED_MODEL,
        preprocessor_overrides={
            "device_processor": {"device": device.type},
            "rename_observations_processor": {"rename_map": RENAME_MAP},
            "normalizer_processor": {
                "stats": ds.meta.stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
        },
    )

    # ── オプティマイザ ──
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95), eps=1e-8)

    def get_lr(step: int) -> float:
        if step <= WARMUP_STEPS:
            return LR * step / WARMUP_STEPS
        # cosine decay
        progress = (step - WARMUP_STEPS) / max(1, STEPS - WARMUP_STEPS)
        return 2.5e-6 + 0.5 * (LR - 2.5e-6) * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

    # ── 訓練ループ ──
    log.info(f"訓練開始: {STEPS} ステップ, バッチサイズ {BATCH_SIZE}")
    log.info(f"ウォームアップ: {WARMUP_STEPS}ステップ, ログ頻度: {LOG_FREQ}ステップ")

    data_iter = iter(dataloader)
    loss_acc = 0.0
    t_start = time.time()

    for step in range(1, STEPS + 1):
        # 学習率スケジュール
        lr_now = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # バッチ取得
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        # 前処理 (rename + normalize + tokenize + device)
        batch = preprocessor(batch)

        # 前向き + 損失
        optimizer.zero_grad()
        loss, info = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
        optimizer.step()

        loss_acc += loss.item()

        if step % LOG_FREQ == 0:
            avg_loss = loss_acc / LOG_FREQ
            elapsed  = time.time() - t_start
            log.info(
                f"step {step:5d}/{STEPS}  loss={avg_loss:.4f}  "
                f"lr={lr_now:.2e}  elapsed={elapsed:.0f}s"
            )
            loss_acc = 0.0

        if step % SAVE_FREQ == 0:
            ckpt = OUTPUT_DIR / f"step_{step:06d}"
            policy.save_pretrained(str(ckpt))
            log.info(f"チェックポイント保存: {ckpt}")

    # 最終チェックポイント
    final = OUTPUT_DIR / "final"
    policy.save_pretrained(str(final))
    log.info(f"訓練完了。最終モデル: {final}")
    log.info(f"総時間: {(time.time()-t_start)/60:.1f} 分")


if __name__ == "__main__":
    main()
