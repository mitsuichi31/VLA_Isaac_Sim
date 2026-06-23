"""
SmolVLA ファインチューニング — Franka 直接関節制御

isaac_collect_demos.py で収集した Isaac Sim デモデータを使い、
SmolVLA に Franka 9DOF 関節値を直接予測させる。

入力データ: /workspace/assets/isaac_demos/episode_XXXXXX.npz
  top:     (T, 256, 256, 3) uint8
  front:   (T, 256, 256, 3) uint8
  states:  (T, 9) float32  Franka 関節値 [rad]
  actions: (T, 9) float32  目標関節値 [rad]

実行: bash scripts/phase4/run_train_smolvla_franka.sh
出力: /workspace/assets/smolvla_franka/
"""
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.data
from torch.optim import AdamW

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── 設定 ─────────────────────────────────────────────────────────────

DEMOS_DIR        = Path("/workspace/assets/isaac_demos")
PRETRAINED_MODEL = "/workspace/assets/smolvla_finetune/final"  # SO-101 fine-tune 済みから継続
OUTPUT_DIR       = Path("/workspace/assets/smolvla_franka")

CHUNK_SIZE   = 50
BATCH_SIZE   = 4
STEPS        = 5000
LR           = 5e-5    # SO-101 モデルから継続なので低め
WEIGHT_DECAY = 1e-10
GRAD_CLIP    = 10.0
LOG_FREQ     = 50
SAVE_FREQ    = 500
NUM_WORKERS  = 2
WARMUP_STEPS = 200
IMG_SIZE     = 256

TASK = "pick up the blue block and place it in the yellow tray"


# ── データセット ──────────────────────────────────────────────────────

class FrankaDemo(torch.utils.data.Dataset):
    """Isaac Sim デモ NPZ から (obs, action_chunk) を返す Dataset"""

    def __init__(self, demos_dir: Path, chunk_size: int = CHUNK_SIZE,
                 stats: dict | None = None):
        self.chunk_size = chunk_size
        self.stats = stats
        self.samples = []  # (npz_path, start_t)

        for ep_path in sorted(demos_dir.glob("episode_*.npz")):
            d = np.load(ep_path)
            T = d["states"].shape[0]
            if T > chunk_size:
                for t in range(T - chunk_size):
                    self.samples.append((ep_path, t))

        log.info(f"データセット: {len(self.samples)} サンプル ({len(set(s[0] for s in self.samples))} エピソード)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ep_path, t = self.samples[idx]
        d = np.load(ep_path)

        # 画像: (H, W, 3) uint8 → (3, H, W) float [0,1]
        top   = torch.from_numpy(d["top"][t]).permute(2, 0, 1).float() / 255.0
        front = torch.from_numpy(d["front"][t]).permute(2, 0, 1).float() / 255.0

        state = torch.from_numpy(d["states"][t]).float()
        # アクションチャンク: t+1 〜 t+chunk_size (次ステップから)
        actions = torch.from_numpy(
            d["actions"][t : t + self.chunk_size]
        ).float()

        # 正規化
        if self.stats is not None:
            state = self._norm(state, "observation.state")
            actions = self._norm(actions, "action")

        return {
            "observation.images.camera1": top,
            "observation.images.camera2": front,
            "observation.state": state,
            "action": actions,
            "task": TASK,
        }

    def _norm(self, x, key):
        mean = torch.tensor(self.stats[key]["mean"])
        std  = torch.tensor(self.stats[key]["std"])
        return (x - mean) / std


# ── 前処理ユーティリティ ──────────────────────────────────────────────

def preprocess_batch(batch, device):
    """バッチをモデル入力形式へ変換 (tokenize + device)"""
    from lerobot.policies.smolvla.modeling_smolvla import (
        OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, ACTION
    )
    from transformers import AutoTokenizer

    # トークナイズ (初回のみモジュールキャッシュ)
    if not hasattr(preprocess_batch, "_tok"):
        preprocess_batch._tok = AutoTokenizer.from_pretrained(
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        )
    tok = preprocess_batch._tok
    tasks = batch["task"] if isinstance(batch["task"], list) else [batch["task"]] * len(batch["observation.state"])
    tasks = [t + "\n" for t in tasks]
    enc = tok(tasks, return_tensors="pt", padding="max_length",
               max_length=48, truncation=True)

    result = {
        OBS_STATE:                   batch["observation.state"].to(device),
        "observation.images.camera1": batch["observation.images.camera1"].to(device),
        "observation.images.camera2": batch["observation.images.camera2"].to(device),
        ACTION:                      batch["action"].to(device),
        OBS_LANGUAGE_TOKENS:         enc["input_ids"].to(device),
        OBS_LANGUAGE_ATTENTION_MASK: enc["attention_mask"].bool().to(device),
    }
    return result


# ── 訓練 ─────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"デバイス: {device}")
    if device.type == "cuda":
        log.info(f"GPU: {torch.cuda.get_device_name(0)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 統計ロード
    stats_path = DEMOS_DIR / "stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"stats.json が見つかりません: {stats_path}\n"
                                "先に isaac_collect_demos.py を実行してください。")
    with open(stats_path) as f:
        stats = json.load(f)
    log.info(f"正規化統計ロード: {stats_path}")

    # データセット
    ds = FrankaDemo(DEMOS_DIR, chunk_size=CHUNK_SIZE, stats=stats)
    if len(ds) == 0:
        raise RuntimeError(f"データが見つかりません: {DEMOS_DIR}")

    loader = torch.utils.data.DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # モデル: SO-101 ファインチューニング済みから継続
    log.info(f"ベースモデルロード: {PRETRAINED_MODEL}")
    policy = SmolVLAPolicy.from_pretrained(PRETRAINED_MODEL)

    # 特徴量を Franka 9DOF に更新
    from lerobot.policies.smolvla.configuration_smolvla import PolicyFeature, FeatureType
    policy.config.input_features["observation.state"] = PolicyFeature(
        type=FeatureType.STATE, shape=(9,))
    policy.config.output_features["action"] = PolicyFeature(
        type=FeatureType.ACTION, shape=(9,))
    # camera3 は使用しない
    policy.config.input_features.pop("observation.images.camera3", None)

    policy = policy.to(device).train()
    total_p = sum(p.numel() for p in policy.parameters()) / 1e6
    train_p = sum(p.numel() for p in policy.parameters() if p.requires_grad) / 1e6
    log.info(f"パラメータ: {total_p:.0f}M 全体 / {train_p:.0f}M 訓練対象")

    policy.config.device = device.type

    # オプティマイザ
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=LR, weight_decay=WEIGHT_DECAY,
                      betas=(0.9, 0.95), eps=1e-8)

    def get_lr(step):
        if step <= WARMUP_STEPS:
            return LR * step / WARMUP_STEPS
        progress = (step - WARMUP_STEPS) / max(1, STEPS - WARMUP_STEPS)
        return 2.5e-6 + 0.5 * (LR - 2.5e-6) * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

    log.info(f"訓練開始: {STEPS} ステップ / バッチ {BATCH_SIZE}")
    data_iter = iter(loader)
    loss_acc = 0.0
    t_start = time.time()

    for step in range(1, STEPS + 1):
        lr_now = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        batch = preprocess_batch(batch, device)

        optimizer.zero_grad()
        loss, _ = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
        optimizer.step()

        loss_acc += loss.item()

        if step % LOG_FREQ == 0:
            avg_loss = loss_acc / LOG_FREQ
            elapsed = time.time() - t_start
            log.info(f"step {step:5d}/{STEPS}  loss={avg_loss:.4f}  lr={lr_now:.2e}  {elapsed:.0f}s")
            loss_acc = 0.0

        if step % SAVE_FREQ == 0:
            ckpt = OUTPUT_DIR / f"step_{step:06d}"
            policy.save_pretrained(str(ckpt))
            log.info(f"チェックポイント: {ckpt}")

    final = OUTPUT_DIR / "final"
    policy.save_pretrained(str(final))
    # stats.json もコピー (推論サーバーが参照)
    import shutil
    shutil.copy(stats_path, OUTPUT_DIR / "stats.json")
    log.info(f"訓練完了: {final}  ({(time.time()-t_start)/60:.1f}分)")


if __name__ == "__main__":
    main()
