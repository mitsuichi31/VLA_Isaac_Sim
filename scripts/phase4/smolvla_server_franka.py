"""
Phase 4 v2: SmolVLA 推論サーバー — Franka 直接関節制御版

FK/IK 変換なし。SmolVLA が Franka 関節値 (9D, rad) を直接予測する。

IPC プロトコル:
  obs/cam_top.npy      → Isaac Sim が書き出す俯瞰画像
  obs/cam_front.npy    → Isaac Sim が書き出す前面画像
  obs/joint_state.npy  → Franka 関節値 (9D, rad)
  flags/obs_ready      → Isaac Sim が立てる

  action/joint_cmd.npy → SmolVLA が予測した次の Franka 関節値 (9D, rad)
  flags/action_ready   → SmolVLA が立てる

実行: bash scripts/phase4/run_vla_loop_v2.sh と組み合わせて使用
"""
import json
import os
import sys
import time

import numpy as np
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, OBS_STATE

BASE_DIR   = "/workspace/assets/phase4"
OBS_DIR    = os.path.join(BASE_DIR, "obs")
ACTION_DIR = os.path.join(BASE_DIR, "action")
FLAG_OBS   = os.path.join(BASE_DIR, "flags/obs_ready")
FLAG_ACT   = os.path.join(BASE_DIR, "flags/action_ready")

MODEL_DIR  = "/workspace/assets/smolvla_franka/final"
STATS_FILE = "/workspace/assets/smolvla_franka/stats.json"

TASK          = "pick up the blue block and place it in the yellow tray"
POLL_INTERVAL = 0.05
MAX_STEPS     = 300


def load_img(path: str) -> torch.Tensor:
    arr = np.load(path)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def build_preprocess(model, stats: dict, device):
    """簡易前処理パイプライン (SmolVLA の make_smolvla_pre_post_processors を使用)"""
    dataset_stats = {
        "observation.state": {
            "mean": torch.tensor(stats["observation.state"]["mean"]),
            "std":  torch.tensor(stats["observation.state"]["std"]),
        },
        "action": {
            "mean": torch.tensor(stats["action"]["mean"]),
            "std":  torch.tensor(stats["action"]["std"]),
        },
    }
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    preprocess, _ = make_smolvla_pre_post_processors(model.config, dataset_stats=dataset_stats)
    return preprocess, dataset_stats


def denorm_action(action_norm: np.ndarray, stats: dict) -> np.ndarray:
    """正規化済みアクション → 物理 Franka 関節値 [rad]"""
    mean = np.array(stats["action"]["mean"], dtype=np.float32)
    std  = np.array(stats["action"]["std"],  dtype=np.float32)
    return action_norm * std + mean


def main():
    if not os.path.isdir(MODEL_DIR):
        print(f"[ERROR] Franka モデルが見つかりません: {MODEL_DIR}")
        print("先に bash scripts/phase4/run_train_smolvla_franka.sh を実行してください。")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SmolVLA-Franka] デバイス: {device}")

    with open(STATS_FILE) as f:
        stats = json.load(f)
    print("[SmolVLA-Franka] 正規化統計ロード完了")

    print(f"[SmolVLA-Franka] モデルロード: {MODEL_DIR}")
    model = SmolVLAPolicy.from_pretrained(MODEL_DIR)
    model = model.to(device).eval()
    print(f"[SmolVLA-Franka] ロード完了 ({sum(p.numel() for p in model.parameters())/1e6:.0f}M params)")

    image_keys = list(model.config.image_features.keys())
    model.config.device = str(device)
    preprocess, _ = build_preprocess(model, stats, device)

    print(f"[SmolVLA-Franka] 画像キー: {image_keys}")
    print(f"[SmolVLA-Franka] タスク: {TASK}")
    print(f"[SmolVLA-Franka] obs_ready 待機中... (IK 不要: 関節値を直接出力)\n")

    step_count = 0
    t_total = 0.0

    while step_count < MAX_STEPS:
        while not os.path.exists(FLAG_OBS):
            time.sleep(POLL_INTERVAL)

        step_txt = open(os.path.join(OBS_DIR, "step.txt")).read().strip()
        print(f"[SmolVLA-Franka] ステップ {step_txt} (累計={step_count+1}/{MAX_STEPS})")

        # 観測読み込み
        raw_obs = {}
        cam_stems = ["cam_top", "cam_front"]
        for key, stem in zip(image_keys, cam_stems):
            fpath = os.path.join(OBS_DIR, f"{stem}.npy")
            raw_obs[key] = load_img(fpath)

        joint_state = np.load(os.path.join(OBS_DIR, "joint_state.npy"))
        raw_obs[OBS_STATE] = torch.from_numpy(joint_state.astype(np.float32))
        raw_obs["task"]    = TASK

        os.remove(FLAG_OBS)

        # 推論
        t0 = time.time()
        obs = preprocess(raw_obs)
        for k, v in obs.items():
            if isinstance(v, torch.Tensor):
                obs[k] = v.to(device)

        with torch.no_grad():
            action = model.select_action(obs)

        elapsed = time.time() - t0
        t_total += elapsed

        action_norm = action.cpu().numpy()[0]  # (9,) 正規化済み
        joint_cmd = denorm_action(action_norm, stats)  # 物理単位 [rad]

        print(f"[SmolVLA-Franka]   正規化出力: {np.round(action_norm, 3)} ({elapsed*1000:.0f}ms)")
        print(f"[SmolVLA-Franka]   関節指令値: arm={np.round(joint_cmd[:7], 3)} grip={np.round(joint_cmd[7:], 3)}")

        # 関節指令値を保存
        np.save(os.path.join(ACTION_DIR, "joint_cmd.npy"), joint_cmd.astype(np.float32))
        with open(FLAG_ACT, "w") as f:
            f.write("ready")

        step_count += 1

    avg_ms = t_total / max(step_count, 1) * 1000
    print(f"\n[SmolVLA-Franka] === 完了 {step_count}/{MAX_STEPS} ステップ ===")
    print(f"[SmolVLA-Franka] 平均推論時間: {avg_ms:.0f}ms / ステップ")


if __name__ == "__main__":
    main()
