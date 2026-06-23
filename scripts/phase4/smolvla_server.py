"""
Phase 4: SmolVLA 推論サーバー（ファイルベース IPC）

Isaac Sim から obs_ready フラグを受け取り推論し、
action/delta.npy を書き出して action_ready フラグを立てる。

実行: scripts/phase4/run_smolvla_server.sh
"""
import os
import time
import numpy as np
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, OBS_STATE
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

BASE_DIR   = "/workspace/assets/phase4"
OBS_DIR    = os.path.join(BASE_DIR, "obs")
ACTION_DIR = os.path.join(BASE_DIR, "action")
FLAG_OBS   = os.path.join(BASE_DIR, "flags/obs_ready")
FLAG_ACT   = os.path.join(BASE_DIR, "flags/action_ready")

MODEL_ID       = "lerobot/smolvla_base"
TASK           = "机の上の青いブロックを黄色いトレイに移動してください"
POLL_INTERVAL  = 0.05   # フラグポーリング間隔 [s]
MAX_STEPS      = 50     # isaac_loop.py と揃える
CAMERA_STEMS   = ["cam_top", "cam_front", "cam_wrist"]


def load_npy_as_tensor(path: str) -> torch.Tensor:
    arr = np.load(path)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SmolVLA] デバイス: {device}")
    if device.type == "cuda":
        print(f"[SmolVLA] GPU: {torch.cuda.get_device_name(0)}")

    print(f"[SmolVLA] モデルロード中: {MODEL_ID}")
    model = SmolVLAPolicy.from_pretrained(MODEL_ID)
    model = model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[SmolVLA] ロード完了 ({n_params:.0f}M パラメータ)")

    image_keys = list(model.config.image_features.keys())
    model.config.device = str(device)
    preprocess, _ = make_smolvla_pre_post_processors(model.config, dataset_stats=None)

    print(f"[SmolVLA] 画像キー: {image_keys}")
    print(f"[SmolVLA] タスク: {TASK}")
    print(f"[SmolVLA] obs_ready 待機中... (フラグ: {FLAG_OBS})")
    print(f"[SmolVLA] Isaac Sim 起動後、自動的に推論を開始します\n")

    step_count = 0
    t_total_infer = 0.0

    while step_count < MAX_STEPS:
        # obs_ready フラグ待機
        while not os.path.exists(FLAG_OBS):
            time.sleep(POLL_INTERVAL)

        step_txt = open(os.path.join(OBS_DIR, "step.txt")).read().strip()
        print(f"[SmolVLA] ステップ {step_txt} 受信 (累計={step_count + 1}/{MAX_STEPS})")

        # 観測読み込み
        raw_obs = {}
        for i, key in enumerate(image_keys):
            stem = CAMERA_STEMS[i % len(CAMERA_STEMS)]
            fpath = os.path.join(OBS_DIR, f"{stem}.npy")
            raw_obs[key] = load_npy_as_tensor(fpath)

        joint_state = np.load(os.path.join(OBS_DIR, "joint_state.npy"))
        raw_obs[OBS_STATE]    = torch.from_numpy(joint_state)
        raw_obs["task"]       = TASK
        raw_obs["robot_type"] = ""

        # obs_ready フラグを消してから推論（Isaac Sim が obs を上書きするのを防ぐ）
        os.remove(FLAG_OBS)

        # 推論
        t0 = time.time()
        obs = preprocess(raw_obs)
        for k in list(obs.keys()):
            if isinstance(obs[k], torch.Tensor):
                obs[k] = obs[k].to(device)

        with torch.no_grad():
            action = model.select_action(obs)

        elapsed = time.time() - t0
        t_total_infer += elapsed

        delta = action.cpu().numpy()[0]  # shape (6,)
        print(f"[SmolVLA]   アクション: {np.round(delta, 4)}  ({elapsed * 1000:.0f}ms)")

        # アクション書き出し & フラグ
        np.save(os.path.join(ACTION_DIR, "delta.npy"), delta)
        with open(FLAG_ACT, "w") as f:
            f.write("ready")

        step_count += 1

    avg_ms = t_total_infer / max(step_count, 1) * 1000
    print(f"\n[SmolVLA] === 完了 {step_count}/{MAX_STEPS} ステップ ===")
    print(f"[SmolVLA] 平均推論時間: {avg_ms:.0f}ms / ステップ")


if __name__ == "__main__":
    main()
