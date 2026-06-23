"""
Phase 4: SmolVLA 推論サーバー（ファイルベース IPC）

Isaac Sim から obs_ready フラグを受け取り推論し、
SO-101 順運動学で EEF 位置を計算して action/eef_cmd.npy に書き出す。

IPC プロトコル:
  obs/*.npy         → Isaac Sim が書き出す観測データ
  flags/obs_ready   → Isaac Sim が立てる (SmolVLA が読んで消す)
  action/eef_cmd.npy → [x, y, z, gripper_01] — SO-101 FK 結果 (m)
  flags/action_ready → SmolVLA が立てる (Isaac Sim が読んで消す)

実行: scripts/phase4/run_smolvla_server.sh
"""
import os
import time
import sys
import numpy as np
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, OBS_STATE
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

# so101_fk は同ディレクトリにあるため sys.path を追加
sys.path.insert(0, os.path.dirname(__file__))
from so101_fk import forward_kinematics

BASE_DIR   = "/workspace/assets/phase4"
OBS_DIR    = os.path.join(BASE_DIR, "obs")
ACTION_DIR = os.path.join(BASE_DIR, "action")
FLAG_OBS   = os.path.join(BASE_DIR, "flags/obs_ready")
FLAG_ACT   = os.path.join(BASE_DIR, "flags/action_ready")

# ファインチューニング済みモデルを使う場合は FINETUNED_MODEL_DIR を設定する
# 例: FINETUNED_MODEL_DIR = "/workspace/assets/smolvla_finetune/final"
FINETUNED_MODEL_DIR = "/workspace/assets/smolvla_finetune/final"
MODEL_ID = FINETUNED_MODEL_DIR if __import__("os").path.isdir(FINETUNED_MODEL_DIR) else "lerobot/smolvla_base"

# 訓練データのタスク文字列 (svla_so101_pickplace) に合わせる
TASK           = "pink lego brick into the transparent box"
POLL_INTERVAL  = 0.05   # フラグポーリング間隔 [s]
MAX_STEPS      = 200    # isaac_vla_loop.py の LOOP_STEPS と合わせる

# 訓練データのカメラ: up (俯瞰), side (側面)
# Isaac Sim では cam_top=up, cam_front=side に対応させる
CAMERA_STEMS   = ["cam_top", "cam_front"]

# 正規化統計 (lerobot/svla_so101_pickplace meta/stats.json より)
# STATE は MEAN_STD 正規化されてからモデルに入力される
_DATASET_STATS = {
    "observation.state": {
        "mean": torch.tensor([  7.98703, -55.18079,  66.77627,  69.25251, -53.43888,   8.11227]),
        "std":  torch.tensor([ 44.49176,  36.82700,  27.70836,  13.01316,  17.70296,   8.40475]),
    },
    "action": {
        "mean": torch.tensor([  8.02107, -55.96236,  65.25567,  69.18185, -53.41992,   6.84894]),
        "std":  torch.tensor([ 44.56301,  36.48509,  29.01199,  13.23810,  17.76442,   8.99904]),
    },
}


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
    preprocess, _ = make_smolvla_pre_post_processors(model.config, dataset_stats=_DATASET_STATS)

    print(f"[SmolVLA] 画像キー: {image_keys}")
    print(f"[SmolVLA] タスク: {TASK}")
    print()
    print("[SmolVLA] SO-101 FK パイプライン:")
    print("  推論出力 (正規化済み 6 値)")
    print("  → 逆正規化 (svla_so101_pickplace 実統計値) → 物理関節角 (deg)")
    print("  → ikpy 順運動学 (公式 URDF) → EEF 位置 (m, SO-101 フレーム)")
    print("  → ワークスペースマッピング → Franka ローカル座標")
    print("  → Isaac Sim が Lula IK で Franka 関節値へ変換")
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
        # camera_stems の数だけカメラを渡す (training 時と同じ 2 カメラ)
        # camera3 は訓練データに存在しないため渡さない (empty_cameras=0)
        raw_obs = {}
        for key, stem in zip(image_keys, CAMERA_STEMS):
            fpath = os.path.join(OBS_DIR, f"{stem}.npy")
            raw_obs[key] = load_npy_as_tensor(fpath)

        joint_state = np.load(os.path.join(OBS_DIR, "joint_state.npy"))
        joint_state = joint_state[:6]  # SO-101 は 6DOF (Franka の 9DOF を切り捨て)
        raw_obs[OBS_STATE]    = torch.from_numpy(joint_state)
        raw_obs["task"]       = TASK
        raw_obs["robot_type"] = ""

        # obs_ready フラグを消してから推論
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

        raw_action = action.cpu().numpy()[0]  # shape (6,) — 正規化済み SO-101 関節値
        print(f"[SmolVLA]   生出力:   {np.round(raw_action, 4)}  ({elapsed * 1000:.0f}ms)")

        # SO-101 順運動学: 正規化済み出力 → EEF 位置 + グリッパー開度
        eef_pos, gripper_01 = forward_kinematics(raw_action)

        # EEF コマンドを書き出し: [x, y, z, gripper_01]
        # [x,y,z] は so101_fk でワークスペースマッピング済みの Franka ローカル座標 (m)
        eef_cmd = np.array([*eef_pos, gripper_01], dtype=np.float32)
        print(f"[SmolVLA]   EEF(Franka local): {np.round(eef_pos, 3)} m  gripper={gripper_01:.2f}")

        np.save(os.path.join(ACTION_DIR, "eef_cmd.npy"), eef_cmd)
        with open(FLAG_ACT, "w") as f:
            f.write("ready")

        step_count += 1

    avg_ms = t_total_infer / max(step_count, 1) * 1000
    print(f"\n[SmolVLA] === 完了 {step_count}/{MAX_STEPS} ステップ ===")
    print(f"[SmolVLA] 平均推論時間: {avg_ms:.0f}ms / ステップ")


if __name__ == "__main__":
    main()
