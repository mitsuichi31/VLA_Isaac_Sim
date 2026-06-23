"""
Phase 3: 画像パイプラインテスト

Isaac Simで取得したカメラ画像をSmolVLAの入力形式に変換して推論する。
  - capture_scene.py が生成した .npy ファイルを読み込む
  - モデルの image_features.keys() に順にマッピングする
  - 画像が揃っていない場合はダミー画像で代替してパイプラインを検証する

実行: scripts/phase3/run_pipeline.sh
"""
import os
import numpy as np
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, OBS_STATE
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

CAPTURE_DIR = "/workspace/assets/phase3_capture"
MODEL_ID    = "lerobot/smolvla_base"
CAMERA_FILES = ["cam_top.npy", "cam_front.npy", "cam_wrist.npy"]

FRANKA_HOME_STATE = np.array(
    [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04], dtype=np.float32
)


def load_npy_as_tensor(path: str) -> torch.Tensor:
    """(H,W,3) uint8 → (C,H,W) float32 [0,1]"""
    arr = np.load(path)
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0


def make_dummy_tensor(h: int = 480, w: int = 640) -> torch.Tensor:
    """茶色の机背景 + 青ブロックのダミー画像"""
    img = np.full((h, w, 3), [120, 80, 40], dtype=np.uint8)
    img[160:220, 213:273] = [0, 0, 200]    # 青ブロック
    img[240:280, 340:420] = [220, 200, 20]  # 黄トレイ
    return torch.from_numpy(img).permute(2, 0, 1).float() / 255.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用デバイス: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --- キャプチャ画像確認 ---
    print(f"\n=== キャプチャ画像確認: {CAPTURE_DIR} ===")
    available = {}
    for fname in CAMERA_FILES:
        fpath = os.path.join(CAPTURE_DIR, fname)
        if os.path.exists(fpath):
            arr = np.load(fpath)
            print(f"  {fname}: shape={arr.shape}  dtype={arr.dtype}  "
                  f"min={int(arr.min())}  max={int(arr.max())}")
            available[fname] = fpath
        else:
            print(f"  {fname}: 未取得 → ダミー画像を使用")

    # --- モデルロード ---
    print(f"\nモデルをロード中: {MODEL_ID}")
    model = SmolVLAPolicy.from_pretrained(MODEL_ID)
    model = model.to(device)
    model.eval()
    print(f"モデルロード完了  ({sum(p.numel() for p in model.parameters()) / 1e6:.0f}M パラメータ)")

    image_keys = list(model.config.image_features.keys())
    print(f"\nSmolVLA 画像キー ({len(image_keys)}個): {image_keys}")
    print(f"カメラファイル ({len(CAMERA_FILES)}個): {CAMERA_FILES}")

    # --- 観測データ構築 ---
    task = "机の上の青いブロックを黄色いトレイに移動してください"
    print(f"\n言語指示: {task}")

    # カメラ画像をモデルのキー順に割り当て（数が違う場合は折り返し）
    img_tensors = []
    for i, fname in enumerate(CAMERA_FILES):
        fpath = available.get(fname)
        t = load_npy_as_tensor(fpath) if fpath else make_dummy_tensor()
        img_tensors.append(t)

    raw_obs: dict = {}
    for i, key in enumerate(image_keys):
        t = img_tensors[i % len(img_tensors)]
        raw_obs[key] = t
        src = CAMERA_FILES[i % len(CAMERA_FILES)]
        print(f"  {key} ← {src}  tensor={tuple(t.shape)}")

    raw_obs[OBS_STATE] = torch.from_numpy(FRANKA_HOME_STATE)
    raw_obs["task"]       = task
    raw_obs["robot_type"] = ""

    # --- 前処理・推論 ---
    model.config.device = str(device)
    preprocess, _ = make_smolvla_pre_post_processors(model.config, dataset_stats=None)

    obs = preprocess(raw_obs)
    for k in list(obs.keys()):
        if isinstance(obs[k], torch.Tensor):
            obs[k] = obs[k].to(device)

    print("\n推論を実行中...")
    with torch.no_grad():
        action = model.select_action(obs)

    action_np = action.cpu().numpy()
    print("\n=== 推論結果 ===")
    print(f"アクション shape: {action_np.shape}")
    print(f"アクション値:\n{np.round(action_np, 4)}")
    print("\n=== Phase 3 パイプラインテスト完了 ===")


if __name__ == "__main__":
    main()
