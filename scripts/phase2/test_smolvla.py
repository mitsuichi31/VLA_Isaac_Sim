"""
Phase 2: SmolVLA単体検証スクリプト
- SmolVLAモデルをHuggingFace Hubからロード (lerobot/smolvla_base)
- ダミー卓上画像 + 日本語言語指示を入力
- 出力アクション（関節角度デルタ）を確認
"""
import numpy as np
import torch

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, OBS_STATE
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

MODEL_ID = "lerobot/smolvla_base"


def make_desk_image(h=480, w=640):
    """茶色の机 + 青ブロック + 黄トレイのダミー画像 (H, W, C) uint8"""
    img = np.full((h, w, 3), [120, 80, 40], dtype=np.uint8)
    img[160:220, 213:273] = [0, 0, 200]    # 青ブロック
    img[240:280, 340:420] = [220, 200, 20]  # 黄トレイ
    return img


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用デバイス: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"\nモデルをロード中: {MODEL_ID}")
    model = SmolVLAPolicy.from_pretrained(MODEL_ID)
    model = model.to(device)
    model.eval()
    print("モデルロード完了")
    print(f"パラメータ数: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

    image_keys = list(model.config.image_features.keys())
    print(f"\n--- モデル入力仕様 ---")
    print(f"画像キー: {image_keys}")
    print(f"状態次元 (max): {model.config.max_state_dim}")
    print(f"アクション次元 (max): {model.config.max_action_dim}")
    print(f"アクションステップ数: {model.config.n_action_steps}")

    # config.device を現在のデバイスに合わせてから前処理パイプラインを作成
    model.config.device = str(device)
    preprocess, postprocess = make_smolvla_pre_post_processors(model.config, dataset_stats=None)

    # ダミー観測（numpy形式、バッチ次元なし）
    task = "机の上の青いブロックを黄色いトレイに移動してください"
    print(f"\n言語指示: {task}")

    # 画像を (H,W,C) uint8 → (C,H,W) float32 [0,1] に変換
    # make_smolvla_pre_post_processors は HWC→CHW 変換を行わないため手動で実施
    img_np = make_desk_image()
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0

    raw_obs = {key: img_tensor for key in image_keys}
    # 状態もテンソルで渡す（numpy配列だとAddBatchDimensionProcessorStepがbatch次元を追加しない）
    state_np = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04], dtype=np.float32)
    raw_obs[OBS_STATE] = torch.from_numpy(state_np)
    raw_obs["task"] = task
    raw_obs["robot_type"] = ""

    # 前処理（トークン化・テンソル変換）
    obs = preprocess(raw_obs)
    # DeviceProcessorStep が numpy配列を処理しない場合があるため明示的に転送
    for k in list(obs.keys()):
        if isinstance(obs[k], torch.Tensor):
            obs[k] = obs[k].to(device)

    # 推論
    print("\n推論を実行中...")
    with torch.no_grad():
        action = model.select_action(obs)

    action_np = action.cpu().numpy()
    print("\n=== 推論結果 ===")
    print(f"アクション shape: {action_np.shape}")
    print(f"アクション値:\n{np.round(action_np, 4)}")
    print("=== SmolVLA検証完了 ===")


if __name__ == "__main__":
    main()
