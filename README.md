# 軽量VLA × Isaac Sim 卓上ピック&プレースシステム

SmolVLA（450M パラメータ）を Isaac Sim 上の Franka Panda と組み合わせ、  
「青いブロックを黄色いトレイに置く」タスクを自律実行するクローズドループシステム。

---

## システム要件

| 項目 | 内容 |
|---|---|
| GPU | NVIDIA RTX 5070 Ti 以上（VRAM 16GB 以上推奨） |
| CUDA ドライバー | 580.x 以上（CUDA 13.0 対応） |
| Docker | 29.x 以上 |
| NVIDIA Container Runtime | 1.19 以上 |
| OS | Ubuntu 22.04 / 24.04（X11 必須） |
| Isaac Sim イメージ | `nvcr.io/nvidia/isaac-sim:5.1.0` |
| SmolVLA イメージ | `smolvla:latest`（本リポジトリの Dockerfile でビルド） |

---

## ディレクトリ構造

```
VLA/
├── docker/
│   ├── isaac_sim/Dockerfile     # Isaac Sim 用（公式イメージをそのまま使用）
│   └── smolvla/Dockerfile       # SmolVLA 推論・訓練用
├── docker-compose.yml
├── scripts/
│   ├── phase1/                  # 環境構築・アーム基本動作確認
│   ├── phase2/                  # SmolVLA 単体推論テスト
│   ├── phase3/                  # カメラパイプライン検証
│   └── phase4/                  # VLA×Isaac Sim 統合（メイン）
│       ├── isaac_collect_demos.py      # デモ自動収集
│       ├── train_smolvla_franka.py     # Franka 用ファインチューニング
│       ├── smolvla_server_franka.py    # SmolVLA 推論サーバー（現行版）
│       ├── isaac_vla_loop_v2.py        # Isaac Sim クローズドループ（現行版）
│       ├── isaac_pick_place.py         # IK 確定制御（SmolVLA 不要）
│       ├── run_collect_demos.sh
│       ├── run_train_smolvla_franka.sh
│       ├── run_smolvla_server.sh
│       ├── run_vla_loop_v2.sh
│       └── run_pick_place.sh
└── assets/                      # .gitignore 対象（モデル・データ）
    ├── smolvla_franka/final/    # ファインチューニング済みモデル
    └── isaac_demos/             # 収集したデモデータ
```

---

## セットアップ

### 1. Isaac Sim イメージのプル

```bash
docker pull nvcr.io/nvidia/isaac-sim:5.1.0
```

### 2. SmolVLA イメージのビルド

```bash
docker build -t smolvla:latest -f docker/smolvla/Dockerfile .
```

### 3. X11 転送の有効化

```bash
xhost +local:docker
```

### 4. Isaac Sim キャッシュディレクトリの作成

```bash
mkdir -p isaac_sim/{cache/main,cache/computecache,logs,config,data}
```

---

## フェーズ1 — Isaac Sim 動作確認

Franka Panda の基本動作（ホーム → ピック姿勢 → グリッパー開閉）を Isaac Sim GUI で確認する。

```bash
bash scripts/phase1/run_in_isaac.sh
```

**確認内容**
- Isaac Sim GUI ウィンドウが開き、Franka アームが動作シーケンスを実行する
- スクリプト: `scripts/phase1/basic_arm_control.py`

---

## フェーズ2 — SmolVLA 単体推論テスト

SmolVLA コンテナ単体で推論が通ることを確認する。

```bash
bash scripts/phase2/run_smolvla.sh
```

**確認内容**
- モデル `lerobot/smolvla_base`（450M パラメータ）が GPU にロードされる
- ダミー画像 3 枚 + 関節状態の入力に対してアクション `(1, 6)` が出力される
- スクリプト: `scripts/phase2/test_smolvla.py`

---

## フェーズ3 — カメラパイプライン検証

Isaac Sim の仮想カメラ画像を SmolVLA に入力するパイプラインを確認する。

```bash
# ステップ1: Isaac Sim でカメラ画像をキャプチャ
bash scripts/phase3/run_capture.sh

# ステップ2: キャプチャ画像で SmolVLA 推論
bash scripts/phase3/run_pipeline.sh
```

**確認内容**
- `cam_top`（俯瞰）・`cam_front`（前面）・`cam_wrist`（手首）の 3 画像が `.npy` として保存される
- SmolVLA の image_features キーに 1:1 マッピングして推論が完了する

---

## フェーズ4 — VLA クローズドループ（メイン）

### アーキテクチャ

```
Isaac Sim コンテナ                        SmolVLA コンテナ
┌──────────────────────────────┐         ┌──────────────────────────────┐
│ 1. カメラ画像 & 関節値を取得  │         │                              │
│ 2. obs/*.npy に保存           │         │                              │
│ 3. flags/obs_ready を作成    │────────▶│ 4. 観測を読み込み            │
│                               │         │ 5. SmolVLA 推論 (9D 関節値)  │
│                               │         │ 6. 逆正規化 (stats.json)     │
│ 9. joint_cmd を関節に適用    │◀────────│ 7. action/joint_cmd.npy 保存  │
│ 10. 物理安定化 (15フレーム)  │         │ 8. flags/action_ready を作成  │
└──────────────────────────────┘         └──────────────────────────────┘
           ↑ ループ (300ステップ)
```

IPC はファイルシステム経由（`assets/phase4/obs/`, `action/`, `flags/`）。  
IK 変換なし — SmolVLA が Franka 9DOF 関節値（7 アーム + 2 グリッパー）を直接予測する。

---

### A. デモ収集（初回のみ）

Isaac Sim で確定的な pick-place 動作を 50 エピソード自動収集する。

```bash
bash scripts/phase4/run_collect_demos.sh
```

**出力**: `assets/isaac_demos/episode_XXXXXX.npz`（各エピソードに画像・関節値・アクション）

---

### B. ファインチューニング（初回のみ）

収集したデモデータで SmolVLA を Franka 9DOF に再訓練する。

```bash
bash scripts/phase4/run_train_smolvla_franka.sh
```

| パラメータ | 値 |
|---|---|
| ベースモデル | `assets/smolvla_finetune/final`（SO-101 ファインチューニング済み） |
| ステップ数 | 5000 |
| バッチサイズ | 4 |
| 学習率 | 5e-5 |
| **出力** | `assets/smolvla_franka/final/` + `stats.json` |

---

### C. クローズドループ実行

**ターミナル 1（SmolVLA サーバー）— 先に起動する**

```bash
bash scripts/phase4/run_smolvla_server.sh smolvla_server_franka.py
```

**ターミナル 2（Isaac Sim）— サーバー起動後に実行**

```bash
bash scripts/phase4/run_vla_loop_v2.sh
```

**期待される結果**

```
[VLA2] === ループ完了 ===
[VLA2] 青ブロック最終位置: [0.646 0.19  0.765]
[VLA2] トレイ XY 距離: 0.010 m
[VLA2] ✓ タスク成功
```

| 指標 | 値 |
|---|---|
| ステップ数 | 300 |
| 1ステップあたりの時間 | ~0.77s（obs レンダリング ~0.1s + 推論 ~5ms + 物理安定化 ~0.67s） |
| 総実行時間 | 約 4 分 |
| タスク完了ステップ | ~230 ステップ前後 |
| 成功基準 | トレイ中心から XY 距離 < 0.12m |

---

### D. IK 確定制御（SmolVLA なし・参考）

SmolVLA を使わず、解析的な IK で pick-place を実行する。精度検証や基準値として使用。

```bash
bash scripts/phase4/run_pick_place.sh
```

タスク完了後、`touch scripts/phase4/run_trigger` でシーンをリセットして再試行できる。

---

## 主要パラメータ

| パラメータ | デフォルト値 | 変更ファイル | 説明 |
|---|---|---|---|
| `LOOP_STEPS` | 300 | `isaac_vla_loop_v2.py` | Isaac Sim の最大ループ回数 |
| `MAX_STEPS` | 300 | `smolvla_server_franka.py` | SmolVLA サーバーの最大処理回数（LOOP_STEPS と一致させる） |
| `SETTLE_FRAMES` | 15 | `isaac_vla_loop_v2.py` | アクション適用後の物理安定化フレーム数（増やすと安定、遅くなる） |
| `TASK` | `"pick up the blue block..."` | 両ファイル共通 | 言語タスク指示（両ファイルで一致させること） |

---

## トラブルシューティング

### Isaac Sim がグレー画面のままクラッシュする

`import carb` を使うスクリプトには必ず `import omni.replicator.core as rep` も必要。省略すると無音クラッシュする。

### ブロックを把持できない（指を突き抜ける）

グリッパー制御に `set_joint_positions()` を使ってはいけない。物理衝突が無効になる。  
必ず `articulation_controller.apply_action(ArticulationAction(...))` を使うこと。

### 物理シミュレーションが進まない

`omni.replicator.core` を初回呼び出し後は `app.next_update_async()` では物理が進まない。  
`rep.orchestrator.step_async(rt_subframes=N)` のみが物理を前進させる。

### SmolVLA サーバーがタイムアウトする

Isaac Sim より SmolVLA サーバーを**先に**起動すること。  
Isaac Sim 起動には数分かかるため、サーバーは obs_ready フラグを待ち続ける設計になっている。

---

## 参考

- [開発計画書](軽量VLA×Isaac Sim「卓上お片付け・仕分けシステム」開発計画書.md)
- [開発進捗](進捗.md)
- [SmolVLA (HuggingFace)](https://huggingface.co/lerobot/smolvla_base)
- [Isaac Sim 5.1 ドキュメント](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/)
