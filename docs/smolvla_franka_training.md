# SmolVLA を Franka 用に再学習した手順

全体の流れは **デモ収集 → ファインチューニング → クローズドループ推論** の3段階。

```
[ステップ1]                   [ステップ2]                      [ステップ3]
isaac_collect_demos.py  →   train_smolvla_franka.py  →   smolvla_server_franka.py
                                                      +   isaac_vla_loop_v2.py

 IK で正解軌跡を生成          画像+関節値→次の関節値を         学習済みモデルが
 50エピソード×数百フレーム     50ステップ先まで予測する           リアルタイムで
 → (画像, state, action) を  能力をモデルに焼き付ける           画像を見て関節値を
   npz に保存                                                   出力し続ける
 → stats.json で正規化統計                                      (IK 不要)
```

学習の本質は「**IK 制御の先生から、視覚観測だけで同じことをやる方法を模倣させる（Behavior Cloning）**」。  
ランダム化したブロック位置への汎化が、デモ収集時の `POS_JITTER=0.03m` によって保証されている。

---

## ステップ1: デモ収集（`isaac_collect_demos.py`）

### 目的

SmolVLA に「何を学習させるか」を決めるデータを作る。  
`smolvla_base` は SO-101（6DOF）用に事前学習されており、Franka（9DOF）の関節値を直接予測できない。そこでまず **正解データ（デモンストレーション）を自動収集** する。

### 正解データをどう作るか

SmolVLA で生成するのではなく、**確定的な IK 制御**（Lula）で正解軌跡を生成する。  
ロボットが確実に成功する動作を「先生データ」として録画する手法（Behavior Cloning）。

### 収集の流れ（1エピソード分）

```
HOME
 ↓ move_recording()
APPROACH（ブロック真上 z=+35cm）
 ↓ move_recording()
PICK_OPEN（グリッパー開でブロック位置まで下降）
 ↓ grip_and_record()  ← 220フレームかけてグリッパーを閉じる
PICK_CLOSED（把持完了）
 ↓ move_recording()
LIFT（ブロックを持ったまま上昇）
 ↓ move_recording()
TRANSIT（ブロック→トレイへの中間姿勢）
 ↓ move_recording()
PLACE_ABOVE（トレイ真上）
 ↓ move_recording()
PLACE_DOWN（トレイへ下降・置く）
 ↓ move_recording()
PLACE_OPEN（グリッパー開・リリース）
 ↓ move_recording()
HOME
```

これを50エピソード繰り返す。

### `move_recording()` の中身

各モーションフェーズ（40ステップ）で smoothstep 補間しながら関節値を記録する。

```python
for i in range(steps):   # steps=40 (PHASE_STEPS)
    alpha = ease(i / (steps-1))          # smoothstep: t²(3-2t)
    cur_arm = src[:7] + (tgt[:7] - src[:7]) * alpha

    record_frame(anns, franka, next_target, ep)   # 観測+アクションを記録

    controller.apply_action(ArticulationAction(    # 物理PDドライブで制御
        joint_positions=cur_arm, joint_indices=ARM_IDX))
    franka.gripper.apply_action(grip_act)

    await phys(2)   # 2物理フレーム進める
```

**記録する内容（1フレームにつき）:**

| キー | 内容 | 形状 |
|---|---|---|
| `state` | 現在の Franka 関節値（rad） | (9,) |
| `action` | 次ステップの目標関節値（rad） | (9,) |
| `top` | 俯瞰カメラ画像（256×256） | (256,256,3) |
| `front` | 前面カメラ画像（256×256） | (256,256,3) |

`action` が「次ステップの目標値」になっているのがポイント。「今の状態を見て、次にどこへ動くか」を学習させるため。

### `grip_and_record()` の中身

グリッパーを閉じている 220 フレームの間、アームを現在位置に固定しつつ把持を維持する。  
物理シミュレーションが摩擦でブロックを保持できているかを確認するためのフレームで、20フレームに1回だけ記録する（全部記録するとデータが把持フレームに偏るため）。

```python
for fi in range(GRIP_FRAMES):   # 220フレーム
    controller.apply_action(ArticulationAction(
        joint_positions=arm_hold, joint_indices=ARM_IDX))  # アーム固定
    franka.gripper.apply_action(CLOS_ACT)                  # グリッパー閉
    await phys(1)

    if fi % GRIP_LOG_N == 0:   # 20フレームに1回だけ記録
        record_frame(...)
```

### ランダム化（データ多様性の確保）

```python
jitter = rng.uniform(-0.03, 0.03, size=2)   # ±3cm
block_pos = BLUE_BLOCK_NOM.copy()
block_pos[:2] += jitter
blue_block.set_world_pose(block_pos)
```

毎エピソード、ブロックの XY 位置を ±3cm でランダムに変える。  
同じ位置ばかりだとモデルが過学習して汎化しないため。

### IK ウェイポイント計算と失敗時のフォールバック

```python
def make_waypoints(art_ik, block_pos):
    A  = ik(np.array([bx, by, _Z_HIGH]),  0.04)   # APPROACH
    PO = ik(np.array([bx, by, _Z_PICK]),  0.04)   # PICK_OPEN
    ...
    # IK が収束しない場合はベース関節のみブロック方向に向けた角度を使う
    A  = A  if A  is not None else FB["A"]
    PO = PO if PO is not None else FB["PO"]
```

Lula IK でウェイポイントを求め、失敗した場合は `Q1B = atan2(by, bx)` でベース関節のみ  
ブロック方向に向けた事前定義の関節角にフォールバックする。

### 正規化統計の計算

全エピソード保存後、`compute_and_save_stats()` が呼ばれる。

```python
S = np.concatenate(all_states)   # 全フレームの関節値を縦積み
A = np.concatenate(all_actions)

stats = {
    "observation.state": {
        "mean": S.mean(0).tolist(),          # 関節ごとの平均
        "std":  (S.std(0) + 1e-8).tolist(),  # +1e-8 でゼロ除算防止
    },
    "action": {
        "mean": A.mean(0).tolist(),
        "std":  (A.std(0) + 1e-8).tolist(),
    },
}
```

この `stats.json` がその後の訓練・推論の両方で使われる。

### 出力

```
assets/isaac_demos/
├── episode_000000.npz   # top(T,256,256,3) front(T,256,256,3) states(T,9) actions(T,9)
├── episode_000001.npz
│   ...
├── episode_000049.npz
└── stats.json           # mean/std for state と action
```

---

## ステップ2: ファインチューニング（`train_smolvla_franka.py`）

### ベースモデルの選択

```python
PRETRAINED_MODEL = "/workspace/assets/smolvla_finetune/final"
```

`smolvla_base` ではなく **SO-101 で一度ファインチューニングされたモデル** を出発点にする。  
SO-101 ファインチューニングにより「画像と言語指示から関節値を予測する」能力がすでに適応されており、Franka への転移学習が速く進むため。

### モデルの出力次元を Franka 用に変更

```python
policy.config.input_features["observation.state"] = PolicyFeature(
    type=FeatureType.STATE, shape=(9,))    # 7DOF + グリッパー×2 = 9
policy.config.output_features["action"] = PolicyFeature(
    type=FeatureType.ACTION, shape=(9,))
policy.config.input_features.pop("observation.images.camera3", None)  # 3台目は不使用
```

### Dataset — スライディングウィンドウでサンプルを生成

```python
class FrankaDemo(Dataset):
    def __getitem__(self, idx):
        ep_path, t = self.samples[idx]
        d = np.load(ep_path)

        top   = torch.from_numpy(d["top"][t]).permute(2,0,1).float() / 255.0
        state = torch.from_numpy(d["states"][t]).float()

        # t+1 〜 t+50 の次50ステップのアクション列（Action Chunk）
        actions = torch.from_numpy(d["actions"][t : t+50]).float()

        # stats.json を使って正規化
        state   = (state   - mean_s) / std_s
        actions = (actions - mean_a) / std_a
```

`actions` が50ステップ分の**チャンク**になっているのが重要。SmolVLA は ACT 系のアーキテクチャを持ち、1ステップではなく **50ステップ先までのアクション列を一度に予測**する（Action Chunking）。  
スライディングウィンドウにより、エピソード内の各タイムステップがそれぞれ独立したサンプルになる。

### 訓練ループ

```python
loss, _ = policy.forward(batch)
loss.backward()
torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)  # 勾配クリッピング
optimizer.step()
```

`policy.forward()` の内部では **フローマッチング（Flow Matching）** ロスが計算される。  
SmolVLA は拡散モデル系のアクション予測器を持つため、ノイズ除去の過程を学習する。  
ViT 画像エンコーダを含む全パラメータを更新する（全体 ~450M パラメータ）。

### 学習率スケジュール

```python
def get_lr(step):
    if step <= 200:                           # ウォームアップ（200ステップ）
        return LR * step / 200
    progress = (step - 200) / (5000 - 200)
    return 2.5e-6 + 0.5 * (LR - 2.5e-6) * (1 + cos(progress * π))
```

ウォームアップ後はコサインアニーリングで 2.5e-6 まで減衰。  
ベースモデルの学習済み表現を壊さないよう低い LR（5e-5）から開始する。

### 主要ハイパーパラメータ

| パラメータ | 値 | 説明 |
|---|---|---|
| `STEPS` | 5000 | 総訓練ステップ数 |
| `BATCH_SIZE` | 4 | バッチサイズ |
| `CHUNK_SIZE` | 50 | 予測するアクション列の長さ |
| `LR` | 5e-5 | 最大学習率 |
| `WARMUP_STEPS` | 200 | ウォームアップステップ数 |
| `GRAD_CLIP` | 10.0 | 勾配クリッピング閾値 |
| `SAVE_FREQ` | 500 | チェックポイント保存間隔 |

### 出力

```
assets/smolvla_franka/
├── step_000500/     # チェックポイント（500ステップごと）
├── step_001000/
│   ...
├── final/           # 最終モデル（SmolVLAPolicy.save_pretrained 形式）
└── stats.json       # デモ収集時の stats.json のコピー（推論サーバーが参照）
```

---

## ステップ3: クローズドループ推論

### SmolVLA サーバー（`smolvla_server_franka.py`）の中身

毎ステップ、Isaac Sim からの観測を受け取って関節指令値を返す。

```python
# 観測の前処理
obs = preprocess(raw_obs)       # 画像リサイズ・正規化

# 推論
action = model.select_action(obs)   # (1, 9) 正規化済みアクション

# 逆正規化して物理単位 [rad] に戻す
action_norm = action.cpu().numpy()[0]   # (9,)
joint_cmd   = action_norm * std + mean  # stats.json の値を使う
```

**`model.select_action()` の内部動作（Action Chunking）:**

SmolVLA は毎ステップ推論するわけではない。内部に 50 ステップ分のアクションバッファを持ち、  
バッファが空になったとき（= 50 ステップごと）だけ推論を実行してバッファを補充する。  
それ以外のステップはバッファから次のアクションを取り出すだけなので ~2-7ms で完了する。

```
ステップ  1: 推論実行 → 50ステップ分のアクションをバッファに格納 (~150ms)
ステップ  2: バッファから取り出す (~2ms)
...
ステップ 50: バッファから取り出す (~2ms)
ステップ 51: 推論実行 → バッファ補充 (~150ms)
```

### Isaac Sim ループ（`isaac_vla_loop_v2.py`）の各ステップ

```
1. rep.orchestrator.step_async(rt_subframes=4)
   ← 物理4サブフレーム進める + カメラ画像をレンダリング (~0.10s)

2. write_obs()
   ← cam_top.npy / cam_front.npy / joint_state.npy を書き出す
   ← flags/obs_ready を作成（SmolVLA サーバーへの合図）

3. wait_for_action()
   ← flags/action_ready を待つ（ポーリング、タイムアウト60秒）
   ← action/joint_cmd.npy を読み込む

4. apply_joint_cmd()
   ← 9D 関節値を articulation_controller.apply_action() で直接適用（IK 不要）

5. for _ in range(15):
       rep.orchestrator.step_async(rt_subframes=1)
   ← 物理安定化（SETTLE_FRAMES=15、~0.67s）
```

### IPC（プロセス間通信）の仕組み

2つのコンテナがファイルシステムを通じて通信する。

```
assets/phase4/
├── obs/
│   ├── cam_top.npy      (640,480,3) uint8
│   ├── cam_front.npy    (640,480,3) uint8
│   ├── joint_state.npy  (9,) float32
│   └── step.txt
├── action/
│   └── joint_cmd.npy    (9,) float32  [j0..j6, grip_l, grip_r] rad
└── flags/
    ├── obs_ready        ← Isaac Sim が作成、SmolVLA が削除
    └── action_ready     ← SmolVLA が作成、Isaac Sim が削除
```

### 1ステップの時間内訳

| 処理 | 時間 | 詳細 |
|---|---|---|
| obs レンダリング | ~0.10s | `rep.orchestrator.step_async(rt_subframes=4)` |
| SmolVLA 推論 | ~5ms / ~150ms | バッファヒット時 / 50ステップごとの再推論 |
| 物理安定化 | ~0.67s | `SETTLE_FRAMES=15` × ~0.045s/フレーム |
| **合計** | **~0.77s** | **300ステップ ≈ 約4分** |

### 動作確認結果

| 試行 | XY 距離 | 判定 |
|---|---|---|
| 1 | 0.022 m | ✓ 成功 |
| 2 | 0.018 m | ✓ 成功 |
| 3 | 0.010 m | ✓ 成功（最良） |

成功基準: トレイ中心から XY 距離 < 0.12 m  
タスク完了はおよそ 230 ステップ前後、残りは復帰動作。
