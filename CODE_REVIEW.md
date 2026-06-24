# コードレビュー結果

対象: SmolVLA（450M）と Isaac Sim 上の Franka Panda を組み合わせた、「青いブロックを黄色いトレイに置く」クローズドループシステム。

## Findings

### High: デモ収集のランダム化が教師ラベルに反映されていない

`isaac_collect_demos.py` では `block_pos` をエピソードごとに jitter していますが、ウェイポイントはループ前に公称位置で一度だけ計算されています。つまり、画像上のブロック位置と教師アクションの狙い位置がずれます。

- 該当箇所: `scripts/phase4/isaac_collect_demos.py:350`
- 該当箇所: `scripts/phase4/isaac_collect_demos.py:363`

対策:

`make_waypoints(art_ik, block_pos)` を各エピソード内で呼び、実際に配置したブロック位置に対する軌道を教師データとして保存するべきです。

詳しい説明:

現在のコードでは、エピソードループの前に一度だけウェイポイントを計算しています。

```python
A, PO, PC, LI, TR, PA, PD, PX = make_waypoints(art_ik, BLUE_BLOCK_NOM)
```

ここで使っているのは `BLUE_BLOCK_NOM`、つまり公称ブロック位置です。

一方で、実際のエピソード内ではブロック位置をランダムにずらしています。

```python
jitter = rng.uniform(-POS_JITTER, POS_JITTER, size=2)
block_pos = BLUE_BLOCK_NOM.copy()
block_pos[:2] += jitter
blue_block.set_world_pose(block_pos)
```

そのため、例えば画像上の青ブロックが `(0.43, 0.08)` に置かれていても、教師アクションは `(0.40, 0.10)` 用に事前計算された PICK_OPEN や LIFT を使い続けます。

これは学習データとして問題があります。モデルから見ると、入力画像には「ブロックが右にずれている」という情報があるのに、正解アクションはそのずれを無視したものになります。結果として、モデルは画像中のブロック位置を見て行動を調整する学習がしにくくなります。むしろ「ブロックがどこに見えても、だいたい同じ関節軌道を出せばよい」という偏った教師信号になります。

修正例:

```python
jitter = rng.uniform(-POS_JITTER, POS_JITTER, size=2)
block_pos = BLUE_BLOCK_NOM.copy()
block_pos[:2] += jitter
blue_block.set_world_pose(block_pos)

A, PO, PC, LI, TR, PA, PD, PX = make_waypoints(art_ik, block_pos)
```

こうすると、画像上のブロック位置と、教師アクションが狙う pick 位置が一致します。ランダム化がノイズではなく、汎化のための有効なデータ拡張になります。

### High: 学習デモ収集時と本番ループ時で物理条件が違う

収集側は高摩擦マテリアルと指関節 DriveAPI の設定を入れていますが、`isaac_vla_loop_v2.py` には同等の設定がありません。学習時には把持できていた動きでも、本番ループでは指が滑る、押し出す、または把持に失敗する可能性があります。

- 該当箇所: `scripts/phase4/isaac_collect_demos.py:289`
- 該当箇所: `scripts/phase4/isaac_vla_loop_v2.py:120`

対策:

v2 の実行ループ側にも、デモ収集側と同じ物理マテリアル設定とグリッパー剛性設定を入れるべきです。

詳しい説明:

問題は、モデルが見て学習した世界と、実際に動かす世界の接触条件が違うことです。ロボットの pick-place では、把持は画像や関節値だけでなく、摩擦、指関節の剛性、接触応答に強く依存します。

デモ収集側では、青ブロックに高摩擦の物理マテリアルを設定しています。

```python
pm.CreateStaticFrictionAttr().Set(3.0)
pm.CreateDynamicFrictionAttr().Set(3.0)
pm.CreateRestitutionAttr().Set(0.0)
```

さらに、Franka の指関節に対して DriveAPI の stiffness / damping を強めています。

```python
dr.GetStiffnessAttr().Set(5e4)
dr.GetDampingAttr().Set(1e3)
```

つまり、デモ収集時は「滑りにくいブロック」と「強く安定して閉じるグリッパー」で成功軌道を作っています。

一方、本番の `isaac_vla_loop_v2.py` では、テーブル、Franka、青ブロック、黄色トレイを作ったあと、同じ高摩擦設定や指関節 DriveAPI 設定を入れていません。

この差分があると、SmolVLA が正しい関節列を出しても、物理的には以下が起きやすくなります。

- 指が閉じてもブロックが滑って逃げる
- 接触時にブロックを押し出してしまう
- LIFT でブロックが落ちる
- PLACE 前に姿勢や位置が崩れる
- 収集データでは成功した軌道なのに、本番では失敗する

重要なのは、これはモデルが悪いとは限らない点です。教師データの成功軌道は、収集時の物理条件に依存して生成されています。本番ループで条件を変えると、同じ関節指令でも結果が変わります。

修正例:

まず本番ループ側に、デモ収集側と同じ物理設定を入れます。具体的には `world.reset()` 後、ループ開始前に以下相当の処理を `isaac_vla_loop_v2.py` に追加します。

```python
stage = omni.usd.get_context().get_stage()

mat = UsdShade.Material.Define(stage, "/World/HiFric")
pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr().Set(3.0)
pm.CreateDynamicFrictionAttr().Set(3.0)
pm.CreateRestitutionAttr().Set(0.0)

UsdShade.MaterialBindingAPI.Apply(
    stage.GetPrimAtPath("/World/blue_block")
).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")

for jp in ["/World/Franka/panda_finger_joint1",
           "/World/Franka/panda_finger_joint2"]:
    p = stage.GetPrimAtPath(jp)
    if p.IsValid():
        dr = UsdPhysics.DriveAPI.Get(p, "linear")
        if dr:
            dr.GetStiffnessAttr().Set(5e4)
            dr.GetDampingAttr().Set(1e3)
```

その場合、`isaac_vla_loop_v2.py` 側には `UsdShade` と `UsdPhysics` の import も必要です。

```python
from pxr import UsdGeom, UsdShade, UsdPhysics
```

最終的には、収集・学習・評価の物理条件を意図的に管理するのが理想です。まずは同一条件に揃えて成功率を確認し、その後に摩擦、質量、照明、ブロック位置を domain randomization として計画的に振るのが安全です。

### Medium: SmolVLA 出力を安全検証せずアーム関節へ直接適用している

グリッパー値だけは `clip` されていますが、7 軸のアーム関節値には範囲チェックがありません。NaN、shape 異常、関節限界超過、急激なジャンプがそのまま `articulation_controller.apply_action()` に渡る可能性があります。

- 該当箇所: `scripts/phase4/smolvla_server_franka.py:132`
- 該当箇所: `scripts/phase4/isaac_vla_loop_v2.py:87`

対策:

Franka の関節限界 clamp、最大ステップ差分制限、`np.isfinite`、shape `(9,)` 検証を入れるべきです。

詳しい説明:

問題は、SmolVLA の出力を常に正しい 9 次元の安全な関節指令と仮定して、そのまま Franka に渡している点です。

推論サーバー側では、モデル出力を逆正規化しています。

```python
action_norm = action.cpu().numpy()[0]
joint_cmd = denorm_action(action_norm, stats)
```

その後、`joint_cmd.npy` として保存されます。

Isaac 側では、受け取った値をほぼそのまま使っています。

```python
arm_q  = joint_cmd[:7].astype(float)
grip_q = float(np.clip(joint_cmd[7], 0.0, 0.04))
```

グリッパーだけは `0.0` から `0.04` に clip されていますが、アーム 7 軸には以下の検証がありません。

- shape が `(9,)` か
- NaN / inf が混ざっていないか
- Franka の関節可動範囲内か
- 現在姿勢からの差分が大きすぎないか
- 左右グリッパー値が大きく食い違っていないか
- `joint_cmd.npy` が部分書き込みや stale file ではないか

モデル出力は必ずしも常に物理的に妥当とは限りません。特に以下のケースでは異常値が出やすくなります。

- 観測画像が欠けている、真っ黒、前回フレームのまま
- `joint_state.npy` が壊れている、古い、shape が違う
- 正規化統計 `stats.json` が学習時と違う
- モデル checkpoint が途中保存や別タスクのもの
- Action Chunking のバッファが不整合な状態になる
- ファイル IPC で未完了の `joint_cmd.npy` を読んでしまう

一番まずいのは、関節限界を超えた値や NaN がそのまま `ArticulationAction` に入ることです。シミュレーションならアームが暴れる、物理が不安定になる、ブロックを弾く、タスクが即失敗する、といった挙動になります。実機に拡張するなら安全上さらに重大です。

修正例:

最低限、Franka の関節限界と 1 ステップあたりの最大変化量を定義します。

```python
FRANKA_LIMITS = np.array([
    [-2.8973,  2.8973],
    [-1.7628,  1.7628],
    [-2.8973,  2.8973],
    [-3.0718, -0.0698],
    [-2.8973,  2.8973],
    [-0.0175,  3.7525],
    [-2.8973,  2.8973],
], dtype=float)

MAX_DELTA = np.array([0.08, 0.08, 0.08, 0.08, 0.10, 0.10, 0.12], dtype=float)
```

そのうえで、適用前に shape / finite / limit / delta を検証します。

```python
def sanitize_joint_cmd(franka, joint_cmd: np.ndarray) -> np.ndarray | None:
    joint_cmd = np.asarray(joint_cmd, dtype=float).reshape(-1)

    if joint_cmd.shape != (9,):
        carb.log_error(f"[VLA2] invalid joint_cmd shape: {joint_cmd.shape}")
        return None

    if not np.all(np.isfinite(joint_cmd)):
        carb.log_error(f"[VLA2] non-finite joint_cmd: {joint_cmd}")
        return None

    current = franka.get_joint_positions()
    if current is None or len(current) < 9 or not np.all(np.isfinite(current[:9])):
        carb.log_error("[VLA2] invalid current joint positions")
        return None

    arm_q = joint_cmd[:7]
    arm_q = np.clip(arm_q, FRANKA_LIMITS[:, 0], FRANKA_LIMITS[:, 1])

    current_arm = np.asarray(current[:7], dtype=float)
    delta = np.clip(arm_q - current_arm, -MAX_DELTA, MAX_DELTA)
    arm_q = current_arm + delta

    grip = float(np.mean(joint_cmd[7:9]))
    grip = float(np.clip(grip, 0.0, 0.04))

    return np.concatenate([arm_q, [grip, grip]])
```

`apply_joint_cmd()` の先頭で呼び出します。

```python
safe_cmd = sanitize_joint_cmd(franka, joint_cmd)
if safe_cmd is None:
    return

arm_q = safe_cmd[:7]
grip_q = safe_cmd[7]
```

この修正は、モデルの出力意図を完全に潰すものではありません。出力された方向性は保ちつつ、Franka とシミュレーションが破綻しない範囲に制限します。特に closed-loop では、1 ステップの異常出力が以降の観測を壊し、次の推論も壊す連鎖になりやすいため、適用直前の安全検証は重要です。

### Medium: ファイル IPC が世代管理なしで stale データを検出できない

`obs_ready` / `action_ready` だけで同期しているため、クラッシュ後の stale ファイルや前回実行の残骸を読んでも検出できません。サーバー起動側もフラグ初期化をしていません。

- 該当箇所: `scripts/phase4/smolvla_server_franka.py:99`
- 該当箇所: `scripts/phase4/isaac_vla_loop_v2.py:40`

対策:

`step.txt` と同じ step id を action 側にも書き、Isaac 側で一致確認するのがよいです。書き込みは一時ファイルへ保存してから rename する形にすると、部分書き込みの読み取りも避けられます。

詳しい説明:

問題は、`obs_ready` / `action_ready` というフラグの有無だけで Isaac Sim と SmolVLA サーバーを同期しているため、そのファイルが今回の何ステップ目に対応するものかを検証できないことです。

現在の流れでは、Isaac 側が観測を書いたあとに `obs_ready` を作ります。

```python
np.save(... cam_top.npy ...)
np.save(... cam_front.npy ...)
np.save(... joint_state.npy ...)

with open(os.path.join(OBS_DIR, "step.txt"), "w") as f:
    f.write(str(step_idx))

with open(FLAG_OBS, "w") as f:
    f.write("ready")
```

SmolVLA 側は `obs_ready` が存在するまで待ち、見つけたら観測を読みます。

```python
while not os.path.exists(FLAG_OBS):
    time.sleep(POLL_INTERVAL)

step_txt = open(os.path.join(OBS_DIR, "step.txt")).read().strip()
...
os.remove(FLAG_OBS)
```

推論後、SmolVLA 側は `joint_cmd.npy` を保存して `action_ready` を作ります。

```python
np.save(os.path.join(ACTION_DIR, "joint_cmd.npy"), joint_cmd.astype(np.float32))
with open(FLAG_ACT, "w") as f:
    f.write("ready")
```

Isaac 側は `action_ready` が存在したら `joint_cmd.npy` を読みます。

```python
while not os.path.exists(FLAG_ACT):
    ...
joint_cmd = np.load(JOINT_CMD_NPY)
os.remove(FLAG_ACT)
```

この仕組みでは、`action_ready` が今回の step 17 に対する action なのか、前回実行の残骸なのか、step 16 の遅延応答なのかを判定できません。

起きうる具体例:

- 前回の実行がクラッシュして `flags/action_ready` と `action/joint_cmd.npy` が残る
- 次回起動時に Isaac 側が古い `joint_cmd.npy` を即座に読む
- SmolVLA サーバーが遅れて、Isaac の次ステップに前ステップの action が適用される
- `joint_cmd.npy` の書き込み途中に Isaac 側が読み、壊れた配列や途中状態を読む
- `step.txt` は存在するが、action 側には対応する step id がないため照合できない
- サーバーを先に起動したまま Isaac だけ再起動すると、古いフラグやファイルの扱いが曖昧になる

特に closed-loop では、1 ステップずれただけでも観測と行動の対応が崩れます。モデルは現在の画像と関節状態に対する次アクションを出しているはずなのに、Isaac 側が別ステップの action を適用すると、以降の状態分布が学習時とずれます。これが連鎖して、把持位置のずれ、ブロック押し出し、落下につながります。

修正例:

最低限、action 側にも step id を書きます。SmolVLA 側で、観測から読んだ `step_txt` を action 側にも保存します。

```python
tmp_action = os.path.join(ACTION_DIR, "joint_cmd.npy.tmp")
final_action = os.path.join(ACTION_DIR, "joint_cmd.npy")

with open(tmp_action, "wb") as f:
    np.save(f, joint_cmd.astype(np.float32))
os.replace(tmp_action, final_action)

tmp_step = os.path.join(ACTION_DIR, "step.txt.tmp")
final_step = os.path.join(ACTION_DIR, "step.txt")

with open(tmp_step, "w") as f:
    f.write(step_txt)
os.replace(tmp_step, final_step)

with open(FLAG_ACT, "w") as f:
    f.write("ready")
```

`np.save()` は指定名に `.npy` を自動付与するため、一時ファイル名には注意が必要です。`joint_cmd.npy.tmp` に `np.save()` すると、実際には `joint_cmd.npy.tmp.npy` ができます。上の例のように open した file object に対して保存すると、この問題を避けられます。

Isaac 側では、`action_ready` を見つけた後に action の step id を確認します。

```python
action_step = open(os.path.join(ACTION_DIR, "step.txt")).read().strip()
if action_step != str(expected_step):
    carb.log_error(
        f"[VLA2] stale action: expected={expected_step}, got={action_step}"
    )
    os.remove(FLAG_ACT)
    return None
```

この一時ファイルに完全に書いてから `os.replace()` する方式にすると、Isaac 側が部分書き込み中の `joint_cmd.npy` を読む事故も避けられます。`os.replace()` は同一ファイルシステム内では原子的に置き換わるため、読者側は古い完全ファイルか新しい完全ファイルのどちらかだけを見ることになります。

より堅くするなら、フラグファイル自体にも step id を入れます。

```python
with open(FLAG_ACT, "w") as f:
    f.write(step_txt)
```

そして Isaac 側は `FLAG_ACT` の中身、`action/step.txt`、期待 step の 3 つを照合します。

最小修正方針:

- 起動時に `obs_ready` / `action_ready` を両プロセスで掃除する
- `action/step.txt` を追加する
- Isaac 側で期待 step と action step を照合する
- `.npy` は一時ファイルに保存して `os.replace()` する
- shape / finite 検証と合わせて、壊れた action を適用しない

この修正で、ファイル IPC のままでも「どの観測に対するどの行動か」を追跡でき、stale file や遅延応答による誤適用をかなり減らせます。

### Low: `docker-compose.yml` と実行スクリプトの前提がずれている

`docker-compose.yml` の SmolVLA サービスは `assets` を mount しておらず、image 名も実行スクリプトの `smolvla:latest` と異なります。compose 経由で学習・推論しようとすると、README の現行手順と食い違います。

- 該当箇所: `docker-compose.yml:25`
- 該当箇所: `scripts/phase4/run_smolvla_server.sh:6`

詳しい説明:

問題は、`docker-compose.yml` を見ると compose で Isaac Sim / SmolVLA を起動できそうに見える一方で、実際の phase4 運用スクリプトとは前提が違うことです。README やスクリプトの正式経路と compose の定義が同期していないため、新しい利用者は「compose が正式手順なのか、`scripts/phase4/*.sh` が正式手順なのか」で迷います。

主なズレは 4 つあります。

1. image 名が違う

`docker-compose.yml` の SmolVLA service は `vla-smolvla:latest` を作る前提です。

```yaml
smolvla:
  build:
    context: .
    dockerfile: docker/smolvla/Dockerfile
  image: vla-smolvla:latest
```

一方、phase4 の実行スクリプトは `smolvla:latest` を使います。

```bash
SMOLVLA_IMAGE="smolvla:latest"
```

README のビルド手順も `smolvla:latest` です。

```bash
docker build -t smolvla:latest -f docker/smolvla/Dockerfile .
```

そのため、compose で build しても、`run_smolvla_server.sh` や `run_train_smolvla_franka.sh` が使う image は更新されません。逆に README 通り `smolvla:latest` を build しても、compose 側は別名の image を使う前提です。

2. SmolVLA compose service に `assets` mount がない

`smolvla_server_franka.py` は以下を参照します。

```python
MODEL_DIR  = "/workspace/assets/smolvla_franka/final"
STATS_FILE = "/workspace/assets/smolvla_franka/stats.json"
BASE_DIR   = "/workspace/assets/phase4"
```

しかし、現在の compose の `smolvla` service は `./assets:/workspace/assets` を mount していません。mount しているのは `scripts` と cache だけです。

```yaml
volumes:
  - ./scripts:/workspace/scripts
  - smolvla-cache:/workspace/.cache
```

そのため compose で SmolVLA コンテナを起動しても、Franka 用の学習済みモデル、`stats.json`、IPC 用の `assets/phase4` が見えません。推論サーバーはモデルが見つからず終了するか、IPC 先が期待と違う状態になります。

3. Hugging Face cache の場所が違う

compose は `HF_HOME=/workspace/.cache/huggingface` と named volume `smolvla-cache:/workspace/.cache` を使います。

```yaml
environment:
  - HF_HOME=/workspace/.cache/huggingface
volumes:
  - smolvla-cache:/workspace/.cache
```

一方、実行スクリプトはホストの `~/.cache/huggingface` を `/root/.cache/huggingface` に mount し、`HUGGINGFACE_HUB_CACHE` を指定しています。

```bash
-e HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface
-v "${HF_CACHE}":/root/.cache/huggingface
```

これは即座に致命的ではありませんが、compose と script でモデルキャッシュが共有されません。同じモデルを二重にダウンロードしたり、script では動くが compose では初回ダウンロードが走る、という差が出ます。

4. Isaac Sim の GUI / device / cache 設定が script と compose で揃っていない

`run_vla_loop_v2.sh` は GUI、Vulkan、GPU device、Isaac cache を細かく指定しています。

```bash
--privileged
-e DISPLAY="${DISPLAY}"
-e NVIDIA_DRIVER_CAPABILITIES=all
-e VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
-v /tmp/.X11-unix:/tmp/.X11-unix:rw
--device /dev/dri/card1
--device /dev/dri/renderD128
-v "${ISAAC_CACHE}/cache/main:/root/.cache:rw"
-v "${ISAAC_CACHE}/cache/computecache:/root/.nv/ComputeCache:rw"
-v "${ISAAC_CACHE}/logs:/root/.nvidia-omniverse/logs:rw"
-v "${ISAAC_CACHE}/config:/root/.nvidia-omniverse/config:rw"
-v "${ISAAC_CACHE}/data:/root/.local/share/ov/data:rw"
```

compose 側の Isaac Sim service はこれらを完全には表現していません。Isaac Sim は GUI、Vulkan、X11、GPU device への依存が強いため、この差分があると compose 経由では GUI が出ない、Vulkan 初期化に失敗する、cache が共有されず起動が遅い、といった問題につながります。

影響:

- `docker compose build smolvla` しても、phase4 scripts が使う image は更新されない
- compose で SmolVLA を起動しても `/workspace/assets` がなく、Franka fine-tuned model を読めない
- compose と script で Hugging Face cache が分かれ、再現性やセットアップ時間が変わる
- compose 経由では Isaac Sim の GUI / Vulkan / device 設定が足りず、スクリプト経由では動くのに compose では落ちる可能性がある
- README の構成図に `docker-compose.yml` が載っているため、compose を正式経路として使えるものと誤解しやすい

対策:

compose を使う運用に揃えるなら `assets` mount と image 名を修正します。使わないなら README から compose 前提を減らし、スクリプト実行を正式経路として明記するのがよいです。

方針 B: compose を phase4 と同じ前提に揃える

この方針では、`docker-compose.yml` を phase4 の正式実行経路と同じ前提に揃えます。単に `docker compose build` が通るだけでは不十分で、従来の `scripts/phase4/*.sh` 経由と同じ資産、GPU、IPC、GUI、キャッシュ、起動順で動くことを確認する必要があります。

修正の方向性:

- SmolVLA の image 名を README と実行スクリプトに合わせる
- SmolVLA service に `./assets:/workspace/assets` を mount する
- Isaac Sim service に phase4 scripts と同等の X11、GPU、cache、device、privileged 設定を反映する
- Hugging Face cache の mount 先を script 経由と揃える
- SmolVLA と Isaac Sim の両方から同じ `/workspace/assets/phase4` が見えるようにする

SmolVLA service の修正例:

```yaml
smolvla:
  build:
    context: .
    dockerfile: docker/smolvla/Dockerfile
  image: smolvla:latest
  runtime: nvidia
  environment:
    - NVIDIA_VISIBLE_DEVICES=all
    - NVIDIA_DRIVER_CAPABILITIES=compute,utility
    - HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface
  volumes:
    - ./scripts:/workspace/scripts
    - ./assets:/workspace/assets
    - ~/.cache/huggingface:/root/.cache/huggingface
  network_mode: host
  ipc: host
  stdin_open: true
  tty: true
  command: ["bash"]
```

Isaac Sim 側も、`run_vla_loop_v2.sh` と同等の設定に寄せる必要があります。特に GUI、Vulkan、GPU device、X11 まわりはホスト依存が強いため、compose 化後も実機での起動確認が必要です。

修正後のレグレッションテスト:

1. Compose build の確認

```bash
docker compose build smolvla
docker compose build isaac-sim
```

確認すること:

- `smolvla:latest` または採用した正式 image 名で build される
- README、`run_smolvla_server.sh`、`run_train_smolvla_franka.sh`、compose の image 名が一致している
- `docker/smolvla/Dockerfile` の依存インストールが失敗しない
- `docker/isaac_sim/Dockerfile` が存在し、compose から参照できる

2. Compose の mount 確認

```bash
docker compose run --rm smolvla bash
ls /workspace/scripts/phase4
ls /workspace/assets
ls /workspace/assets/smolvla_franka
ls /workspace/assets/phase4
```

確認すること:

- `/workspace/scripts` が見える
- `/workspace/assets` が見える
- `/workspace/assets/smolvla_franka/final` が見える
- `/workspace/assets/smolvla_franka/stats.json` が見える
- `/workspace/assets/phase4/obs`, `action`, `flags` が共有される

3. GPU 認識確認

SmolVLA 側:

```bash
docker compose run --rm smolvla python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Isaac 側:

```bash
docker compose run --rm isaac-sim nvidia-smi
```

確認すること:

- SmolVLA 側で CUDA が `True`
- GPU 名が表示される
- Isaac 側でも `nvidia-smi` が通る
- `NVIDIA_DRIVER_CAPABILITIES` が Isaac では `all`、SmolVLA では少なくとも `compute,utility` を満たす

4. Hugging Face cache の確認

```bash
docker compose run --rm smolvla bash -lc 'echo $HUGGINGFACE_HUB_CACHE; ls /root/.cache/huggingface || true'
```

確認すること:

- script 経由と compose 経由で cache path が一致している
- 既存の `~/.cache/huggingface` が mount されている
- compose 実行時だけモデルを再ダウンロードしない

5. SmolVLA モデルロード確認

```bash
docker compose run --rm smolvla python /workspace/scripts/phase4/smolvla_server_franka.py
```

以下のログまで出れば、モデルロードと stats 読み込みは通っています。

```text
[SmolVLA-Franka] モデルロード: /workspace/assets/smolvla_franka/final
[SmolVLA-Franka] 正規化統計ロード完了
[SmolVLA-Franka] obs_ready 待機中...
```

確認すること:

- `MODEL_DIR` が見つかる
- `stats.json` が読める
- CUDA 上にモデルが乗る
- image 名や volume 不一致で落ちない

6. IPC ディレクトリ共有確認

確認すること:

- ホストの `assets/phase4/flags/obs_ready` が SmolVLA コンテナ内 `/workspace/assets/phase4/flags/obs_ready` として見える
- SmolVLA が書いた `/workspace/assets/phase4/action/joint_cmd.npy` がホストの `assets/phase4/action/joint_cmd.npy` に出る
- Isaac コンテナからも同じ path が見える

7. Isaac Sim GUI / X11 確認

```bash
xhost +local:docker
docker compose run --rm isaac-sim bash
```

コンテナ内で、既存スクリプトと同等の起動を行います。

```bash
cd /isaac-sim
source setup_python_env.sh
./kit/kit ./apps/isaacsim.exp.full.kit \
  --exec /workspace/scripts/phase1/basic_arm_control.py \
  --allow-root \
  --/app/extensions/registryEnabled=false \
  --/persistent/exts/omni.kit.registry.nucleus/registries/0/url=''
```

確認すること:

- GUI が表示される
- Vulkan / GPU device エラーで落ちない
- `/tmp/.X11-unix` mount が効いている
- `/dev/dri/*` の device 指定が実環境に合っている
- `--privileged` 相当が必要なら compose に反映されている

8. デモ収集 smoke test

本番の 50 episode を毎回回すのは重いため、まず `N_EPISODES` を一時的に 1 に下げるか、環境変数化して 1 episode で確認します。

確認すること:

- Isaac compose 経由で `isaac_collect_demos.py` が起動する
- `assets/isaac_demos/episode_000000.npz` が作られる
- `assets/isaac_demos/stats.json` が作られる
- `.npz` に `top`, `front`, `states`, `actions` が入る
- `states` と `actions` の shape が `(T, 9)`
- 画像 shape が `(T, 256, 256, 3)`

9. 学習 smoke test

5000 step 全部ではなく、まず短縮実行できるようにして確認します。理想は `STEPS` を環境変数で上書き可能にすることです。

確認すること:

- compose 経由で `train_smolvla_franka.py` が起動する
- `assets/isaac_demos/stats.json` を読める
- `assets/smolvla_finetune/final` または指定 base model が読める
- 1 batch の forward/backward が通る
- checkpoint または `assets/smolvla_franka/final` が書ける
- `assets/smolvla_franka/stats.json` がコピーされる

10. クローズドループ smoke test

ターミナル 1:

```bash
docker compose run --rm smolvla python /workspace/scripts/phase4/smolvla_server_franka.py
```

ターミナル 2:

```bash
docker compose run --rm isaac-sim bash -lc 'cd /isaac-sim && source setup_python_env.sh && ./kit/kit ./apps/isaacsim.exp.full.kit --exec /workspace/scripts/phase4/isaac_vla_loop_v2.py --allow-root --/app/extensions/registryEnabled=false --/persistent/exts/omni.kit.registry.nucleus/registries/0/url=""'
```

確認すること:

- SmolVLA 側が `obs_ready` を検知する
- `cam_top.npy`, `cam_front.npy`, `joint_state.npy` を読める
- `joint_cmd.npy` を書ける
- Isaac 側が `action_ready` を検知する
- 1 step 以上、関節指令が適用される
- stale flag が残っていても起動時初期化で詰まらない

11. フルクローズドループ回帰

確認すること:

- 300 step 完走する
- 最終ログに青ブロック最終位置、トレイ XY 距離、成功または未完了判定が出る
- 旧 `run_vla_loop_v2.sh` 経由と比較して、失敗率や挙動が大きく悪化していない
- 平均推論時間が極端に悪化していない
- compose 化によって cache や IPC の遅延が増えていない

12. 既存 script 経由の後方互換テスト

```bash
bash -n scripts/phase4/run_smolvla_server.sh
bash -n scripts/phase4/run_vla_loop_v2.sh
bash -n scripts/phase4/run_train_smolvla_franka.sh
bash -n scripts/phase4/run_collect_demos.sh
```

可能なら従来経路でも smoke test します。

```bash
bash scripts/phase4/run_smolvla_server.sh smolvla_server_franka.py
bash scripts/phase4/run_vla_loop_v2.sh
```

確認すること:

- compose 用に image 名を変えた結果、script が壊れていない
- `assets` mount は従来通り
- cache path は従来通り
- 起動順の説明が変わっていない

13. README / ドキュメント回帰

確認すること:

- README の image 名が compose と scripts で一致している
- compose を正式経路にするなら、compose での起動手順が明記されている
- 従来 scripts を残すなら、compose 経由と script 経由のどちらが推奨か明記されている
- `assets`、Hugging Face cache、X11、GPU device の前提が説明されている
- `docker-compose.yml` の記述と README のコマンドが一致している

14. ファイル所有権・権限確認

```bash
ls -l assets/phase4
ls -l assets/isaac_demos
ls -l assets/smolvla_franka
```

確認すること:

- root 所有で後続処理が詰まらないか
- `chmod -R 777` に頼るなら、それが compose 経由でも必要か
- 学習済みモデルや stats を上書きできるか

15. クリーン起動確認

以下のような前回実行の IPC ファイルが残った状態で再起動します。

- `assets/phase4/flags/obs_ready`
- `assets/phase4/flags/action_ready`
- `assets/phase4/action/joint_cmd.npy`
- `assets/phase4/obs/*.npy`

確認すること:

- compose 経由の起動で古い action を読まない
- 起動時初期化で stale flag が掃除される
- ファイル IPC の世代管理と shape / finite 検証により、壊れた action を適用しない

最低限の合格ライン:

- `docker compose build smolvla isaac-sim` が通る
- compose の SmolVLA から `/workspace/assets/smolvla_franka/final` と `stats.json` が読める
- compose の Isaac から GUI 起動できる
- SmolVLA と Isaac の両方から同じ `/workspace/assets/phase4` が見える
- compose 経由で 1 step 以上の closed-loop が通る
- 既存 `scripts/phase4/*.sh` の構文と基本起動前提を壊していない

この合格ラインを満たしたあと、1 episode デモ収集、短縮学習、300 step フルループの順にテスト範囲を広げるのが現実的です。

## Verification

- `bash -n` は phase4 の主要 shell script で成功。
- `PYTHONPYCACHEPREFIX=/tmp/vla_pycache python3 -m py_compile ...` で主要 4 ファイルの構文チェックに成功。
- Isaac Sim / GPU コンテナ実行は未実施。
