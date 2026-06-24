# CODE_REVIEW.md 対応計画とレグレッションテスト方針

目的: `CODE_REVIEW.md` で指摘した項目を、安全に修正し、動作確認とレグレッションテストを効果的に行う。

基本方針は、いきなり全修正を入れて 300 step の本番確認に入るのではなく、**再現性の土台 → 安全系 → データ品質 → compose 統合 → フル回帰** の順に進めること。Isaac Sim / GPU / モデルロードは重く、失敗時の切り分けが難しいため、軽い smoke test から段階的に広げる。

## 1. 現状ベースラインを取る

修正前に、現在の成功/失敗ログを 1 回保存する。

確認対象:

- `run_smolvla_server.sh smolvla_server_franka.py` がモデルロードまで進むか
- `run_vla_loop_v2.sh` が 1 step 以上進むか
- 可能なら 300 step の最終結果
- `assets/phase4` に残る IPC ファイルの状態

目的:

- 修正で悪化したのか、元から不安定だったのかを判断できるようにする
- later の regression 結果と比較できる基準を作る

## 2. テストしやすくするための小改修を先に入れる

本格修正より先に、重い処理を短縮できる入口を作る。

入れたいもの:

- `N_EPISODES` を環境変数で上書き可能にする
- `STEPS` を環境変数で上書き可能にする
- `LOOP_STEPS` を環境変数で上書き可能にする
- `MAX_STEPS` を環境変数で上書き可能にする

例:

```python
N_EPISODES = int(os.environ.get("N_EPISODES", "50"))
LOOP_STEPS = int(os.environ.get("LOOP_STEPS", "300"))
```

これにより、以下の smoke test が可能になる。

- デモ収集: 1 episode
- 学習: 1-5 step
- クローズドループ: 1-10 step

## 3. 安全検証と IPC 世代管理を先に直す

優先度としては、SmolVLA 出力の検証と IPC 世代管理を先に入れる。これらは本番挙動を改善しつつ、以降のテスト失敗時の事故を減らす。

対応:

- `joint_cmd` の shape 検証
- finite 検証
- Franka 関節限界 clamp
- 1 step の最大差分制限
- action 側 `step.txt` 追加
- atomic write、`os.replace()`
- 起動時の stale flag 掃除

確認:

- `python3 -m py_compile` が通る
- `bash -n` が通る
- dummy の壊れた `joint_cmd.npy` を置いても適用されない
- 古い `action_ready` が残っていても誤適用されない
- 1-10 step のクローズドループ smoke test が通る

## 4. デモ収集の教師ラベル修正

`make_waypoints(art_ik, block_pos)` を各エピソード内へ移す。

確認:

- `N_EPISODES=1` でデモ収集
- 保存された `.npz` に `top`, `front`, `states`, `actions` がある
- `states.shape[-1] == 9`
- `actions.shape[-1] == 9`
- jitter した `block_pos` に対して pick waypoint が変わっているログを出す
- 可能なら `N_EPISODES=3` で、各 episode の初期ブロック位置と最初の pick 系関節値が変化していることを見る

ここでは full training までは不要。まずデータ生成の整合性を確認する。

## 5. 物理条件を本番ループ側へ反映

`isaac_collect_demos.py` と同じ高摩擦・グリッパー DriveAPI 設定を `isaac_vla_loop_v2.py` に入れる。

確認:

- Isaac 起動時に物理設定エラーが出ない
- `stage.GetPrimAtPath("/World/blue_block")` が valid
- 指関節 prim が valid
- 1-10 step の smoke test で物理が不安定化しない
- 確定制御 `run_pick_place.sh` と同等の把持条件になっているか確認

## 6. docker-compose 方針 B の修正

`docker-compose.yml` を phase4 と同じ前提に寄せる。

対応:

- `image: smolvla:latest`
- `./assets:/workspace/assets`
- Hugging Face cache mount を script と統一
- Isaac Sim の X11 / device / cache / privileged 相当を追加
- README の compose 手順を更新

確認:

```bash
docker compose build smolvla
docker compose run --rm smolvla ls /workspace/assets/smolvla_franka
docker compose run --rm smolvla python -c "import torch; print(torch.cuda.is_available())"
docker compose run --rm isaac-sim nvidia-smi
```

加えて、Isaac GUI 起動 smoke test を行う。

## 7. 段階的な統合テスト

軽い順に広げる。

最小:

- SmolVLA compose でモデルロードして `obs_ready` 待機まで
- Isaac compose で GUI 起動
- 両方から `/workspace/assets/phase4` が見える

短縮:

- `LOOP_STEPS=3 MAX_STEPS=3` で closed-loop
- `N_EPISODES=1` でデモ収集
- `STEPS=2` で学習 forward/backward

本番相当:

- 50 episode デモ収集
- 5000 step 学習
- 300 step closed-loop
- 最終トレイ距離と成功判定を記録

## 8. 既存 script 経由の後方互換確認

方針 B でも、既存の `scripts/phase4/*.sh` を壊さない確認は必要。

最低限:

```bash
bash -n scripts/phase4/run_collect_demos.sh
bash -n scripts/phase4/run_train_smolvla_franka.sh
bash -n scripts/phase4/run_smolvla_server.sh
bash -n scripts/phase4/run_vla_loop_v2.sh
```

可能なら:

- 従来 script 経由で SmolVLA サーバーがモデルロードできる
- 従来 script 経由で Isaac ループが 1 step 進む

## 推奨する作業単位

PR や作業単位を分けるなら、以下の順に切る。

1. テスト短縮用の環境変数対応
2. IPC 世代管理 + action 安全検証
3. デモ収集 waypoint 修正
4. 本番ループ物理条件の同期
5. docker-compose 方針 B 対応 + README 更新
6. 統合テスト結果の記録

この順なら、各修正の効果と失敗原因を切り分けやすい。最初から compose、物理、学習データ、IPC を同時に変えると、失敗時に原因が追いにくくなる。

