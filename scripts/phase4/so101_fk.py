"""
SO-101 順運動学モジュール (ikpy ベース)

SO-ARM100 オープンソース設計に基づく近似 DH パラメータを使用。
実機の計測値が得られた場合はリンク長を更新すること。

参考: https://github.com/TheRobotStudio/SO-ARM100

関節定義 (smolvla_base 学習データ準拠):
  action[0] → shoulder_pan  (deg, Z軸回転)
  action[1] → shoulder_lift (deg, Y軸回転)
  action[2] → elbow_flex    (deg, Y軸回転)
  action[3] → wrist_flex    (deg, Y軸回転)
  action[4] → wrist_roll    (deg, X軸回転)
  action[5] → gripper       (0–100 範囲)

smolvla_base 学習データの正規化統計 (推定値 — 実データで要キャリブレーション):
  各関節の mean/std は SO-101 ピック&プレースデモから推定。
  dataset_stats が入手できれば SO101_ACTION_MEAN/STD を置き換えること。
"""

import numpy as np

try:
    from ikpy.chain import Chain
    from ikpy.link import OriginLink, URDFLink
    _IKPY_OK = True
except ImportError:
    _IKPY_OK = False

# ── リンク長 (m) ── SO-ARM100 設計から近似 ──────────────────────────────
H_BASE = 0.076   # ベース高さ (ショルダー関節まで)
L_UPPER = 0.148  # 上腕 (ショルダー→エルボー)
L_FORE  = 0.148  # 前腕 (エルボー→リスト)
L_WRIST = 0.053  # リスト区間 (リスト→ハンド)
L_GRIP  = 0.082  # グリッパー先端まで

# ── 正規化統計 (推定値) ─────────────────────────────────────────────────
# smolvla_base: NormalizationMode.MEAN_STD — 実データで要キャリブレーション
# shoulder_lift: 机上作業では多くの場合 -60°付近で運用
SO101_ACTION_MEAN = np.array([ 0.0, -60.0, 90.0,  0.0,  0.0, 50.0], dtype=np.float32)
SO101_ACTION_STD  = np.array([45.0,  30.0, 30.0, 45.0, 60.0, 30.0], dtype=np.float32)


def _build_chain() -> "Chain | None":
    if not _IKPY_OK:
        return None
    return Chain(
        name="so101",
        links=[
            OriginLink(),
            URDFLink(
                name="shoulder_pan",
                origin_translation=[0.0, 0.0, H_BASE],
                origin_orientation=[0.0, 0.0, 0.0],
                rotation=[0.0, 0.0, 1.0],
                bounds=(-np.pi, np.pi),
            ),
            URDFLink(
                name="shoulder_lift",
                origin_translation=[0.0, 0.0, 0.0],
                origin_orientation=[0.0, 0.0, 0.0],
                rotation=[0.0, 1.0, 0.0],
                bounds=(-np.pi / 2, np.pi / 2),
            ),
            URDFLink(
                name="elbow_flex",
                origin_translation=[L_UPPER, 0.0, 0.0],
                origin_orientation=[0.0, 0.0, 0.0],
                rotation=[0.0, 1.0, 0.0],
                bounds=(-np.pi, np.pi),
            ),
            URDFLink(
                name="wrist_flex",
                origin_translation=[L_FORE, 0.0, 0.0],
                origin_orientation=[0.0, 0.0, 0.0],
                rotation=[0.0, 1.0, 0.0],
                bounds=(-np.pi / 2, np.pi / 2),
            ),
            URDFLink(
                name="wrist_roll",
                origin_translation=[L_WRIST, 0.0, 0.0],
                origin_orientation=[0.0, 0.0, 0.0],
                rotation=[1.0, 0.0, 0.0],
                bounds=(-np.pi, np.pi),
            ),
            URDFLink(
                name="end_effector",
                origin_translation=[L_GRIP, 0.0, 0.0],
                origin_orientation=[0.0, 0.0, 0.0],
                rotation=[0.0, 0.0, 0.0],  # 固定 (joint なし)
                bounds=None,
            ),
        ],
    )


_SO101_CHAIN = None


def _get_chain():
    global _SO101_CHAIN
    if _SO101_CHAIN is None:
        _SO101_CHAIN = _build_chain()
    return _SO101_CHAIN


def denormalize_action(normalized_action: np.ndarray) -> np.ndarray:
    """
    MEAN_STD 逆正規化: 正規化済みモデル出力 → 物理単位 (deg, deg, ..., 0-100)
    dataset_stats が不明なため推定値を使用。精度は限定的。
    """
    return normalized_action * SO101_ACTION_STD + SO101_ACTION_MEAN


def forward_kinematics(normalized_action: np.ndarray) -> tuple[np.ndarray, float]:
    """
    SmolVLA 出力 (正規化済み 6 値) → SO-101 EEF 位置 + グリッパー

    Returns:
        eef_pos: np.ndarray shape (3,) — SO-101 ベース相対 EEF 位置 [m]
        gripper_01: float — グリッパー開度 0.0 (閉) ～ 1.0 (開)
    """
    chain = _get_chain()
    phys = denormalize_action(normalized_action)

    # 関節角をラジアンへ変換 (index 0-4)
    joints_rad = np.deg2rad(phys[:5])
    gripper_01 = float(np.clip(phys[5] / 100.0, 0.0, 1.0))

    if chain is None:
        # ikpy が使えない場合は零ベクトルを返す (フォールバック)
        return np.zeros(3, dtype=np.float32), gripper_01

    # ikpy: [OriginLink, joint1..5, EEF_fixed] = 7 要素
    angles = [0.0, *joints_rad.tolist(), 0.0]
    T = chain.forward_kinematics(angles)
    eef_pos = np.array(T[:3, 3], dtype=np.float32)
    return eef_pos, gripper_01
