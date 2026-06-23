"""
SO-101 順運動学モジュール (ikpy + 公式 URDF ベース)

公式 URDF: https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf
正規化統計: lerobot/svla_so101_pickplace の meta/stats.json から取得

FK 出力はワークスペースマッピング済み Franka ローカル座標 [m] を返す。
  SO-101 workspace: x[-0.084, 0.324], y[-0.284, 0.284], z[-0.049, 0.374]
  Franka local ws:  x[0.30,  0.70],  y[-0.15,  0.30],  z[0.03,   0.40]
"""

import os
import warnings
import numpy as np

try:
    from ikpy.chain import Chain
    _IKPY_OK = True
except ImportError:
    _IKPY_OK = False

# ── 実データセット統計 (lerobot/svla_so101_pickplace meta/stats.json より) ───
# action keys: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
SO101_ACTION_MEAN = np.array([ 8.02107, -55.96236, 65.25567, 69.18185, -53.41992,  6.84894], dtype=np.float32)
SO101_ACTION_STD  = np.array([44.56301,  36.48509, 29.01199, 13.23810,  17.76442,  8.99904], dtype=np.float32)

# 物理可動域 (URDF joint limits)
SO101_JOINT_LIMITS = [
    (-110.0, 110.0),   # shoulder_pan
    (-100.0,  10.0),   # shoulder_lift
    (  10.0, 100.0),   # elbow_flex
    (  30.0, 100.0),   # wrist_flex
    ( -95.0,  20.0),   # wrist_roll
]

# ── ワークスペースマッピング ────────────────────────────────────────────────
# SO-101 FK 出力範囲 (実 URDF + 実統計 ±2σ 計算済み)
_SO101_WS = {
    "x": (-0.084, 0.324),
    "y": (-0.284, 0.284),
    "z": (-0.049, 0.374),
}
# Franka panda_hand ローカル座標ターゲット範囲
# z は +0.09m (HAND_TO_TIP) オフセット済み:
#   SO-101 gripper_frame_link = 先端位置
#   Franka panda_hand = 先端より 0.09m 上
#   → SO-101 z_min(-0.049) → Franka local z=0.12m (world z=0.84m ≈ pick高さ 0.855m)
#   → SO-101 z_max(0.374)  → Franka local z=0.49m (world z=1.21m, transit高さ)
_FRANKA_WS = {
    "x": (0.30, 0.70),
    "y": (-0.15, 0.30),
    "z": (0.12, 0.49),
}

_URDF_PATH = os.path.join(os.path.dirname(__file__), "so101_new_calib.urdf")
_SO101_CHAIN = None


def _build_chain():
    if not _IKPY_OK:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chain = Chain.from_urdf_file(
            _URDF_PATH,
            base_elements=["base_link"],
            active_links_mask=[False, True, True, True, True, True, False],
        )
    return chain


def _get_chain():
    global _SO101_CHAIN
    if _SO101_CHAIN is None:
        _SO101_CHAIN = _build_chain()
    return _SO101_CHAIN


def _map_workspace(so101_eef: np.ndarray) -> np.ndarray:
    """SO-101 EEF 位置 → Franka ローカル座標 (線形マッピング)"""
    result = np.empty(3, dtype=np.float32)
    for i, axis in enumerate(("x", "y", "z")):
        src_lo, src_hi = _SO101_WS[axis]
        dst_lo, dst_hi = _FRANKA_WS[axis]
        t = (float(so101_eef[i]) - src_lo) / (src_hi - src_lo)
        t = max(0.0, min(1.0, t))
        result[i] = dst_lo + t * (dst_hi - dst_lo)
    return result


def denormalize_action(normalized_action: np.ndarray) -> np.ndarray:
    """正規化済みモデル出力 → 物理単位 (deg / gripper 0-100)"""
    return normalized_action * SO101_ACTION_STD + SO101_ACTION_MEAN


def forward_kinematics(normalized_action: np.ndarray) -> tuple[np.ndarray, float]:
    """
    SmolVLA 出力 (正規化済み 6 値) → Franka ローカル EEF 位置 + グリッパー

    Returns:
        franka_local: np.ndarray shape (3,) — Franka ローカル EEF 位置 [m]
                      (= world_pos - ROBOT_BASE_POS, Lula IK の入力に直接使用可)
        gripper_01:   float — グリッパー開度 0.0 (閉) ～ 1.0 (開)
    """
    phys = denormalize_action(normalized_action)

    gripper_01 = float(np.clip(phys[5] / 100.0, 0.0, 1.0))

    chain = _get_chain()
    if chain is None:
        return np.array([0.40, 0.10, 0.20], dtype=np.float32), gripper_01

    joints_deg = phys[:5]
    for i, (lo, hi) in enumerate(SO101_JOINT_LIMITS):
        joints_deg[i] = np.clip(joints_deg[i], lo, hi)

    joints_rad = np.deg2rad(joints_deg)
    angles = [0.0, *joints_rad.tolist(), 0.0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = chain.forward_kinematics(angles)

    so101_eef = np.array(T[:3, 3], dtype=np.float32)
    franka_local = _map_workspace(so101_eef)
    return franka_local, gripper_01


if __name__ == "__main__":
    print("SO-101 FK テスト (実 URDF + 実統計値)")
    print(f"URDF: {_URDF_PATH}")
    print()

    def _test(label, raw):
        fl, g = forward_kinematics(np.array(raw, dtype=np.float32))
        phys = denormalize_action(np.array(raw, dtype=np.float32))
        print(f"{label}")
        print(f"  raw={raw} → phys(deg)={phys[:5].round(1)}")
        print(f"  Franka local={fl.round(3)}, gripper={g:.2f}")

    _test("SmolVLA=0 (dataset mean)", [0, 0, 0, 0, 0, 0])
    _test("SmolVLA=[0,-1,1,0,0,0]",   [0, -1, 1, 0, 0, 0])
    _test("SmolVLA=[0,+1,-1,0,0,-1]", [0, 1, -1, 0, 0, -1])
