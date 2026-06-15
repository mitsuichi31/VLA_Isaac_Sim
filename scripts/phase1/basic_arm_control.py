"""
Phase 1: Franka Pandaアームの基本操作スクリプト
- 各関節（DOF）の角度指定
- エンドエフェクター（グリッパー）の開閉
- ホームポジション → ピックポジション → 元の位置 の一連の動作テスト
"""
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, DynamicCuboid
from isaacsim.robot.manipulators.examples.franka import Franka
from isaacsim.core.utils.nucleus import get_assets_root_path
import carb

# Franka Pandaのホームポジション関節角度（ラジアン）
FRANKA_HOME_JOINTS = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])

# ピック動作用の関節角度（机上の青ブロック付近）
FRANKA_PICK_JOINTS = np.array([0.0, 0.2, 0.0, -1.8, 0.0, 2.0, 0.785, 0.0, 0.0])


def create_scene(world):
    world.scene.add_default_ground_plane()

    # 机
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Table",
            name="table",
            position=np.array([0.4, 0.0, 0.36]),
            scale=np.array([0.8, 0.6, 0.72]),
            color=np.array([0.6, 0.4, 0.2]),
        )
    )

    # Frankaアーム
    franka = world.scene.add(
        Franka(
            prim_path="/World/Franka",
            name="franka",
            position=np.array([0.0, 0.0, 0.72]),
        )
    )

    # テスト用ブロック
    world.scene.add(
        DynamicCuboid(
            prim_path="/World/TargetBlock",
            name="target_block",
            position=np.array([0.45, 0.0, 0.77]),
            scale=np.array([0.05, 0.05, 0.05]),
            color=np.array([0.0, 0.0, 1.0]),
            mass=0.1,
        )
    )

    return franka


def run_motion_sequence(world, franka):
    """ホーム → グリッパー開 → ピック姿勢 → グリッパー閉 → ホーム の順に動作"""
    sequences = [
        ("ホームポジションへ移動",     FRANKA_HOME_JOINTS, 150),
        ("グリッパーを開く",            None,               60,  "open"),
        ("ピック姿勢へ移動",            FRANKA_PICK_JOINTS, 150),
        ("グリッパーを閉じる（把持）",  None,               80,  "close"),
        ("ホームポジションへ戻る",      FRANKA_HOME_JOINTS, 150),
    ]

    for entry in sequences:
        label = entry[0]
        joints = entry[1]
        duration = entry[2]
        gripper_cmd = entry[3] if len(entry) > 3 else None

        print(f"[動作] {label}")

        if gripper_cmd == "open":
            franka.gripper.open()
        elif gripper_cmd == "close":
            franka.gripper.close()

        if joints is not None:
            franka.set_joint_positions(joints)

        for _ in range(duration):
            world.step(render=True)


def main():
    world = World(stage_units_in_meters=1.0)
    franka = create_scene(world)
    world.reset()

    assets_root = get_assets_root_path()
    if assets_root is None:
        carb.log_error("Isaac Sim Assetsのパスが取得できません")
        simulation_app.close()
        return

    print("=== Franka Panda 基本制御テスト ===")
    print(f"関節数 (DOF): {franka.num_dof}")
    print(f"現在の関節角度: {franka.get_joint_positions()}")

    # ウォームアップ
    for _ in range(50):
        world.step(render=True)

    run_motion_sequence(world, franka)

    print("=== テスト完了 ===")
    print(f"最終関節角度: {franka.get_joint_positions()}")

    # 結果確認のため少し待機
    for _ in range(200):
        world.step(render=True)

    simulation_app.close()


if __name__ == "__main__":
    main()
