"""
Phase 1: Franka Pandaアームの基本操作スクリプト
kit/kit --exec で実行する（SimulationApp不要）
- シーン構築（机・ブロック3個・仕分けトレイ）
- ホーム → グリッパー開 → ピック姿勢 → 把持 → ホーム の動作シーケンス
"""
import asyncio
import numpy as np
import omni
import omni.timeline

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.examples.franka import Franka

FRANKA_HOME_JOINTS = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])
FRANKA_PICK_JOINTS = np.array([0.0, 0.2, 0.0, -1.8, 0.0, 2.0, 0.785, 0.0, 0.0])
GRIPPER_OPEN  = [0.04, 0.04]
GRIPPER_CLOSE = [0.00, 0.00]


async def main():
    app = omni.kit.app.get_app()
    await app.next_update_async()

    world = World(stage_units_in_meters=1.0)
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

    # Franka Panda
    franka = world.scene.add(
        Franka(
            prim_path="/World/Franka",
            name="franka",
            position=np.array([0.0, 0.0, 0.72]),
        )
    )

    # ブロック3個（青・赤・緑）
    blocks = [
        ("blue_block",  np.array([0.40,  0.10, 0.77]), np.array([0.0, 0.0, 1.0])),
        ("red_block",   np.array([0.50, -0.10, 0.77]), np.array([1.0, 0.0, 0.0])),
        ("green_block", np.array([0.35, -0.05, 0.77]), np.array([0.0, 1.0, 0.0])),
    ]
    for name, pos, color in blocks:
        world.scene.add(
            DynamicCuboid(
                prim_path=f"/World/{name}",
                name=name,
                position=pos,
                scale=np.array([0.05, 0.05, 0.05]),
                size=1.0,
                color=color,
                mass=0.1,
            )
        )

    # 仕分け先トレイ
    world.scene.add(
        FixedCuboid(
            prim_path="/World/SortingTray",
            name="sorting_tray",
            position=np.array([0.65, 0.20, 0.73]),
            scale=np.array([0.15, 0.15, 0.02]),
            color=np.array([0.9, 0.8, 0.1]),
        )
    )

    world.reset()
    omni.timeline.get_timeline_interface().play()

    print("=== Franka Panda 基本制御テスト ===")
    print(f"DOF数: {franka.num_dof}")

    # ウォームアップ（50フレーム）
    for _ in range(50):
        await app.next_update_async()

    # 動作シーケンス
    sequences = [
        ("ホームポジションへ移動",    FRANKA_HOME_JOINTS, 150, None),
        ("グリッパーを開く",           None,               80,  "open"),
        ("ピック姿勢へ移動",           FRANKA_PICK_JOINTS, 150, None),
        ("グリッパーを閉じる（把持）", None,               100, "close"),
        ("ホームポジションへ戻る",     FRANKA_HOME_JOINTS, 150, None),
    ]

    for label, joints, steps, gripper_cmd in sequences:
        print(f"[動作] {label}")
        if joints is not None:
            franka.set_joint_positions(joints)
        if gripper_cmd == "open":
            franka.gripper.apply_action(ArticulationAction(joint_positions=GRIPPER_OPEN))
        elif gripper_cmd == "close":
            franka.gripper.apply_action(ArticulationAction(joint_positions=GRIPPER_CLOSE))
        for _ in range(steps):
            await app.next_update_async()

    print("=== テスト完了 ===")
    print(f"最終関節角度: {franka.get_joint_positions()}")


asyncio.ensure_future(main())
