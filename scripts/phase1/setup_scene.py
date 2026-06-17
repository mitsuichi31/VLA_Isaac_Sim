"""
Phase 1: Isaac Sim上に卓上環境とFranka Pandaアームを配置するスクリプト
kit/kit --exec で実行する（SimulationApp不要）
"""
import asyncio
import numpy as np
import omni
import omni.timeline

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.robot.manipulators.examples.franka import Franka


async def main():
    # Kitの初期化が完了するまで1フレーム待機
    await omni.kit.app.get_app().next_update_async()

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # 机（作業台）: 幅0.8m × 奥行0.6m × 高さ0.72m
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Table",
            name="table",
            position=np.array([0.4, 0.0, 0.36]),
            scale=np.array([0.8, 0.6, 0.72]),
            color=np.array([0.6, 0.4, 0.2]),
        )
    )

    # Franka Pandaアームを机面の高さに設置
    franka = world.scene.add(
        Franka(
            prim_path="/World/Franka",
            name="franka",
            position=np.array([0.0, 0.0, 0.72]),
        )
    )

    # 片付け対象オブジェクト（ブロック3種）
    objects = [
        ("blue_block",  np.array([0.40,  0.10, 0.77]), np.array([0.0, 0.0, 1.0])),
        ("red_block",   np.array([0.50, -0.10, 0.77]), np.array([1.0, 0.0, 0.0])),
        ("green_block", np.array([0.35, -0.05, 0.77]), np.array([0.0, 1.0, 0.0])),
    ]
    for name, pos, color in objects:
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

    print("=== シーンセットアップ完了 ===")
    print(f"Frankaアーム DOF数: {franka.num_dof}")
    print(f"初期関節角度: {franka.get_joint_positions()}")
    print("GUIウィンドウでシミュレーションを確認してください")


asyncio.ensure_future(main())
