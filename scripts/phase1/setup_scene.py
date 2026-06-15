"""
Phase 1: Isaac Sim上に卓上環境とFranka Pandaアームを配置するスクリプト
"""
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False, "renderer": "RaytracedLighting"})

import numpy as np
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.robot.manipulators.examples.franka import Franka
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.nucleus import get_assets_root_path
import carb

def setup_scene():
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # 机（作業台）を配置: 幅0.8m × 奥行0.6m × 高さ0.72m
    table = world.scene.add(
        FixedCuboid(
            prim_path="/World/Table",
            name="table",
            position=np.array([0.4, 0.0, 0.36]),
            scale=np.array([0.8, 0.6, 0.72]),
            color=np.array([0.6, 0.4, 0.2]),
        )
    )

    # Franka Pandaアームを机の端に配置
    assets_root_path = get_assets_root_path()
    if assets_root_path is None:
        carb.log_error("Isaac Sim Assetsのパスが取得できません")
        simulation_app.close()
        return

    franka_asset_path = assets_root_path + "/Isaac/Robots/Franka/franka.usd"
    franka = world.scene.add(
        Franka(
            prim_path="/World/Franka",
            name="franka",
            position=np.array([0.0, 0.0, 0.72]),
        )
    )

    # 片付け対象のオブジェクトを配置
    objects = [
        ("blue_block",  np.array([0.4, 0.1, 0.77]),  np.array([0.0, 0.0, 1.0])),
        ("red_block",   np.array([0.5, -0.1, 0.77]), np.array([1.0, 0.0, 0.0])),
        ("green_block", np.array([0.35, -0.05, 0.77]), np.array([0.0, 1.0, 0.0])),
    ]

    for name, pos, color in objects:
        world.scene.add(
            DynamicCuboid(
                prim_path=f"/World/{name}",
                name=name,
                position=pos,
                scale=np.array([0.05, 0.05, 0.05]),
                color=color,
                mass=0.1,
            )
        )

    # 仕分け箱（FixedCuboid で枠を表現）
    world.scene.add(
        FixedCuboid(
            prim_path="/World/SortingBox",
            name="sorting_box",
            position=np.array([0.65, 0.2, 0.73]),
            scale=np.array([0.15, 0.15, 0.02]),
            color=np.array([0.8, 0.8, 0.2]),
        )
    )

    world.reset()
    print("シーンのセットアップ完了")
    print(f"Frankaアーム関節数: {franka.num_dof}")

    return world, franka

def main():
    world, franka = setup_scene()

    step = 0
    while simulation_app.is_running():
        world.step(render=True)
        if world.is_stopped():
            break
        step += 1
        if step % 100 == 0:
            print(f"Step {step}: running...")

    simulation_app.close()

if __name__ == "__main__":
    main()
