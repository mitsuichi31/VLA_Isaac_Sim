"""
Phase 4 v2: SmolVLA × Franka 直接関節制御ループ

FK/IK 変換なし。SmolVLA が出力した 9D Franka 関節値を
articulation_controller.apply_action で直接適用する。

IPC: smolvla_server_franka.py と対になる。
  action/joint_cmd.npy → [j0..j6, gripper_l, gripper_r] (rad)
"""
import asyncio
import os
import time
import numpy as np
import carb
import omni
import omni.timeline
import omni.replicator.core as rep
import omni.usd
from pxr import UsdGeom

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.robot.manipulators.examples.franka import Franka

BASE_DIR      = "/workspace/assets/phase4"
OBS_DIR       = os.path.join(BASE_DIR, "obs")
ACTION_DIR    = os.path.join(BASE_DIR, "action")
FLAG_OBS      = os.path.join(BASE_DIR, "flags/obs_ready")
FLAG_ACT      = os.path.join(BASE_DIR, "flags/action_ready")
JOINT_CMD_NPY = os.path.join(ACTION_DIR, "joint_cmd.npy")

ROBOT_BASE_POS = np.array([0.0, 0.0, 0.72])
HOME           = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])

SETTLE_FRAMES  = 15     # rep.orchestrator で物理を進める (app.next_update_async は不可)
LOOP_STEPS     = 300    # 完全タスク (~200ステップ) をカバー
ACTION_TIMEOUT = 60.0


def init_dirs():
    for d in [OBS_DIR, ACTION_DIR, os.path.join(BASE_DIR, "flags")]:
        os.makedirs(d, exist_ok=True)
    for f in [FLAG_OBS, FLAG_ACT]:
        if os.path.exists(f):
            os.remove(f)


def get_eef_pos(stage) -> np.ndarray:
    xc = UsdGeom.XformCache()
    prim = stage.GetPrimAtPath("/World/Franka/panda_hand")
    mat = xc.GetLocalToWorldTransform(prim)
    return np.array(mat.ExtractTranslation())


def write_obs(annotators, franka, step_idx: int):
    for ann, stem in annotators:
        raw = ann.get_data()
        rgba = raw.get("data") if isinstance(raw, dict) else raw
        if rgba is not None and rgba.size > 0:
            np.save(os.path.join(OBS_DIR, f"{stem}.npy"), rgba[:, :, :3].astype(np.uint8))
    # Franka 全関節値 (9D, rad) をそのまま送信
    q = franka.get_joint_positions()
    if q is not None:
        np.save(os.path.join(OBS_DIR, "joint_state.npy"), q.astype(np.float32))
    with open(os.path.join(OBS_DIR, "step.txt"), "w") as f:
        f.write(str(step_idx))
    with open(FLAG_OBS, "w") as f:
        f.write("ready")


async def wait_for_action(app) -> np.ndarray | None:
    deadline = time.time() + ACTION_TIMEOUT
    while not os.path.exists(FLAG_ACT):
        if time.time() > deadline:
            carb.log_error(f"[VLA2] アクション待ちタイムアウト")
            return None
        await app.next_update_async()
    joint_cmd = np.load(JOINT_CMD_NPY)
    os.remove(FLAG_ACT)
    return joint_cmd


async def apply_joint_cmd(franka, joint_cmd: np.ndarray) -> None:
    """SmolVLA が出力した 9D 関節値を直接適用 (IK 不要)"""
    from isaacsim.core.utils.types import ArticulationAction

    arm_q   = joint_cmd[:7].astype(float)
    grip_q  = float(np.clip(joint_cmd[7], 0.0, 0.04))  # 安全クリップ

    controller = franka.get_articulation_controller()
    controller.apply_action(ArticulationAction(
        joint_positions=arm_q,
        joint_indices=np.arange(7),
    ))
    franka.gripper.apply_action(ArticulationAction(
        joint_positions=np.array([grip_q, grip_q])
    ))


def setup_cameras(stage):
    desk_center = (0.40, 0.0, 0.75)
    with rep.new_layer():
        cam_top   = rep.create.camera(position=(0.40, 0.0, 1.50),    look_at=desk_center, name="cam_top_v2")
        cam_front = rep.create.camera(position=(-0.40, -0.50, 1.20), look_at=desk_center, name="cam_front_v2")
    rp_top   = rep.create.render_product(cam_top,   (640, 480))
    rp_front = rep.create.render_product(cam_front, (640, 480))
    rgb_top   = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_top.attach([rp_top])
    rgb_front = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_front.attach([rp_front])
    return [(rgb_top, "cam_top"), (rgb_front, "cam_front")]


async def main():
    carb.log_warn("[VLA2] main() 開始 (直接関節制御 / IK なし)")
    try:
        app = omni.kit.app.get_app()
        await app.next_update_async()

        init_dirs()

        world = World(stage_units_in_meters=1.0)
        world.scene.add_default_ground_plane()
        world.scene.add(FixedCuboid(
            prim_path="/World/Table", name="table",
            position=np.array([0.4, 0.0, 0.36]),
            scale=np.array([0.8, 0.6, 0.72]),
            color=np.array([0.6, 0.4, 0.2]),
        ))
        franka = world.scene.add(Franka(
            prim_path="/World/Franka", name="franka",
            position=ROBOT_BASE_POS,
        ))
        blue_block = world.scene.add(DynamicCuboid(
            prim_path="/World/blue_block", name="blue_block",
            position=np.array([0.40, 0.10, 0.77]),
            scale=np.array([0.05, 0.05, 0.05]),
            size=1.0, color=np.array([0.0, 0.0, 1.0]), mass=0.1,
        ))
        world.scene.add(FixedCuboid(
            prim_path="/World/SortingTray", name="sorting_tray",
            position=np.array([0.65, 0.20, 0.73]),
            scale=np.array([0.15, 0.15, 0.02]),
            color=np.array([0.9, 0.8, 0.1]),
        ))

        world.reset()
        omni.timeline.get_timeline_interface().play()

        carb.log_warn("[VLA2] ウォームアップ (120フレーム)...")
        for _ in range(120):
            await app.next_update_async()
        franka.set_joint_positions(HOME)
        for _ in range(100):
            await app.next_update_async()

        stage = omni.usd.get_context().get_stage()
        annotators = setup_cameras(stage)
        for _ in range(10):
            await app.next_update_async()
        await rep.orchestrator.step_async(rt_subframes=4)

        carb.log_warn(f"[VLA2] === クローズドループ開始 ({LOOP_STEPS} ステップ) ===")
        carb.log_warn("[VLA2] smolvla_server_franka.py が起動していることを確認してください")

        for step in range(LOOP_STEPS):
            eef_pos = get_eef_pos(stage)

            # ブロックとの距離
            try:
                blk, _ = blue_block.get_world_pose()
                blk_dist = float(np.linalg.norm(blk - eef_pos))
            except Exception:
                blk, blk_dist = None, float("nan")

            carb.log_warn(
                f"[VLA2] step {step+1:03d}/{LOOP_STEPS}"
                f"  EEF={np.round(eef_pos, 3)}"
                f"  EEF→blk={blk_dist:.3f}m"
            )

            # 観測を SmolVLA へ送信 (rt_subframes=4 でアームが目標位置に近づく)
            await rep.orchestrator.step_async(rt_subframes=4)
            write_obs(annotators, franka, step)

            # SmolVLA から関節指令受信
            joint_cmd = await wait_for_action(app)
            if joint_cmd is None:
                carb.log_error("[VLA2] アクション取得失敗 → ループ中断")
                break

            carb.log_warn(
                f"[VLA2]   arm={np.round(joint_cmd[:7], 3)}"
                f"  grip={np.round(joint_cmd[7:], 3)}"
            )

            # 関節値を直接適用 (IK 不要)
            await apply_joint_cmd(franka, joint_cmd)

            # 物理安定化 (rep モード後は rep.orchestrator でのみ物理が進む)
            for _ in range(SETTLE_FRAMES):
                await rep.orchestrator.step_async(rt_subframes=1)

        # 最終結果
        carb.log_warn(f"[VLA2] === ループ完了 ===")
        try:
            blk_final, _ = blue_block.get_world_pose()
            tray = np.array([0.65, 0.20, 0.73])
            xy_dist = float(np.linalg.norm(blk_final[:2] - tray[:2]))
            carb.log_warn(f"[VLA2] 青ブロック最終位置: {np.round(blk_final, 3)}")
            carb.log_warn(f"[VLA2] トレイ XY 距離: {xy_dist:.3f} m")
            if xy_dist < 0.12:
                carb.log_warn("[VLA2] ✓ タスク成功")
            else:
                carb.log_warn("[VLA2] △ タスク未完了")
        except Exception:
            pass

    except Exception as e:
        import traceback
        carb.log_error(f"[VLA2] 致命的例外: {e}")
        carb.log_error(traceback.format_exc())


carb.log_warn("[VLA2] スクリプトロード完了 → ensure_future 呼び出し")
asyncio.ensure_future(main())
