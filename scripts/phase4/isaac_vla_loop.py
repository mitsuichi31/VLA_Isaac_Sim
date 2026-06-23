"""
Phase 4: SmolVLA × Franka EEF カルテシアン制御ループ

IPC プロトコル (ファイルベース、smolvla_server.py と共通):
  Isaac Sim → write obs/*.npy → touch flags/obs_ready
  SmolVLA   → SO-101 FK で EEF 位置計算 → write action/eef_cmd.npy → touch flags/action_ready
  Isaac Sim ← eef_cmd = [x, y, z, gripper_01] を読む
            ← ROBOT_BASE_POS + [x,y,z] = 世界座標 EEF ターゲット
            ← Lula IK → Franka 関節値

座標系の考え方:
  smolvla_server が出力する eef_cmd[0:3] は SO-101 ベース相対 EEF 位置。
  Franka も同じテーブル上に置かれ、ベース座標 = ROBOT_BASE_POS と仮定。
  よって target_world = ROBOT_BASE_POS + eef_cmd[0:3] とする。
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
from pxr import UsdGeom, Gf

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.robot.manipulators.examples.franka import Franka

# === IPC ===
BASE_DIR    = "/workspace/assets/phase4"
OBS_DIR     = os.path.join(BASE_DIR, "obs")
ACTION_DIR  = os.path.join(BASE_DIR, "action")
FLAG_OBS    = os.path.join(BASE_DIR, "flags/obs_ready")
FLAG_ACT    = os.path.join(BASE_DIR, "flags/action_ready")
EEF_CMD_NPY = os.path.join(ACTION_DIR, "eef_cmd.npy")

# === シーン定数 ===
ROBOT_BASE_POS = np.array([0.0, 0.0, 0.72])
GRIPPER_DOWN   = np.array([0.0, 1.0, 0.0, 0.0])  # (w,x,y,z) EEF 真下向き
HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])

# === EEF ワークスペース制限 (Franka 到達可能範囲、世界座標) ===
WS_X = (0.15, 0.70)
WS_Y = (-0.40, 0.40)
WS_Z = (0.75, 1.15)

# === EEF 移動制限 (1ステップで許容する最大移動量) ===
MAX_EEF_STEP = 0.03  # 3cm / ステップ

# === グリッパー ===
GRIPPER_OPEN  = 0.04
GRIPPER_CLOSE = 0.0
GRIP_THRESH   = 0.5  # gripper_01 がこの値以上で Open、未満で Close

SETTLE_FRAMES  = 20   # アクション適用後の安定化フレーム数
LOOP_STEPS     = 100
ACTION_TIMEOUT = 60.0


# ── ユーティリティ ────────────────────────────────────────────────────


def init_dirs():
    for d in [OBS_DIR, ACTION_DIR, os.path.join(BASE_DIR, "flags")]:
        os.makedirs(d, exist_ok=True)
    for f in [FLAG_OBS, FLAG_ACT]:
        if os.path.exists(f):
            os.remove(f)


def get_eef_pos(stage) -> np.ndarray:
    """panda_hand のワールド座標を返す"""
    xc = UsdGeom.XformCache()
    prim = stage.GetPrimAtPath("/World/Franka/panda_hand")
    mat = xc.GetLocalToWorldTransform(prim)
    return np.array(mat.ExtractTranslation())


def write_obs(annotators, franka, step_idx: int, eef_pos: np.ndarray):
    for ann, stem in annotators:
        raw = ann.get_data()
        rgba = raw.get("data") if isinstance(raw, dict) else raw
        if rgba is not None and rgba.size > 0:
            rgb = rgba[:, :, :3].astype(np.uint8)
            np.save(os.path.join(OBS_DIR, f"{stem}.npy"), rgb)
    joints = franka.get_joint_positions()
    np.save(os.path.join(OBS_DIR, "joint_state.npy"), joints.astype(np.float32))
    np.save(os.path.join(OBS_DIR, "eef_pos.npy"), eef_pos.astype(np.float32))
    with open(os.path.join(OBS_DIR, "step.txt"), "w") as f:
        f.write(str(step_idx))
    with open(FLAG_OBS, "w") as f:
        f.write("ready")


async def wait_for_action(app) -> np.ndarray | None:
    """flags/action_ready が立つまで待ち、eef_cmd.npy を読んで返す"""
    deadline = time.time() + ACTION_TIMEOUT
    while not os.path.exists(FLAG_ACT):
        if time.time() > deadline:
            carb.log_error(f"[VLA] アクション待ちタイムアウト ({ACTION_TIMEOUT}s)")
            return None
        await app.next_update_async()
    eef_cmd = np.load(EEF_CMD_NPY)
    os.remove(FLAG_ACT)
    return eef_cmd


def setup_cameras(stage):
    desk_center = (0.40, 0.0, 0.75)
    with rep.new_layer():
        cam_top   = rep.create.camera(position=(0.40, 0.0, 1.50),    look_at=desk_center, name="cam_top")
        cam_front = rep.create.camera(position=(-0.40, -0.50, 1.20), look_at=desk_center, name="cam_front")

    # 手首カメラ: panda_hand の子 USD プリムとして動的追従
    wrist_path = "/World/Franka/panda_hand/wrist_cam"
    cam_prim = UsdGeom.Camera.Define(stage, wrist_path)
    xf = UsdGeom.Xformable(cam_prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.12))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(90, 0, 0))

    rp_top   = rep.create.render_product(cam_top,    (640, 480))
    rp_front = rep.create.render_product(cam_front,  (640, 480))
    rp_wrist = rep.create.render_product(wrist_path, (640, 480))

    rgb_top   = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_top.attach([rp_top])
    rgb_front = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_front.attach([rp_front])
    rgb_wrist = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_wrist.attach([rp_wrist])

    return [(rgb_top, "cam_top"), (rgb_front, "cam_front"), (rgb_wrist, "cam_wrist")]


# ── EEF ターゲット → IK → 関節適用 ──────────────────────────────────────


async def apply_eef_target(franka, art_ik, eef_cmd: np.ndarray,
                            current_eef: np.ndarray, gripper_q: float) -> tuple:
    """
    smolvla_server が出力した EEF コマンドを Lula IK 経由で適用。

    eef_cmd = [x, y, z, gripper_01]:
      [x, y, z] : SO-101 ベース相対 EEF 目標位置 (m)
      gripper_01 : 0.0 = 閉, 1.0 = 開

    座標変換:
      target_world = ROBOT_BASE_POS + eef_cmd[:3]
      pos_local    = target_world - ROBOT_BASE_POS = eef_cmd[:3]

    Returns: (新しい EEF 位置, 新しい gripper_q)
    """
    from isaacsim.core.utils.types import ArticulationAction

    # SO-101 EEF 目標 → Franka ローカル座標 (ベース相対)
    target_local = eef_cmd[:3].astype(float)

    # 1ステップ当たりの移動量を制限
    current_local = current_eef - ROBOT_BASE_POS
    delta = target_local - current_local
    dist = np.linalg.norm(delta)
    if dist > MAX_EEF_STEP:
        target_local = current_local + delta * (MAX_EEF_STEP / dist)
        carb.log_warn(f"[VLA]   EEF jump clipped: {dist:.3f}m → {MAX_EEF_STEP:.3f}m")

    # ワークスペース制限 (世界座標)
    target_world = ROBOT_BASE_POS + target_local
    target_world[0] = np.clip(target_world[0], *WS_X)
    target_world[1] = np.clip(target_world[1], *WS_Y)
    target_world[2] = np.clip(target_world[2], *WS_Z)
    target_local = target_world - ROBOT_BASE_POS

    # グリッパー制御
    gripper_01 = float(eef_cmd[3]) if len(eef_cmd) > 3 else 0.5
    new_gripper = GRIPPER_OPEN if gripper_01 >= GRIP_THRESH else GRIPPER_CLOSE

    # Lula IK
    action_ik, ok = art_ik.compute_inverse_kinematics(
        target_position=target_local,
        target_orientation=GRIPPER_DOWN,
    )

    if not (ok and action_ik.joint_positions is not None):
        carb.log_warn(f"[VLA] IK 失敗 target_local={np.round(target_local, 3)}")
        return current_eef, gripper_q

    arm_q = np.array(action_ik.joint_positions[:7], dtype=float)
    controller = franka.get_articulation_controller()
    controller.apply_action(ArticulationAction(
        joint_positions=arm_q,
        joint_indices=np.arange(7),
    ))
    franka.gripper.apply_action(ArticulationAction(
        joint_positions=np.array([new_gripper, new_gripper])
    ))
    return target_world, new_gripper


# ── メイン ───────────────────────────────────────────────────────────


async def main():
    carb.log_warn("[VLA] main() 開始 (SO-101 FK → Lula IK → Franka)")
    try:
        app = omni.kit.app.get_app()
        await app.next_update_async()

        init_dirs()

        # ── シーン構築 ──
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
        for name, pos, col in [
            ("red_block",   np.array([0.50, -0.10, 0.77]), np.array([1.0, 0.0, 0.0])),
            ("green_block", np.array([0.35, -0.05, 0.77]), np.array([0.0, 1.0, 0.0])),
        ]:
            world.scene.add(DynamicCuboid(
                prim_path=f"/World/{name}", name=name,
                position=pos, scale=np.array([0.05, 0.05, 0.05]),
                size=1.0, color=col, mass=0.1,
            ))
        world.scene.add(FixedCuboid(
            prim_path="/World/SortingTray", name="sorting_tray",
            position=np.array([0.65, 0.20, 0.73]),
            scale=np.array([0.15, 0.15, 0.02]),
            color=np.array([0.9, 0.8, 0.1]),
        ))

        world.reset()
        omni.timeline.get_timeline_interface().play()

        carb.log_warn("[VLA] ウォームアップ (120フレーム)...")
        for _ in range(120):
            await app.next_update_async()

        franka.set_joint_positions(HOME)
        carb.log_warn("[VLA] ホーム安定化 (100フレーム)...")
        for _ in range(100):
            await app.next_update_async()

        # ── IK ソルバー ──
        try:
            from isaacsim.robot_motion.motion_generation import (
                LulaKinematicsSolver, ArticulationKinematicsSolver,
                load_supported_lula_kinematics_solver_config,
            )
            ik_cfg = load_supported_lula_kinematics_solver_config("Franka")
            lula   = LulaKinematicsSolver(**ik_cfg)
            art_ik = ArticulationKinematicsSolver(
                robot_articulation=franka,
                kinematics_solver=lula,
                end_effector_frame_name="panda_hand",
            )
            carb.log_warn("[VLA] Lula IK ソルバー初期化完了")
        except Exception as e:
            carb.log_error(f"[VLA] IK 初期化失敗: {e}")
            return

        # ── カメラ ──
        stage = omni.usd.get_context().get_stage()
        annotators = setup_cameras(stage)
        carb.log_warn("[VLA] カメラ設定完了")
        for _ in range(10):
            await app.next_update_async()
        await rep.orchestrator.step_async(rt_subframes=4)

        # ── 制御ループ ──
        gripper_q = GRIPPER_OPEN
        carb.log_warn(f"[VLA] === クローズドループ開始 ({LOOP_STEPS} ステップ) ===")
        carb.log_warn("[VLA] smolvla_server.py が起動していることを確認してください")
        carb.log_warn("[VLA] ← SO-101 FK → EEF 位置 → Lula IK → Franka 制御")

        for step in range(LOOP_STEPS):
            eef_pos = get_eef_pos(stage)

            # 観測を書き出し SmolVLA へ送信
            await rep.orchestrator.step_async(rt_subframes=2)
            write_obs(annotators, franka, step, eef_pos)

            try:
                blk, _ = blue_block.get_world_pose()
                blk_eef_dist = np.linalg.norm(blk - eef_pos)
            except Exception:
                blk, blk_eef_dist = None, float("nan")

            carb.log_warn(
                f"[VLA] step {step+1:03d}/{LOOP_STEPS}"
                f"  EEF={np.round(eef_pos, 3)}"
                f"  gripper={gripper_q:.2f}"
                f"  EEF→blk={blk_eef_dist:.3f}m"
            )

            # SmolVLA からアクション受信 (eef_cmd = [x, y, z, gripper_01])
            eef_cmd = await wait_for_action(app)
            if eef_cmd is None:
                carb.log_error("[VLA] アクション取得失敗、ループ中断")
                break

            carb.log_warn(
                f"[VLA]   eef_cmd=[{eef_cmd[0]:.3f}, {eef_cmd[1]:.3f}, {eef_cmd[2]:.3f}] "
                f"gripper_01={eef_cmd[3]:.2f}"
            )

            # EEF ターゲット → Lula IK → Franka 関節適用
            eef_pos, gripper_q = await apply_eef_target(
                franka, art_ik, eef_cmd, eef_pos, gripper_q
            )

            # 物理安定化
            for _ in range(SETTLE_FRAMES):
                await app.next_update_async()

        # 最終結果
        carb.log_warn(f"[VLA] === ループ完了 ({LOOP_STEPS} ステップ) ===")
        try:
            blk_final, _ = blue_block.get_world_pose()
            tray = np.array([0.65, 0.20, 0.73])
            xy_dist = float(np.linalg.norm(blk_final[:2] - tray[:2]))
            carb.log_warn(f"[VLA] 青ブロック最終位置: {np.round(blk_final, 3)}")
            carb.log_warn(f"[VLA] トレイ XY 距離: {xy_dist:.3f} m")
            if xy_dist < 0.12:
                carb.log_warn("[VLA] ✓ タスク成功")
            else:
                carb.log_warn("[VLA] △ タスク未完了")
        except Exception:
            pass

    except Exception as e:
        import traceback
        carb.log_error(f"[VLA] 致命的例外: {e}")
        carb.log_error(traceback.format_exc())


carb.log_warn("[VLA] スクリプトロード完了 → ensure_future 呼び出し")
asyncio.ensure_future(main())
