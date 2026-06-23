"""
Phase 4: VLA × Isaac Sim クローズドループ制御

SmolVLA の推論結果をフランカアームに逐次適用する自律行動ループ。

IPC プロトコル (ファイルベース):
  Isaac Sim → write obs/*.npy → touch flags/obs_ready
  SmolVLA   → write action/delta.npy → touch flags/action_ready
  Isaac Sim → read delta.npy → apply → rm flags/action_ready → next step

手首カメラ: panda_hand USD プリムの子として配置 → アーム追従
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

BASE_DIR   = "/workspace/assets/phase4"
OBS_DIR    = os.path.join(BASE_DIR, "obs")
ACTION_DIR = os.path.join(BASE_DIR, "action")
FLAG_OBS   = os.path.join(BASE_DIR, "flags/obs_ready")
FLAG_ACT   = os.path.join(BASE_DIR, "flags/action_ready")

FRANKA_HOME_JOINTS = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])
ACTION_SCALE  = 0.05   # SmolVLA デルタのスケール係数
MAX_DELTA     = 0.1    # 1ステップあたり最大関節変化 [rad]
LOOP_STEPS    = 50     # 制御ループ繰り返し回数
SETTLE_FRAMES = 15     # アクション適用後の物理安定フレーム数
ACTION_TIMEOUT = 60.0  # SmolVLA からのアクション待ちタイムアウト [s]

# Franka 関節可動範囲 [rad]
JOINT_LIMITS = np.array([
    [-2.8973,  2.8973],
    [-1.7628,  1.7628],
    [-2.8973,  2.8973],
    [-3.0718, -0.0698],
    [-2.8973,  2.8973],
    [-0.0175,  3.7525],
    [-2.8973,  2.8973],
])


def init_dirs():
    for d in [OBS_DIR, ACTION_DIR, os.path.join(BASE_DIR, "flags")]:
        os.makedirs(d, exist_ok=True)
    for f in [FLAG_OBS, FLAG_ACT]:
        if os.path.exists(f):
            os.remove(f)


def write_obs(annotators, joint_positions, step_idx):
    for ann, stem in annotators:
        raw = ann.get_data()
        rgba = raw.get("data") if isinstance(raw, dict) else raw
        if rgba is not None and rgba.size > 0:
            rgb = rgba[:, :, :3].astype(np.uint8)
            np.save(os.path.join(OBS_DIR, f"{stem}.npy"), rgb)
    np.save(os.path.join(OBS_DIR, "joint_state.npy"), joint_positions.astype(np.float32))
    with open(os.path.join(OBS_DIR, "step.txt"), "w") as f:
        f.write(str(step_idx))
    with open(FLAG_OBS, "w") as f:
        f.write("ready")


async def wait_for_action(app):
    deadline = time.time() + ACTION_TIMEOUT
    while not os.path.exists(FLAG_ACT):
        if time.time() > deadline:
            carb.log_error(f"[Phase4] アクション待ちタイムアウト ({ACTION_TIMEOUT}s)")
            return None
        await app.next_update_async()
    delta = np.load(os.path.join(ACTION_DIR, "delta.npy"))
    os.remove(FLAG_ACT)
    return delta


def apply_action(franka, delta):
    current = franka.get_joint_positions()
    if current is None:
        carb.log_error("[Phase4] 関節位置の取得に失敗")
        return None
    new_pos = current.copy()
    d = np.clip(delta[:6] * ACTION_SCALE, -MAX_DELTA, MAX_DELTA)
    new_pos[:6] += d
    for i in range(7):
        new_pos[i] = np.clip(new_pos[i], JOINT_LIMITS[i, 0], JOINT_LIMITS[i, 1])
    franka.set_joint_positions(new_pos)
    return new_pos


def setup_wrist_camera_on_hand(stage):
    """panda_hand の子 USD プリムとして手首カメラを作成（アーム追従）"""
    wrist_cam_path = "/World/Franka/panda_hand/wrist_cam"
    cam_prim = UsdGeom.Camera.Define(stage, wrist_cam_path)
    xform = UsdGeom.Xformable(cam_prim)
    xform.ClearXformOpOrder()
    # panda_hand 座標系: Z が指先方向、Y が上。手の先方向へ 5cm オフセットし下向きに傾ける
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.12))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(90, 0, 0))
    return wrist_cam_path


async def main():
    carb.log_warn("[Phase4] main() 開始")
    try:
        app = omni.kit.app.get_app()
        await app.next_update_async()

        init_dirs()
        carb.log_warn(f"[Phase4] 共有ディレクトリ初期化: {BASE_DIR}")

        # --- シーン構築 ---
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
            position=np.array([0.0, 0.0, 0.72]),
        ))

        for name, pos, color in [
            ("blue_block",  np.array([0.40,  0.10, 0.77]), np.array([0.0, 0.0, 1.0])),
            ("red_block",   np.array([0.50, -0.10, 0.77]), np.array([1.0, 0.0, 0.0])),
            ("green_block", np.array([0.35, -0.05, 0.77]), np.array([0.0, 1.0, 0.0])),
        ]:
            world.scene.add(DynamicCuboid(
                prim_path=f"/World/{name}", name=name,
                position=pos, scale=np.array([0.05, 0.05, 0.05]),
                size=1.0, color=color, mass=0.1,
            ))

        world.scene.add(FixedCuboid(
            prim_path="/World/SortingTray", name="sorting_tray",
            position=np.array([0.65, 0.20, 0.73]),
            scale=np.array([0.15, 0.15, 0.02]),
            color=np.array([0.9, 0.8, 0.1]),
        ))

        world.reset()
        omni.timeline.get_timeline_interface().play()

        carb.log_warn("[Phase4] ウォームアップ中 (120フレーム)...")
        for _ in range(120):
            await app.next_update_async()

        franka.set_joint_positions(FRANKA_HOME_JOINTS)
        carb.log_warn("[Phase4] ホームポジションへ移動 (150フレーム)...")
        for _ in range(150):
            await app.next_update_async()

        # --- カメラ設定 ---
        stage = omni.usd.get_context().get_stage()
        desk_center = (0.40, 0.0, 0.75)

        with rep.new_layer():
            cam_top   = rep.create.camera(position=(0.40, 0.0, 1.50),    look_at=desk_center,          name="cam_top")
            cam_front = rep.create.camera(position=(-0.40, -0.50, 1.20), look_at=desk_center,          name="cam_front")

        # 手首カメラは panda_hand の子 USD プリムとして作成
        wrist_cam_path = setup_wrist_camera_on_hand(stage)
        carb.log_warn(f"[Phase4] 手首カメラ: {wrist_cam_path}")

        rp_top   = rep.create.render_product(cam_top,        (640, 480))
        rp_front = rep.create.render_product(cam_front,      (640, 480))
        rp_wrist = rep.create.render_product(wrist_cam_path, (640, 480))

        rgb_top   = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_top.attach([rp_top])
        rgb_front = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_front.attach([rp_front])
        rgb_wrist = rep.AnnotatorRegistry.get_annotator("rgb"); rgb_wrist.attach([rp_wrist])

        annotators = [
            (rgb_top,   "cam_top"),
            (rgb_front, "cam_front"),
            (rgb_wrist, "cam_wrist"),
        ]

        carb.log_warn("[Phase4] カメラ設定完了。レンダリング安定化...")
        for _ in range(10):
            await app.next_update_async()
        await rep.orchestrator.step_async(rt_subframes=4)

        carb.log_warn(f"[Phase4] === クローズドループ開始 ({LOOP_STEPS} ステップ) ===")
        carb.log_warn("[Phase4] SmolVLA サーバーが起動していることを確認してください")

        # --- メイン制御ループ ---
        for step in range(LOOP_STEPS):
            carb.log_warn(f"[Phase4] --- ステップ {step + 1}/{LOOP_STEPS} ---")

            # レンダリング確定後に観測取得
            await rep.orchestrator.step_async(rt_subframes=2)
            joints = franka.get_joint_positions()
            write_obs(annotators, joints, step)
            carb.log_warn(f"[Phase4] 観測保存完了 → SmolVLA 待機 (関節={np.round(joints[:4], 2)}...)")

            # SmolVLA からアクション受信
            delta = await wait_for_action(app)
            if delta is None:
                carb.log_error("[Phase4] アクション取得失敗、ループ中断")
                break

            carb.log_warn(f"[Phase4] アクション受信: {np.round(delta, 3)}")

            # アクション適用
            new_joints = apply_action(franka, delta)
            if new_joints is not None:
                carb.log_warn(f"[Phase4] 関節更新 → {np.round(new_joints[:6], 3)}")

            # 物理安定化
            for _ in range(SETTLE_FRAMES):
                await app.next_update_async()

        carb.log_warn(f"[Phase4] === クローズドループ完了 ({LOOP_STEPS} ステップ) ===")

    except Exception as e:
        import traceback
        carb.log_error(f"[Phase4] 例外発生: {e}")
        carb.log_error(traceback.format_exc())


carb.log_warn("[Phase4] スクリプトロード完了 → ensure_future 呼び出し")
asyncio.ensure_future(main())
