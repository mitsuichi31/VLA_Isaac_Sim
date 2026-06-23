"""
Phase 3: Isaac Sim上に3台の仮想カメラを配置し、シーン画像を取得するスクリプト

カメラ構成:
  cam_top   : 三人称俯瞰（机の真上から真下を向く）
  cam_front : 三人称斜め（デスク全体を斜め上から）
  cam_wrist : 手首視点（Frankaのホーム姿勢手首位置を静的に近似）

カメラ作成に omni.replicator.core を使用（isaacsim.sensors.camera は不要）
"""
import asyncio
import os
import carb
import numpy as np
import omni
import omni.timeline
import omni.replicator.core as rep

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.robot.manipulators.examples.franka import Franka

SAVE_DIR = "/workspace/assets/phase3_capture"
FRANKA_HOME_JOINTS = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])


def save_image(rgb: np.ndarray, stem: str) -> None:
    """(H,W,3) uint8 を .npy と .png で保存。PNG は PIL が無い場合はスキップ。"""
    np.save(os.path.join(SAVE_DIR, f"{stem}.npy"), rgb)
    try:
        from PIL import Image
        Image.fromarray(rgb).save(os.path.join(SAVE_DIR, f"{stem}.png"))
        carb.log_info(f"[Phase3] PNG保存: {stem}.png")
    except ImportError:
        pass


async def main():
    carb.log_warn("[Phase3] main() 開始")
    try:
        app = omni.kit.app.get_app()
        await app.next_update_async()

        os.makedirs(SAVE_DIR, exist_ok=True)
        carb.log_warn(f"[Phase3] 保存先: {SAVE_DIR}")

        world = World(stage_units_in_meters=1.0)
        world.scene.add_default_ground_plane()

        # 机（Phase 1 と同一）
        world.scene.add(FixedCuboid(
            prim_path="/World/Table", name="table",
            position=np.array([0.4, 0.0, 0.36]),
            scale=np.array([0.8, 0.6, 0.72]),
            color=np.array([0.6, 0.4, 0.2]),
        ))

        # Franka Panda
        franka = world.scene.add(Franka(
            prim_path="/World/Franka", name="franka",
            position=np.array([0.0, 0.0, 0.72]),
        ))

        # ブロック3個（青・赤・緑）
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

        # 仕分けトレイ
        world.scene.add(FixedCuboid(
            prim_path="/World/SortingTray", name="sorting_tray",
            position=np.array([0.65, 0.20, 0.73]),
            scale=np.array([0.15, 0.15, 0.02]),
            color=np.array([0.9, 0.8, 0.1]),
        ))

        world.reset()
        omni.timeline.get_timeline_interface().play()
        carb.log_warn("[Phase3] シミュレーション開始")

        # ウォームアップ（物理とレンダリングを安定させる）
        carb.log_warn("[Phase3] ウォームアップ中（120フレーム）...")
        for _ in range(120):
            await app.next_update_async()

        # ホームポジションへ移動
        carb.log_warn("[Phase3] ホームポジションへ移動")
        franka.set_joint_positions(FRANKA_HOME_JOINTS)
        for _ in range(150):
            await app.next_update_async()

        # === replicator APIでカメラ作成 ===
        # look_at を使うので向きの計算が不要
        carb.log_warn("[Phase3] カメラ作成中...")

        # 机の中心を注視点として設定
        desk_center = (0.40, 0.0, 0.75)

        with rep.new_layer():
            cam_top = rep.create.camera(
                position=(0.40, 0.0, 1.50),
                look_at=desk_center,
                name="cam_top",
            )
            cam_front = rep.create.camera(
                position=(-0.40, -0.50, 1.20),
                look_at=desk_center,
                name="cam_front",
            )
            cam_wrist = rep.create.camera(
                position=(0.30, 0.0, 1.10),
                look_at=(0.40, 0.0, 0.72),
                name="cam_wrist",
            )

        # Render product & annotator
        rp_top   = rep.create.render_product(cam_top,   (640, 480))
        rp_front = rep.create.render_product(cam_front, (640, 480))
        rp_wrist = rep.create.render_product(cam_wrist, (640, 480))

        rgb_top   = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_front = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_wrist = rep.AnnotatorRegistry.get_annotator("rgb")

        rgb_top.attach([rp_top])
        rgb_front.attach([rp_front])
        rgb_wrist.attach([rp_wrist])

        carb.log_warn("[Phase3] カメラ設定完了。レンダリング待機...")

        # replicatorのステップを数回踏んでレンダリングを確定させる
        for _ in range(10):
            await app.next_update_async()
        await rep.orchestrator.step_async(rt_subframes=4)

        # === 画像キャプチャ ===
        carb.log_warn(f"[Phase3] 画像キャプチャ → {SAVE_DIR}")
        success = 0
        for annotator, stem in [
            (rgb_top,   "cam_top"),
            (rgb_front, "cam_front"),
            (rgb_wrist, "cam_wrist"),
        ]:
            raw = annotator.get_data()
            # get_data() はバージョンにより ndarray 直接 or dict{"data":...} を返す
            if isinstance(raw, dict):
                rgba = raw.get("data", None)
            elif isinstance(raw, np.ndarray):
                rgba = raw
            else:
                rgba = None

            if rgba is not None and rgba.size > 0:
                rgb = rgba[:, :, :3].astype(np.uint8)
                save_image(rgb, stem)
                carb.log_warn(
                    f"[Phase3] 保存: {stem}  shape={rgb.shape}  "
                    f"min={int(rgb.min())}  max={int(rgb.max())}"
                )
                success += 1
            else:
                carb.log_error(f"[Phase3] 警告: {stem} の画像取得に失敗")

        carb.log_warn(f"[Phase3] 完了: {success}/3")

    except Exception as e:
        import traceback
        carb.log_error(f"[Phase3] 例外発生: {e}")
        carb.log_error(traceback.format_exc())


carb.log_warn("[Phase3] スクリプトロード完了 → ensure_future 呼び出し")
asyncio.ensure_future(main())
