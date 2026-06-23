"""
Phase 4: IK ベースのピック&プレース (リトライループ版)

Lula ArticulationKinematicsSolver で APPROACH / PICK / PLACE 各ウェイポイントの
関節角度を逆運動学から自動計算する。IK 失敗時はハードコード値にフォールバック。

繰り返し試行:
  - 試行完了後、ブロックとロボットを初期位置へリセットして自動リトライ
  - ホスト側で  touch scripts/phase4/run_trigger  を実行すると即時次の試行へ
  - 30秒経過でも自動リトライ

グリッパー真下向き姿勢 (EEF Z → 世界 [0,0,-1]) を Lula 四元数 (w,x,y,z) で指定:
  X 軸周り 180°回転 → (0, 1, 0, 0)
"""
import asyncio
import math
import os
import numpy as np
import carb
import omni
import omni.timeline
import omni.replicator.core as rep  # carb を使う --exec スクリプトでは必須

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.robot.manipulators.examples.franka import Franka

# === シーン定数 ===
BLUE_BLOCK_POS = np.array([0.40,  0.10, 0.77])
TRAY_POS       = np.array([0.65,  0.20, 0.73])
ROBOT_BASE_POS = np.array([0.0,   0.0,  0.72])

# ブロック表面 z: テーブル上面 0.720 + ブロック半辺 0.025 = 0.745
BLOCK_Z     = 0.745
# panda_hand 原点 → 指先までのオフセット (Franka 実測 ≈ 0.105 m)
HAND_TO_TIP = 0.090

# グリッパー真下向き四元数 (w, x, y, z): X 軸周り 180° → EEF Z = world [0,0,-1]
GRIPPER_DOWN = np.array([0.0, 1.0, 0.0, 0.0])

HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])

# リトライ設定
TRIGGER_FILE      = "/workspace/scripts/phase4/run_trigger"
AUTO_RETRY_FRAMES = 1800  # ~30秒 (60 fps 想定)

_last_trigger_mtime = 0.0  # 処理済みトリガーの mtime (削除できない場合の代替判定)


# ── ユーティリティ ────────────────────────────────────────────────────


def ease(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


async def move_to(app, franka, target: np.ndarray, steps: int = 80, label: str = "") -> None:
    src = franka.get_joint_positions()
    if src is None:
        src = target.copy()
    if label:
        carb.log_warn(f"[PP] {label}")
    for i in range(steps):
        alpha = ease(i / max(steps - 1, 1))
        franka.set_joint_positions(src + (target - src) * alpha)
        await app.next_update_async()


async def settle(app, frames: int = 30) -> None:
    for _ in range(frames):
        await app.next_update_async()


async def move_to_gripping(app, franka, target: np.ndarray,
                            steps: int = 100, label: str = "") -> None:
    """アーム・グリッパーともに apply_action (PD ドライブ) のみで動かす。
    set_joint_positions はキネマティック（物理無視）でグリッパー把持力をゼロにするため
    ここでは一切使用しない。アームの default stiffness は十分高く、精度も問題ない。"""
    from isaacsim.core.utils.types import ArticulationAction
    src = franka.get_joint_positions()
    if src is None:
        src = target.copy()
    if label:
        carb.log_warn(f"[PP] {label}")
    grip_q = float(target[7])
    grip_action = ArticulationAction(joint_positions=np.array([grip_q, grip_q]))
    controller = franka.get_articulation_controller()
    arm_indices = np.arange(7)
    for i in range(steps):
        alpha = ease(i / max(steps - 1, 1))
        arm_q = src[:7] + (target[:7] - src[:7]) * alpha
        # アーム7軸: PD ドライブ目標 (kinematic 不使用 → グリッパー状態を乱さない)
        controller.apply_action(ArticulationAction(
            joint_positions=arm_q,
            joint_indices=arm_indices,
        ))
        # グリッパー: 物理ドライブ把持力を毎フレーム供給
        franka.gripper.apply_action(grip_action)
        await app.next_update_async()


async def settle_gripping(app, franka, grip_q: float = 0.0, frames: int = 30) -> None:
    """把持を維持しながら物理を安定させる。"""
    from isaacsim.core.utils.types import ArticulationAction
    grip_action = ArticulationAction(joint_positions=np.array([grip_q, grip_q]))
    for _ in range(frames):
        franka.gripper.apply_action(grip_action)
        await app.next_update_async()


def log_eef(label: str, blue_block=None) -> None:
    """panda_hand / finger のワールド座標を carb ログへ出力"""
    try:
        from pxr import UsdGeom
        stage = omni.usd.get_context().get_stage()
        xc = UsdGeom.XformCache()

        def wp(path):
            return np.array(xc.GetLocalToWorldTransform(
                stage.GetPrimAtPath(path)).ExtractTranslation())

        hand = wp("/World/Franka/panda_hand")
        lf   = wp("/World/Franka/panda_leftfinger")
        rf   = wp("/World/Franka/panda_rightfinger")
        carb.log_warn(f"[PP] [{label}] panda_hand: {np.round(hand, 3)}")
        carb.log_warn(f"[PP] [{label}] 左指先:     {np.round(lf, 3)}")
        carb.log_warn(f"[PP] [{label}] 右指先:     {np.round(rf, 3)}")
        if blue_block is not None:
            blk, _ = blue_block.get_world_pose()
            carb.log_warn(f"[PP] [{label}] ブロック:   {np.round(blk, 3)}")
            carb.log_warn(f"[PP] [{label}] hand→blk:   {np.round(blk - hand, 3)}")
    except Exception as e:
        carb.log_warn(f"[PP] [{label}] EEF診断スキップ: {e}")


async def wait_for_trigger_or_timeout(app, max_frames: int) -> bool:
    """TRIGGER_FILE が現れるまで待機。検出なら True、タイムアウトなら False を返す。
    削除権限がない場合は mtime で「処理済み」を判定する。"""
    global _last_trigger_mtime
    for _ in range(max_frames):
        if os.path.exists(TRIGGER_FILE):
            mtime = os.path.getmtime(TRIGGER_FILE)
            if mtime > _last_trigger_mtime:
                _last_trigger_mtime = mtime
                try:
                    os.remove(TRIGGER_FILE)
                except OSError:
                    pass  # 削除できなくても mtime で識別済みとして扱う
                return True
        await app.next_update_async()
    return False


async def reset_scene(app, world, franka) -> None:
    """world.reset() で全オブジェクトを初期位置へ戻し、ロボットをホームへ移動。"""
    carb.log_warn("[PP] --- シーンリセット中 ---")
    world.reset()
    omni.timeline.get_timeline_interface().play()
    await app.next_update_async()
    franka.set_joint_positions(HOME)
    carb.log_warn("[PP] ホームポジション安定化 (100フレーム)...")
    await settle(app, 100)
    carb.log_warn("[PP] --- シーンリセット完了 ---")


# ── 1回のピック&プレース試行 ──────────────────────────────────────────


async def run_attempt(app, franka, blue_block,
                      APPROACH, PICK_OPEN, PICK_CLOSED,
                      LIFT, TRANSIT, PLACE_ABOVE, PLACE_DOWN, PLACE_OPEN) -> None:
    carb.log_warn("[PP] === ピック&プレース開始 ===")

    await move_to(app, franka, APPROACH,    steps=100, label="Step 1: アプローチ")
    await settle(app, 30)
    log_eef("APPROACH")

    await move_to(app, franka, PICK_OPEN,   steps=80,  label="Step 2: 把持位置へ下降")
    await settle(app, 40)
    log_eef("PICK_OPEN", blue_block)

    # Step 3: グリッパーを apply_action のみで閉じる（kinematic set 不使用 → 突き抜け防止）
    carb.log_warn("[PP] Step 3: グリッパー閉 (物理把持)")
    await settle_gripping(app, franka, grip_q=0.0, frames=200)
    try:
        q = franka.get_joint_positions()
        if q is not None:
            carb.log_warn(f"[PP] Step3後 グリッパー関節: L={q[7]:.4f} R={q[8]:.4f}")
            carb.log_warn(f"[PP]   → 0.0=突き抜け / 0.025=正常接触 / 0.04=未閉鎖")
        blk_pos, _ = blue_block.get_world_pose()
        carb.log_warn(f"[PP] Step3後 ブロック位置: {np.round(blk_pos, 3)}")
        lf_q, rf_q = (q[7], q[8]) if q is not None else (None, None)
        if lf_q is not None:
            carb.log_warn(f"[PP]   ブロック半幅 0.025 m に対し指位置 {lf_q:.4f} m")
    except Exception as e:
        carb.log_warn(f"[PP] Step3診断エラー: {e}")

    await move_to_gripping(app, franka, LIFT,        steps=120, label="Step 4: リフト")
    await settle_gripping(app, franka, grip_q=0.0, frames=30)
    try:
        blk_pos2, _ = blue_block.get_world_pose()
        carb.log_warn(f"[PP] LIFT後 ブロック位置: {np.round(blk_pos2, 3)}")
    except Exception:
        pass

    await move_to_gripping(app, franka, TRANSIT,     steps=100, label="Step 5: トレイ方向スイング")
    await settle_gripping(app, franka, grip_q=0.0, frames=20)

    await move_to_gripping(app, franka, PLACE_ABOVE, steps=80,  label="Step 6: トレイ上方")
    await settle_gripping(app, franka, grip_q=0.0, frames=20)

    await move_to_gripping(app, franka, PLACE_DOWN,  steps=80,  label="Step 7: トレイへ下降")
    await settle(app, 40)
    log_eef("PLACE_DOWN")

    await move_to(app, franka, PLACE_OPEN,  steps=40,  label="Step 8: グリッパー開 (リリース)")
    await settle(app, 50)

    await move_to(app, franka, HOME,        steps=120, label="Step 9: ホームへ戻る")
    await settle(app, 60)

    # タスク完了判定
    try:
        blk_pos, _ = blue_block.get_world_pose()
        xy_dist = float(np.linalg.norm(blk_pos[:2] - TRAY_POS[:2]))
        carb.log_warn(f"[PP] 青ブロック最終位置: {np.round(blk_pos, 3)}")
        carb.log_warn(f"[PP] トレイからの XY 距離: {xy_dist:.3f} m")
        if xy_dist < 0.12:
            carb.log_warn("[PP] ✓ タスク成功: 青ブロックをトレイへ移動完了")
        else:
            carb.log_warn(f"[PP] △ 要調整: ブロックがトレイから {xy_dist:.3f} m")
    except Exception as e:
        carb.log_warn(f"[PP] ブロック位置取得エラー: {e}")

    carb.log_warn("[PP] === ピック&プレース完了 ===")


# ── メイン ───────────────────────────────────────────────────────────


async def main():
    carb.log_warn("[PP] main() 開始 (Lula IK版 / リトライループ)")
    try:
        app = omni.kit.app.get_app()
        await app.next_update_async()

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
            position=BLUE_BLOCK_POS,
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
            position=TRAY_POS,
            scale=np.array([0.15, 0.15, 0.02]),
            color=np.array([0.9, 0.8, 0.1]),
        ))

        world.reset()
        omni.timeline.get_timeline_interface().play()

        # ── 高摩擦マテリアル + グリッパー剛性強化 (セッション開始時に1回のみ) ──
        # 摩擦力計算:
        #   ブロック重量 W = 0.1 kg × 9.8 m/s² = 0.98 N
        #   安全率 20倍 → 必要摩擦力 = 9.8 N (両指合計)
        #   ドライブ剛性 5e4 N/m × 圧縮量 0.025 m = 1250 N/指 (法線力)
        #   必要μ = 9.8 / (2 × 1250) = 0.004 → μ=3.0 で安全率 750倍
        FRICTION_MU = 3.0
        try:
            from pxr import UsdShade, UsdPhysics
            stage = omni.usd.get_context().get_stage()

            mat_path = "/World/PhysicsMat_HighFriction"
            mat = UsdShade.Material.Define(stage, mat_path)
            phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            phys_mat.CreateStaticFrictionAttr().Set(FRICTION_MU)
            phys_mat.CreateDynamicFrictionAttr().Set(FRICTION_MU)
            phys_mat.CreateRestitutionAttr().Set(0.0)

            # ブロックに適用
            UsdShade.MaterialBindingAPI.Apply(
                stage.GetPrimAtPath("/World/blue_block")
            ).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
            carb.log_warn(f"[PP] 高摩擦マテリアル (μ={FRICTION_MU}) → blue_block")

            # 指プリムへのバインドは視覚マテリアルを破壊するため省略
            # 接触摩擦 = (μ_block + μ_finger_default) / 2 ≈ (3.0 + 0.5) / 2 = 1.75
            # 必要μ = 0.004 に対して 400倍の余裕があり把持に十分

        except Exception as e:
            carb.log_warn(f"[PP] 物理マテリアル設定エラー: {e}")

        try:
            from pxr import UsdPhysics as _UP
            stage = omni.usd.get_context().get_stage()
            boosted = 0
            for jp in ["/World/Franka/panda_finger_joint1",
                       "/World/Franka/panda_finger_joint2"]:
                p = stage.GetPrimAtPath(jp)
                if p.IsValid():
                    drive = _UP.DriveAPI.Get(p, "linear")
                    if drive:
                        drive.GetStiffnessAttr().Set(5e4)
                        drive.GetDampingAttr().Set(1e3)
                        carb.log_warn(f"[PP] 指関節剛性 5e4 N/m: {jp}")
                        boosted += 1
            if boosted == 0:
                for prim in stage.Traverse():
                    if "finger_joint" in prim.GetName():
                        drive = _UP.DriveAPI.Get(prim, "linear")
                        if drive:
                            drive.GetStiffnessAttr().Set(1e6)
                            drive.GetDampingAttr().Set(1e4)
                            carb.log_warn(f"[PP] 指関節剛性 5e4: {prim.GetPath()}")
                            boosted += 1
            if boosted == 0:
                carb.log_warn("[PP] 指関節 DriveAPI が見つかりませんでした (gripper.apply_action で代替)")
            else:
                carb.log_warn(f"[PP] 指関節剛性設定完了 (計{boosted}本)")
        except Exception as e:
            carb.log_warn(f"[PP] グリッパー剛性設定エラー: {e}")

        carb.log_warn("[PP] ウォームアップ (120フレーム)...")
        for _ in range(120):
            await app.next_update_async()

        franka.set_joint_positions(HOME)
        carb.log_warn("[PP] ホームポジション安定化 (100フレーム)...")
        await settle(app, 100)

        # ── IK ソルバー初期化 (セッションで1回のみ) ─────────────────────
        art_ik = None
        try:
            from isaacsim.robot_motion.motion_generation import (
                LulaKinematicsSolver,
                ArticulationKinematicsSolver,
                load_supported_lula_kinematics_solver_config,
                get_supported_robots_with_lula_kinematics,
            )

            supported = get_supported_robots_with_lula_kinematics()
            carb.log_warn(f"[PP] IK 対応ロボット: {supported}")

            ik_config = load_supported_lula_kinematics_solver_config("Franka")
            carb.log_warn(f"[PP] IK config: {list(ik_config.keys())}")

            lula_ik = LulaKinematicsSolver(**ik_config)
            art_ik = ArticulationKinematicsSolver(
                robot_articulation=franka,
                kinematics_solver=lula_ik,
                end_effector_frame_name="panda_hand",
            )
            carb.log_warn("[PP] IK ソルバー初期化完了")
        except Exception as e:
            import traceback
            carb.log_warn(f"[PP] IK 初期化エラー: {e}")
            carb.log_warn(traceback.format_exc())

        def ik(pos_world: np.ndarray, gripper: float = 0.04):
            if art_ik is None:
                return None
            try:
                pos_local = pos_world - ROBOT_BASE_POS
                action, ok = art_ik.compute_inverse_kinematics(
                    target_position=pos_local,
                    target_orientation=GRIPPER_DOWN,
                )
                if ok and action.joint_positions is not None:
                    q7 = np.array(action.joint_positions[:7], dtype=float)
                    carb.log_warn(
                        f"[PP]   IK OK  world={np.round(pos_world, 3)} "
                        f"local={np.round(pos_local, 3)} "
                        f"q={np.round(q7, 4)}"
                    )
                    return np.append(q7, [gripper, gripper])
                carb.log_warn(f"[PP]   IK 失敗 pos_local={np.round(pos_world - ROBOT_BASE_POS, 3)}")
            except Exception as e:
                carb.log_warn(f"[PP]   IK 例外: {e}")
            return None

        # ── ウェイポイントを IK で計算 (セッションで1回のみ) ─────────────
        TRAY_TOP_Z = TRAY_POS[2] + 0.01   # トレイ上面 z = 0.740 m

        _Z_HIGH  = BLOCK_Z + 0.35                            # アプローチ/リフト高さ: 1.095 m
        _Z_PICK  = BLOCK_Z + HAND_TO_TIP + 0.02             # ピック高さ: 0.855 m (+2cm)
        _Z_PLACE = TRAY_TOP_Z + 0.025 + HAND_TO_TIP + 0.04  # プレース解放高さ: 0.895 m

        carb.log_warn(f"[PP] IK ウェイポイント計算中... "
                      f"_Z_PICK={_Z_PICK:.3f} _Z_PLACE={_Z_PLACE:.3f}")

        WP_APPROACH    = ik(np.array([0.40, 0.10, _Z_HIGH]),  0.04)
        WP_PICK_OPEN   = ik(np.array([0.40, 0.10, _Z_PICK]),  0.04)

        WP_PICK_CLOSED = None
        if WP_PICK_OPEN is not None:
            WP_PICK_CLOSED = WP_PICK_OPEN.copy()
            WP_PICK_CLOSED[-2:] = 0.0

        WP_LIFT = None
        if WP_APPROACH is not None:
            WP_LIFT = WP_APPROACH.copy()
            WP_LIFT[-2:] = 0.0

        WP_PLACE_ABOVE = ik(np.array([0.65, 0.20, _Z_HIGH]),  0.0)
        WP_PLACE_DOWN  = ik(np.array([0.65, 0.20, _Z_PLACE]), 0.0)

        WP_PLACE_OPEN = None
        if WP_PLACE_DOWN is not None:
            WP_PLACE_OPEN = WP_PLACE_DOWN.copy()
            WP_PLACE_OPEN[-2:] = 0.04

        Q1_BLOCK = math.atan2(0.10, 0.40)
        Q1_TRAY  = math.atan2(0.20, 0.65)

        APPROACH    = WP_APPROACH    if WP_APPROACH    is not None else \
                      np.array([Q1_BLOCK, -0.50, 0.0, -2.10, 0.0, 1.60, 0.785, 0.04, 0.04])
        PICK_OPEN   = WP_PICK_OPEN   if WP_PICK_OPEN   is not None else \
                      np.array([Q1_BLOCK,  0.40, 0.0, -2.50, 0.0, 2.00, 0.785, 0.04, 0.04])
        PICK_CLOSED = WP_PICK_CLOSED if WP_PICK_CLOSED is not None else \
                      np.array([Q1_BLOCK,  0.40, 0.0, -2.50, 0.0, 2.00, 0.785, 0.00, 0.00])
        LIFT        = WP_LIFT        if WP_LIFT        is not None else \
                      np.array([Q1_BLOCK, -0.50, 0.0, -2.10, 0.0, 1.60, 0.785, 0.00, 0.00])
        PLACE_ABOVE = WP_PLACE_ABOVE if WP_PLACE_ABOVE is not None else \
                      np.array([Q1_TRAY,  -0.30, 0.0, -2.00, 0.0, 1.70, 0.785, 0.00, 0.00])
        PLACE_DOWN  = WP_PLACE_DOWN  if WP_PLACE_DOWN  is not None else \
                      np.array([Q1_TRAY,  -0.05, 0.0, -2.35, 0.0, 2.40, 0.785, 0.00, 0.00])
        PLACE_OPEN  = WP_PLACE_OPEN  if WP_PLACE_OPEN  is not None else \
                      np.array([Q1_TRAY,  -0.05, 0.0, -2.35, 0.0, 2.40, 0.785, 0.04, 0.04])

        TRANSIT = (LIFT[:7] + PLACE_ABOVE[:7]) / 2.0
        TRANSIT = np.append(TRANSIT, [0.0, 0.0])

        carb.log_warn("[PP] === 確定ウェイポイント ===")
        for n, w, wp in [
            ("APPROACH",    APPROACH,    WP_APPROACH),
            ("PICK_OPEN",   PICK_OPEN,   WP_PICK_OPEN),
            ("PICK_CLOSED", PICK_CLOSED, WP_PICK_CLOSED),
            ("LIFT",        LIFT,        WP_LIFT),
            ("PLACE_ABOVE", PLACE_ABOVE, WP_PLACE_ABOVE),
            ("PLACE_DOWN",  PLACE_DOWN,  WP_PLACE_DOWN),
        ]:
            src = "IK" if wp is not None else "FB"
            carb.log_warn(f"[PP]   {n} [{src}]: {np.round(w, 4)}")

        # ── リトライループ ────────────────────────────────────────────
        attempt = 0
        while True:
            attempt += 1
            carb.log_warn(f"[PP] ========== 試行 {attempt} 開始 ==========")

            try:
                await run_attempt(
                    app, franka, blue_block,
                    APPROACH, PICK_OPEN, PICK_CLOSED,
                    LIFT, TRANSIT, PLACE_ABOVE, PLACE_DOWN, PLACE_OPEN,
                )
            except Exception as e:
                import traceback
                carb.log_warn(f"[PP] 試行 {attempt} で例外発生: {e}")
                carb.log_warn(traceback.format_exc())

            carb.log_warn(f"[PP] ========== 試行 {attempt} 終了 ==========")
            carb.log_warn(f"[PP] 次の試行へ: ホスト側で  touch scripts/phase4/run_trigger")
            carb.log_warn(f"[PP] または {AUTO_RETRY_FRAMES // 60} 秒後に自動リトライ")

            triggered = await wait_for_trigger_or_timeout(app, AUTO_RETRY_FRAMES)
            if triggered:
                carb.log_warn("[PP] トリガーファイル検出 → リトライ開始")
            else:
                carb.log_warn("[PP] タイムアウト → 自動リトライ")

            await reset_scene(app, world, franka)

    except Exception as e:
        import traceback
        carb.log_error(f"[PP] 致命的例外: {e}")
        carb.log_error(traceback.format_exc())


carb.log_warn("[PP] スクリプトロード完了 → ensure_future 呼び出し")
asyncio.ensure_future(main())
