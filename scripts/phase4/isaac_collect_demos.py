"""
Phase 4: Isaac Sim Franka デモ収集スクリプト

isaac_pick_place.py の確定的軌跡を録画して SmolVLA の訓練データを作る。
FK/IK 変換なし — Franka 関節値 (9D, rad) を直接 state/action として記録。

物理ステップは rep.orchestrator.step_async のみを使用する。
(一度 rep.orchestrator.step_async を呼ぶと app.next_update_async では
 replicator 管理下の物理が進まなくなるため)

出力: /workspace/assets/isaac_demos/
  episode_000000.npz: top/front/states/actions
  stats.json: 正規化統計

実行: bash scripts/phase4/run_collect_demos.sh
"""
import asyncio
import json
import math
import os
import numpy as np
import carb
import omni
import omni.timeline
import omni.replicator.core as rep
import omni.usd
from pxr import UsdShade, UsdPhysics

from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
from isaacsim.robot.manipulators.examples.franka import Franka
from isaacsim.core.utils.types import ArticulationAction

# === シーン定数 ===
BLUE_BLOCK_NOM = np.array([0.40, 0.10, 0.77])
TRAY_POS       = np.array([0.65, 0.20, 0.73])
ROBOT_BASE_POS = np.array([0.0,  0.0,  0.72])
BLOCK_Z        = 0.745
HAND_TO_TIP    = 0.090
GRIPPER_DOWN   = np.array([0.0, 1.0, 0.0, 0.0])
HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04])

# === 収集設定 ===
N_EPISODES   = 50
IMG_W, IMG_H = 256, 256
POS_JITTER   = 0.03      # ブロック位置ランダム化 [m]
PHASE_STEPS  = 40        # 各フェーズのステップ数
GRIP_FRAMES  = 220       # グリッパー閉フレーム数 (isaac_pick_place.py は 200)
GRIP_LOG_N   = 20        # グリッパー把持中の記録間隔

OUTPUT_DIR = "/workspace/assets/isaac_demos"

ARM_IDX  = np.arange(7)
OPEN_ACT = ArticulationAction(joint_positions=np.array([0.04, 0.04]))
CLOS_ACT = ArticulationAction(joint_positions=np.array([0.0,  0.0]))


# ── ユーティリティ ────────────────────────────────────────────────────

def ease(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def resize_rgb(rgba: np.ndarray) -> np.ndarray:
    try:
        from PIL import Image as PILImage
        rgb = rgba[:, :, :3]
        return np.array(PILImage.fromarray(rgb.astype(np.uint8)).resize(
            (IMG_W, IMG_H), PILImage.BILINEAR), dtype=np.uint8)
    except Exception:
        return np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)


def capture_images(annotators):
    imgs = []
    for ann in annotators:
        raw = ann.get_data()
        rgba = raw.get("data") if isinstance(raw, dict) else raw
        imgs.append(resize_rgb(rgba) if (rgba is not None and rgba.size > 0)
                    else np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8))
    return imgs


async def phys(n: int = 1):
    """物理を n フレーム進める。rep.orchestrator 経由で統一。"""
    for _ in range(n):
        await rep.orchestrator.step_async(rt_subframes=1)


def record_frame(annotators, franka, action_9d, ep):
    q = franka.get_joint_positions()
    ep["states"].append(q.astype(np.float32) if q is not None else np.zeros(9, np.float32))
    ep["actions"].append(np.array(action_9d, dtype=np.float32))
    imgs = capture_images(annotators)
    ep["top"].append(imgs[0])
    ep["front"].append(imgs[1])


# ── 移動関数 (すべて apply_action / 物理制御) ───────────────────────

async def move_recording(franka, controller, target_9d, ep, anns,
                         steps=PHASE_STEPS, grip_open=True):
    """PD 制御で target_9d へ補間しながら記録。set_joint_positions は使わない。"""
    src = franka.get_joint_positions()
    if src is None:
        src = target_9d.copy()
    grip_q = 0.04 if grip_open else 0.0
    grip_act = ArticulationAction(joint_positions=np.array([grip_q, grip_q]))
    tgt_9d = target_9d.copy()
    tgt_9d[7:] = grip_q  # グリッパー目標を明示

    for i in range(steps):
        alpha_next = ease(min((i + 1) / max(steps - 1, 1), 1.0))
        next_target = src.copy()
        next_target[:7] = src[:7] + (tgt_9d[:7] - src[:7]) * alpha_next
        next_target[7:]  = grip_q

        alpha_now = ease(i / max(steps - 1, 1))
        cur_arm = src[:7] + (tgt_9d[:7] - src[:7]) * alpha_now

        record_frame(anns, franka, next_target, ep)

        controller.apply_action(ArticulationAction(
            joint_positions=cur_arm, joint_indices=ARM_IDX))
        franka.gripper.apply_action(grip_act)

        await phys(2)   # 2 物理フレーム進める


async def grip_and_record(franka, controller, grip_q, ep, anns, frames=GRIP_FRAMES):
    """グリッパーを閉じ/開きながら物理把持を維持。アームは現在位置を保持。"""
    q_now = franka.get_joint_positions()
    arm_hold = q_now[:7].copy() if q_now is not None else None
    grip_act = ArticulationAction(joint_positions=np.array([grip_q, grip_q]))

    for fi in range(frames):
        # アームは現在位置を保持 (グリッパー把持中にアームが動かないように)
        if arm_hold is not None:
            controller.apply_action(ArticulationAction(
                joint_positions=arm_hold, joint_indices=ARM_IDX))
        franka.gripper.apply_action(grip_act)

        await phys(1)   # 1 物理フレーム

        # 定期的に記録
        if fi % GRIP_LOG_N == 0:
            action_9d = np.append(arm_hold if arm_hold is not None
                                  else np.zeros(7), [grip_q, grip_q])
            record_frame(anns, franka, action_9d, ep)

    # グリッパー位置を確認
    q = franka.get_joint_positions()
    if q is not None:
        carb.log_warn(f"[COL] グリッパー関節: L={q[7]:.4f} R={q[8]:.4f} "
                      f"(0.0=閉 0.025=正常把持 0.04=開)")


async def settle(n: int):
    """物理安定化 (把持維持なし)"""
    await phys(n)


# ── ウェイポイント生成 ────────────────────────────────────────────────

def make_waypoints(art_ik, block_pos):
    bx, by = float(block_pos[0]), float(block_pos[1])
    _Z_HIGH  = BLOCK_Z + 0.35
    _Z_PICK  = BLOCK_Z + HAND_TO_TIP + 0.02
    _Z_PLACE = TRAY_POS[2] + 0.01 + 0.025 + HAND_TO_TIP + 0.04

    def ik(pos_w, grip):
        pos_l = pos_w - ROBOT_BASE_POS
        act, ok = art_ik.compute_inverse_kinematics(
            target_position=pos_l, target_orientation=GRIPPER_DOWN)
        if act is not None and ok and act.joint_positions is not None:
            return np.append(np.array(act.joint_positions[:7], dtype=float),
                             [grip, grip])
        carb.log_warn(f"[COL] IK 失敗: {np.round(pos_w, 3)}")
        return None

    A  = ik(np.array([bx, by, _Z_HIGH]),  0.04)
    PO = ik(np.array([bx, by, _Z_PICK]),  0.04)
    LI = ik(np.array([bx, by, _Z_HIGH]),  0.0) if A is None else \
         np.append(A[:7].copy(), [0.0, 0.0])
    PA = ik(np.array([TRAY_POS[0], TRAY_POS[1], _Z_HIGH]),  0.0)
    PD = ik(np.array([TRAY_POS[0], TRAY_POS[1], _Z_PLACE]), 0.0)

    Q1B = math.atan2(by, bx)
    Q1T = math.atan2(TRAY_POS[1], TRAY_POS[0])
    FB = {
        "A":  np.array([Q1B, -0.50, 0.0, -2.10, 0.0, 1.60, 0.785, 0.04, 0.04]),
        "PO": np.array([Q1B,  0.40, 0.0, -2.50, 0.0, 2.00, 0.785, 0.04, 0.04]),
        "LI": np.array([Q1B, -0.50, 0.0, -2.10, 0.0, 1.60, 0.785, 0.00, 0.00]),
        "PA": np.array([Q1T, -0.30, 0.0, -2.00, 0.0, 1.70, 0.785, 0.00, 0.00]),
        "PD": np.array([Q1T, -0.05, 0.0, -2.35, 0.0, 2.40, 0.785, 0.00, 0.00]),
    }

    A  = A  if A  is not None else FB["A"]
    PO = PO if PO is not None else FB["PO"]
    LI = LI if LI is not None else FB["LI"]
    PA = PA if PA is not None else FB["PA"]
    PD = PD if PD is not None else FB["PD"]

    PC = PO.copy(); PC[-2:] = 0.0        # PICK_CLOSED
    PX = PD.copy(); PX[-2:] = 0.04       # PLACE_OPEN
    TR = np.append((LI[:7] + PA[:7]) / 2, [0.0, 0.0])  # TRANSIT

    return A, PO, PC, LI, TR, PA, PD, PX


# ── データ保存 ───────────────────────────────────────────────────────

def save_episode(ep_idx, ep):
    T = len(ep["states"])
    if T < 10:
        carb.log_warn(f"[COL] ep {ep_idx}: フレーム数不足({T}), スキップ")
        return False
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"episode_{ep_idx:06d}.npz")
    np.savez_compressed(
        path,
        top=np.array(ep["top"],     dtype=np.uint8),
        front=np.array(ep["front"], dtype=np.uint8),
        states=np.array(ep["states"],  dtype=np.float32),
        actions=np.array(ep["actions"], dtype=np.float32),
    )
    carb.log_warn(f"[COL] ep {ep_idx} 保存: {path}  ({T} フレーム)")
    return True


def compute_and_save_stats(n_saved):
    all_s, all_a = [], []
    for i in range(n_saved):
        p = os.path.join(OUTPUT_DIR, f"episode_{i:06d}.npz")
        if os.path.exists(p):
            d = np.load(p)
            all_s.append(d["states"])
            all_a.append(d["actions"])
    if not all_s:
        return
    S = np.concatenate(all_s); A = np.concatenate(all_a)
    stats = {
        "observation.state": {"mean": S.mean(0).tolist(), "std": (S.std(0) + 1e-8).tolist()},
        "action":            {"mean": A.mean(0).tolist(), "std": (A.std(0) + 1e-8).tolist()},
    }
    sp = os.path.join(OUTPUT_DIR, "stats.json")
    with open(sp, "w") as f:
        json.dump(stats, f, indent=2)
    carb.log_warn(f"[COL] 統計保存: {sp}")
    carb.log_warn(f"[COL] state mean: {np.round(S.mean(0), 3).tolist()}")


# ── メイン ───────────────────────────────────────────────────────────

async def main():
    carb.log_warn("[COL] main() 開始 — Franka デモ収集")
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
            position=BLUE_BLOCK_NOM,
            scale=np.array([0.05, 0.05, 0.05]),
            size=1.0, color=np.array([0.0, 0.0, 1.0]), mass=0.1,
        ))
        world.scene.add(FixedCuboid(
            prim_path="/World/SortingTray", name="sorting_tray",
            position=TRAY_POS,
            scale=np.array([0.15, 0.15, 0.02]),
            color=np.array([0.9, 0.8, 0.1]),
        ))
        world.reset()
        omni.timeline.get_timeline_interface().play()

        # ── 高摩擦 + グリッパー剛性 ──
        try:
            stage = omni.usd.get_context().get_stage()
            mat = UsdShade.Material.Define(stage, "/World/HiFric")
            pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            pm.CreateStaticFrictionAttr().Set(3.0)
            pm.CreateDynamicFrictionAttr().Set(3.0)
            pm.CreateRestitutionAttr().Set(0.0)
            UsdShade.MaterialBindingAPI.Apply(
                stage.GetPrimAtPath("/World/blue_block")
            ).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
            for jp in ["/World/Franka/panda_finger_joint1",
                       "/World/Franka/panda_finger_joint2"]:
                p = stage.GetPrimAtPath(jp)
                if p.IsValid():
                    dr = UsdPhysics.DriveAPI.Get(p, "linear")
                    if dr:
                        dr.GetStiffnessAttr().Set(5e4)
                        dr.GetDampingAttr().Set(1e3)
        except Exception as e:
            carb.log_warn(f"[COL] 物理設定エラー: {e}")

        # ── カメラ ──
        desk = (0.40, 0.0, 0.75)
        with rep.new_layer():
            cam_top   = rep.create.camera(position=(0.40, 0.0, 1.50),    look_at=desk)
            cam_front = rep.create.camera(position=(-0.40, -0.50, 1.20), look_at=desk)
        rp_top   = rep.create.render_product(cam_top,   (640, 480))
        rp_front = rep.create.render_product(cam_front, (640, 480))
        ann_top   = rep.AnnotatorRegistry.get_annotator("rgb"); ann_top.attach([rp_top])
        ann_front = rep.AnnotatorRegistry.get_annotator("rgb"); ann_front.attach([rp_front])
        anns = [ann_top, ann_front]

        # ── ウォームアップ (rep 切り替え前は app.next_update_async で物理を進める) ──
        carb.log_warn("[COL] ウォームアップ (120フレーム)...")
        franka.set_joint_positions(HOME)
        for _ in range(120):
            await app.next_update_async()
        carb.log_warn("[COL] ホームポジション安定化 (100フレーム)...")
        for _ in range(100):
            await app.next_update_async()

        # ── replicator を手動ステップモードに切り替え (以降は phys() のみで物理を進める) ──
        await rep.orchestrator.step_async(rt_subframes=4)
        carb.log_warn("[COL] replicator 手動ステップモード開始")

        # ── IK ソルバー ──
        from isaacsim.robot_motion.motion_generation import (
            LulaKinematicsSolver, ArticulationKinematicsSolver,
            load_supported_lula_kinematics_solver_config,
        )
        ik_cfg = load_supported_lula_kinematics_solver_config("Franka")
        art_ik = ArticulationKinematicsSolver(
            robot_articulation=franka,
            kinematics_solver=LulaKinematicsSolver(**ik_cfg),
            end_effector_frame_name="panda_hand",
        )
        controller = franka.get_articulation_controller()

        # ── ウェイポイントをループ前に1回計算 (公称位置) ──
        carb.log_warn("[COL] ウェイポイント計算中 (公称ブロック位置)...")
        A, PO, PC, LI, TR, PA, PD, PX = make_waypoints(art_ik, BLUE_BLOCK_NOM)
        carb.log_warn(f"[COL] APPROACH:   {np.round(A[:7], 3)}")
        carb.log_warn(f"[COL] PICK_OPEN:  {np.round(PO[:7], 3)}")
        carb.log_warn(f"[COL] LIFT:       {np.round(LI[:7], 3)}")

        # ── エピソードループ ──
        n_saved = 0
        rng = np.random.default_rng(42)

        for ep_idx in range(N_EPISODES):
            carb.log_warn(f"[COL] ===== エピソード {ep_idx + 1}/{N_EPISODES} =====")

            # ブロックをリセット (world.reset() は使わない — アーティキュレーション未初期化になるため)
            jitter = rng.uniform(-POS_JITTER, POS_JITTER, size=2)
            block_pos = BLUE_BLOCK_NOM.copy()
            block_pos[:2] += jitter
            blue_block.set_world_pose(block_pos)
            try:
                blue_block.set_linear_velocity(np.zeros(3))
                blue_block.set_angular_velocity(np.zeros(3))
            except Exception:
                pass

            # HOME へ移動 (キネマティックで速く)
            franka.set_joint_positions(HOME)
            await phys(60)

            ep = {"top": [], "front": [], "states": [], "actions": []}

            try:
                carb.log_warn(f"[COL] ep{ep_idx} Step1: APPROACH")
                await move_recording(franka, controller, A,  ep, anns, steps=PHASE_STEPS, grip_open=True)
                await settle(30)

                carb.log_warn(f"[COL] ep{ep_idx} Step2: PICK_OPEN")
                await move_recording(franka, controller, PO, ep, anns, steps=PHASE_STEPS, grip_open=True)
                await settle(40)

                carb.log_warn(f"[COL] ep{ep_idx} Step3: グリッパー閉 ({GRIP_FRAMES}フレーム)")
                await grip_and_record(franka, controller, 0.0, ep, anns, frames=GRIP_FRAMES)

                carb.log_warn(f"[COL] ep{ep_idx} Step4: LIFT")
                await move_recording(franka, controller, LI, ep, anns, steps=PHASE_STEPS, grip_open=False)
                # ブロック浮上確認
                blk, _ = blue_block.get_world_pose()
                carb.log_warn(f"[COL] ep{ep_idx} LIFT後ブロック位置: {np.round(blk, 3)}")
                await phys(20)  # 把持維持

                carb.log_warn(f"[COL] ep{ep_idx} Step5: TRANSIT")
                await move_recording(franka, controller, TR, ep, anns, steps=PHASE_STEPS, grip_open=False)

                carb.log_warn(f"[COL] ep{ep_idx} Step6: PLACE_ABOVE")
                await move_recording(franka, controller, PA, ep, anns, steps=PHASE_STEPS, grip_open=False)

                carb.log_warn(f"[COL] ep{ep_idx} Step7: PLACE_DOWN")
                await move_recording(franka, controller, PD, ep, anns, steps=PHASE_STEPS, grip_open=False)
                await settle(30)

                carb.log_warn(f"[COL] ep{ep_idx} Step8: リリース")
                await move_recording(franka, controller, PX, ep, anns, steps=15, grip_open=True)
                await settle(50)

                carb.log_warn(f"[COL] ep{ep_idx} Step9: HOME")
                await move_recording(franka, controller, HOME, ep, anns, steps=PHASE_STEPS, grip_open=True)

                # 成否判定
                blk_final, _ = blue_block.get_world_pose()
                xy_dist = float(np.linalg.norm(blk_final[:2] - TRAY_POS[:2]))
                carb.log_warn(f"[COL] ep{ep_idx} ブロック最終位置: {np.round(blk_final, 3)}  XY={xy_dist:.3f}m")
                success = xy_dist < 0.15

            except Exception as e:
                import traceback
                carb.log_warn(f"[COL] ep{ep_idx} 例外: {e}")
                carb.log_warn(traceback.format_exc())
                success = False

            if success and save_episode(n_saved, ep):
                n_saved += 1
            else:
                carb.log_warn(f"[COL] ep{ep_idx} 失敗 → スキップ (保存済み={n_saved})")

        carb.log_warn(f"[COL] === 収集完了: {n_saved}/{N_EPISODES} エピソード保存 ===")
        compute_and_save_stats(n_saved)

    except Exception as e:
        import traceback
        carb.log_error(f"[COL] 致命的例外: {e}")
        carb.log_error(traceback.format_exc())


carb.log_warn("[COL] スクリプトロード完了 → ensure_future 呼び出し")
asyncio.ensure_future(main())
