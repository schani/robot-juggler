"""Pre-calibrate the 12x12 StereoVisionEncoder purely on onboard stereo RGB eyes + neck angles.

Training-only perception pretraining (zero cheating: at deployment vis_aux_head is discarded
and the Actor sees ONLY 48x48 stereo RGB eyes + onboard proprioception/IMU/tactile).
Prevents vision modality collapse by ensuring the StereoCNN accurately extracts 3D ball
positions from binocular disparity and retinal coordinates before PPO fine-tuning.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from robot_juggler.env import G1JugglingEnv
from robot_juggler.model import AsymmetricJugglingAC
from robot_juggler.train import select_device


def collect_stereo_dataset(num_samples: int = 14000, img_size: int = 48, seed: int = 2026) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect diverse real MuJoCo stereo eye frames with ground-truth torso-frame 3D ball positions."""
    env = G1JugglingEnv(stage=3, img_size=img_size, render_vision=True, sensor_noise=True, respawn_on_drop=True, seed=seed)
    rng = np.random.default_rng(seed)

    visions = np.zeros((num_samples, 6, img_size, img_size), dtype=np.uint8)
    necks = np.zeros((num_samples, 2), dtype=np.float32)
    targets = np.zeros((num_samples, 9), dtype=np.float32)

    ny_adr = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "neck_yaw_joint")])
    np_adr = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "neck_pitch_joint")])

    env.reset(seed=seed)
    t0 = time.perf_counter()
    for i in range(num_samples):
        # Randomize realistic standing torso tilt, arm poses, and neck pan/tilt
        env.data.qpos[0] = rng.uniform(-0.08, 0.08)
        env.data.qpos[1] = rng.uniform(-0.08, 0.08)
        env.data.qpos[2] = env._init_pelvis_z + rng.uniform(-0.02, 0.02)
        env.data.qpos[3:7] = [1.0, rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(-0.05, 0.05)]
        env.data.qpos[3:7] /= np.linalg.norm(env.data.qpos[3:7])

        q_robot = env._ready_qpos_robot.copy()
        # Vary arms & hands broadly across juggling workspace
        q_robot[15:43] += rng.uniform(-0.45, 0.45, size=28)
        # Vary neck yaw/pitch across typical juggling gaze range
        q_robot[43] = rng.uniform(-0.25, 0.25)
        q_robot[44] = rng.uniform(-0.25, 0.45)
        env.data.qpos[env._robot_qpos_ids_arr] = q_robot
        env.data.qvel[:] = 0.0

        # Place all 3 juggling balls across realistic 3D juggling workspace (hands -> apex -> catching zones)
        torso_approx = np.array([env.data.qpos[0], env.data.qpos[1], env.data.qpos[2] + 0.05])
        for bi in range(3):
            bx = torso_approx[0] + rng.uniform(0.16, 0.54)
            by = torso_approx[1] + rng.uniform(-0.36, 0.36)
            bz = rng.uniform(0.68, 1.55)
            env._place_ball(bi, np.array([bx, by, bz]), np.zeros(3))

        mujoco.mj_forward(env.model, env.data)
        visions[i] = env._render_stereo_eyes()

        # Neck relative qpos matching proprio[43:45]
        necks[i, 0] = float(env.data.qpos[ny_adr] - env._ready_qpos_robot[43])
        necks[i, 1] = float(env.data.qpos[np_adr] - env._ready_qpos_robot[44])

        torso_pos = env.data.xpos[env._torso_bid]
        for bi in range(3):
            bpos, _ = env._ball_pos_vel(bi)
            targets[i, bi * 3 : (bi + 1) * 3] = (bpos - torso_pos).astype(np.float32)

        if (i + 1) % 3500 == 0:
            dt = time.perf_counter() - t0
            print(f"[calibrate] Collected {i+1:,}/{num_samples:,} stereo frames ({(i+1)/dt:.0f} fps)", flush=True)

    env.close()
    return visions, necks, targets


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=int, default=14000)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--out", type=str, default="runs/calibrated_stereo_vision_12x12.pt")
    p.add_argument("--img-size", type=int, default=48)
    args = p.parse_args()

    device = select_device("auto")
    visions, necks, targets = collect_stereo_dataset(args.samples, img_size=args.img_size)

    # 90/10 train/val split
    n_val = max(500, args.samples // 10)
    n_tr = args.samples - n_val
    v_tr, n_tr_t, y_tr = (
        torch.from_numpy(visions[:n_tr]).to(device),
        torch.from_numpy(necks[:n_tr]).to(device),
        torch.from_numpy(targets[:n_tr]).to(device),
    )
    v_va, n_va_t, y_va = (
        torch.from_numpy(visions[n_tr:]).to(device),
        torch.from_numpy(necks[n_tr:]).to(device),
        torch.from_numpy(targets[n_tr:]).to(device),
    )

    model = AsymmetricJugglingAC(img_size=args.img_size).to(device)
    params = list(model.vision_encoder.parameters()) + list(model.vis_aux_head.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        tr_loss = 0.0
        n_b = 0
        for s0 in range(0, n_tr, args.batch_size):
            idx = perm[s0 : s0 + args.batch_size]
            vf = model.vision_encoder(v_tr[idx])
            pred = model.vis_aux_head(torch.cat([vf, n_tr_t[idx]], dim=-1))
            loss = F.mse_loss(pred, y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
            n_b += 1
        sched.step()

        if ep % 5 == 0 or ep == 1 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                vf_va = model.vision_encoder(v_va)
                pred_va = model.vis_aux_head(torch.cat([vf_va, n_va_t], dim=-1))
                val_mse = F.mse_loss(pred_va, y_va).item()
                # Mean 3D Euclidean error across the 3 balls (in cm!)
                err_cm = (pred_va.reshape(-1, 3, 3) - y_va.reshape(-1, 3, 3)).norm(dim=-1).mean().item() * 100.0
                # Verify real vision vs blind zeros diff!
                vf_zero = model.vision_encoder(torch.zeros_like(v_va[:64]))
                diff = (vf_va[:64] - vf_zero).norm(dim=-1).mean().item()
            print(
                f"[calibrate ep {ep:2d}/{args.epochs}] tr_mse={tr_loss/n_b:.5f} val_mse={val_mse:.5f} "
                f"3D_err={err_cm:.2f}cm vis_vs_blind_diff={diff:.2f}",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "vision_encoder": model.vision_encoder.state_dict(),
            "vis_aux_head": model.vis_aux_head.state_dict(),
        },
        out_path,
    )
    print(f"[calibrate] Saved calibrated stereo vision encoder to {out_path}", flush=True)


if __name__ == "__main__":
    main()
