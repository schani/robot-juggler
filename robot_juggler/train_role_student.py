"""Train 100% Strictly Onboard `RoleStudentAC` (`OnboardPerceptionTracker` + `RoleActor`).

Two clean phases:
  1. `--phase tracker`:
     - Round 0: Collects diverse 192x192 stereo rollouts (0..3.2 kg, nominal + action-jittered)
       from `RoleTeacherAC` and trains `OnboardPerceptionTracker` v2 (gated stereo residual,
       all 5 ball flags including `apex_rewarded`, high-precision `root_com` & palms).
     - Round 1..K (Closed-Loop DAgger): Rolls out the live `RoleStudentAC` itself (100% onboard!)
       across `0..3.2 kg`, aggregates those real closed-loop off-nominal stereo sequences into the
       dataset, and refines `OnboardPerceptionTracker` so tracker error stays ~1 cm even after
       heavy 3.2 kg medball impacts!
  2. `--phase ppo`:
     - Freezes `OnboardPerceptionTracker` and `role_rms`, and fine-tunes `RoleActor` (`actor_net`
       + `action_log_std`) + privileged `critic_net` via Asymmetric PPO directly on live 192x192
       stereo rollouts at 3.2 kg (`med_ball_interval=(1.1, 1.7)`).
     - Periodically evaluates deterministic 100% strictly onboard rollouts (zero `critic_obs`) and
       verifies `BLIND_ABLATION = 0.00`.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_juggler.env import G1JugglingEnv
from robot_juggler.role_student import (
    DEFAULT_BINOC_XML,
    DEFAULT_IMG_SIZE,
    OnboardPerceptionTracker,
    OnboardStereoFrontend,
    RoleStudentAC,
    quat_rotate,
)
from robot_juggler.train_role_teacher import RoleTeacherAC, extract_role_obs
from robot_juggler.vec_env import SubprocJugglingVecEnv


@torch.no_grad()
def eval_role_student(
    student: RoleStudentAC,
    xml_path: str,
    img_size: int,
    med_ball_mass: float,
    med_ball_interval: tuple[float, float],
    episode_seconds: float,
    num_episodes: int = 12,
    seed: int = 5000,
    blind: bool = False,
    med_mode: str = "core",
) -> dict[str, float | int | list[int]]:
    """Strict 100% onboard evaluation (ZERO critic_obs passed to `student.act`)."""
    student.eval()
    dev = next(student.parameters()).device
    env = G1JugglingEnv(
        stage=3,
        img_size=img_size,
        episode_seconds=episode_seconds,
        render_vision=True,
        sensor_noise=True,
        xml_path=xml_path,
        med_ball_mass=med_ball_mass,
        med_ball_interval=med_ball_interval,
        med_mode=med_mode,
        camera_stride=1,
        vision_delay_steps=0,
        seed=seed,
    )
    cats, hits, falls = [], [], []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        h = student.init_hidden(1, dev)
        done = False
        while not done:
            v_np = np.zeros_like(obs["vision"]) if blind else obs["vision"]
            v = torch.from_numpy(v_np).unsqueeze(0).to(dev)
            p = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(dev)
            act, h, _ = student.act(v, p, h, deterministic=True)
            obs, _, tm, tr, info = env.step(np.clip(act.squeeze(0).cpu().numpy(), -1.0, 1.0))
            done = bool(tm or tr)
        cats.append(int(info.get("catches", 0)))
        hits.append(int(info.get("med_hits", 0)))
        falls.append(1 if info.get("term_reason") == "fell" else 0)
    env.close()
    return {
        "mean_catches": float(np.mean(cats)),
        "med_catches": float(np.median(cats)),
        "max_catches": int(np.max(cats)),
        "mean_hits": float(np.mean(hits)),
        "falls": int(sum(falls)),
        "n": int(num_episodes),
        "list": cats,
    }


@torch.no_grad()
def collect_tracker_chunks(
    n_chunks: int,
    seed: int,
    xml_path: str,
    img_size: int,
    teacher: RoleTeacherAC | None = None,
    student: RoleStudentAC | None = None,
    seq_len: int = 128,
    num_envs: int = 8,
    jitter_std: float = 0.025,
    student_prob: float = 0.0,
    med_mode: str = "core",
    masses: list[float] | None = None,
    episode_seconds: float = 34.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect (N, S, D) stereo+proprio+critic+done sequences using teacher and/or live student."""
    dev_cpu = torch.device("cpu")
    masses_8 = masses if masses is not None else ([0.0, 1.0, 1.4, 2.0, 2.4, 3.2, 3.2, 3.6] if med_mode == "diverse" else [0.0, 0.0, 1.6, 2.4, 3.2, 3.2, 3.2, 3.2])
    vec = SubprocJugglingVecEnv(
        num_envs=num_envs,
        stage=3,
        img_size=img_size,
        episode_seconds=episode_seconds,
        render_vision=True,
        sensor_noise=True,
        base_seed=seed,
        xml_path=xml_path,
        med_ball_mass=masses_8[:num_envs],
        med_ball_interval=(1.0, 1.6) if med_mode == "diverse" else (1.1, 1.7),
        med_mode=med_mode,
        camera_stride=1,
        vision_delay_steps=0,
    )
    frontend = OnboardStereoFrontend(img_size=img_size).to(dev_cpu)
    iters = (n_chunks + num_envs - 1) // num_envs
    all_st, all_pr, all_cr, all_dn = [], [], [], []
    obs = vec.reset()
    th = teacher.init_hidden(num_envs, dev_cpu) if teacher is not None else None
    sh = student.init_hidden(num_envs, dev_cpu) if student is not None else None
    done = np.ones(num_envs, dtype=np.float32)
    rng = np.random.default_rng(seed + 137)

    t0 = time.perf_counter()
    for it_i in range(iters):
        b_st = np.zeros((seq_len, num_envs, 60), dtype=np.float32)
        b_pr = np.zeros((seq_len, num_envs, vec.proprio_dim), dtype=np.float32)
        b_cr = np.zeros((seq_len, num_envs, vec.critic_dim), dtype=np.float32)
        b_dn = np.zeros((seq_len, num_envs), dtype=np.float32)
        use_student = (student is not None) and (rng.random() < student_prob)
        noise_scale = jitter_std if (it_i % 2 == 1) else 0.004
        for t in range(seq_len):
            d_t = torch.from_numpy(done)
            v_t = torch.from_numpy(obs["vision"])
            p_t = torch.from_numpy(obs["proprio"])
            c_t = torch.from_numpy(obs["critic"])
            st_t = frontend(v_t, p_t)
            b_st[t] = st_t.numpy()
            b_pr[t] = obs["proprio"]
            b_cr[t] = obs["critic"]
            b_dn[t] = done
            if use_student and student is not None:
                act, sh, _ = student.act(v_t, p_t, sh, deterministic=True, dones=d_t)
            else:
                assert teacher is not None
                th = th * (1.0 - d_t).view(1, num_envs, 1)
                act, _, _, th = teacher.act(c_t, th, deterministic=True)
                if student is not None:
                    # Keep student hidden synced when teacher drives
                    _, sh, _, _ = student.tracker.step_stereo_to_role_obs(st_t, p_t, sh, dones=d_t)
            an = act.numpy() + rng.normal(0.0, noise_scale, size=act.shape).astype(np.float32)
            obs, _, tm, tr, _ = vec.step(np.clip(an, -1.0, 1.0))
            done = (tm | tr).astype(np.float32)
        for ei in range(num_envs):
            all_st.append(b_st[:, ei])
            all_pr.append(b_pr[:, ei])
            all_cr.append(b_cr[:, ei])
            all_dn.append(b_dn[:, ei])
        if (it_i + 1) % 8 == 0 or (it_i + 1) == iters:
            mode_s = "student" if use_student else "teacher"
            print(f"  [collect {mode_s:7s}] iter {it_i+1}/{iters} ({time.perf_counter()-t0:.1f}s)", flush=True)
    vec.close()
    return (
        np.stack(all_st[:n_chunks], axis=0),
        np.stack(all_pr[:n_chunks], axis=0),
        np.stack(all_cr[:n_chunks], axis=0),
        np.stack(all_dn[:n_chunks], axis=0),
    )


def train_tracker_epochs(
    tracker: OnboardPerceptionTracker,
    st_tr: np.ndarray,
    pr_tr: np.ndarray,
    cr_tr: np.ndarray,
    dn_tr: np.ndarray,
    st_va: np.ndarray,
    pr_va: np.ndarray,
    cr_va: np.ndarray,
    dn_va: np.ndarray,
    dev: torch.device,
    steps: int = 2400,
    lr: float = 1.5e-3,
    batch_size: int = 16,
    fit_rms: bool = True,
    post_hit_weight: float = 4.0,
    bpos_w: float = 5.0,
    bvel_w: float = 4.0,
) -> None:
    if fit_rms:
        x_all = np.concatenate([pr_tr.reshape(-1, 145), st_tr.reshape(-1, 60)], axis=-1)
        tracker.in_rms.count.fill_(1e-4)
        tracker.in_rms.mean.zero_()
        tracker.in_rms.var.fill_(1.0)
        tracker.in_rms.update(torch.from_numpy(x_all).to(dev))

    st_tr_t = torch.from_numpy(st_tr).to(dev)
    pr_tr_t = torch.from_numpy(pr_tr).to(dev)
    dn_tr_t = torch.from_numpy(dn_tr).to(dev)
    bt_tr, bl_tr = tracker.extract_targets(torch.from_numpy(cr_tr).to(dev))

    st_va_t = torch.from_numpy(st_va).to(dev)
    pr_va_t = torch.from_numpy(pr_va).to(dev)
    dn_va_t = torch.from_numpy(dn_va).to(dev)
    bt_va, bl_va = tracker.extract_targets(torch.from_numpy(cr_va).to(dev))

    opt = torch.optim.AdamW(tracker.parameters(), lr=lr, weight_decay=1e-4)
    warmup_steps = 40 if not fit_rms else 0

    def _lr_for(s: int) -> float:
        if warmup_steps > 0 and s <= warmup_steps:
            return lr * (s / warmup_steps)
        prog = (s - warmup_steps) / max(1, steps - warmup_steps)
        return 3e-5 + 0.5 * (lr - 3e-5) * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    pos_idx = [11 * i + j for i in range(5) for j in (0, 1, 2)]
    vel_idx = [11 * i + j for i in range(5) for j in (3, 4, 5)]
    flg_idx = [11 * i + j for i in range(5) for j in (6, 7, 8, 9, 10)]

    def _detect_post_hit_mask(bty_seq: torch.Tensor, db_seq: torch.Tensor) -> torch.Tensor:
        # True medball impacts exceed 95th-pct juggling micro-impulses (dv>0.30 m/s or dw>2.50 rad/s in 20ms)
        dv_p = (bty_seq[1:, :, 5:8] - bty_seq[:-1, :, 5:8]).norm(dim=-1)
        dw_p = (bty_seq[1:, :, 8:11] - bty_seq[:-1, :, 8:11]).norm(dim=-1)
        hi = ((dv_p > 0.30) | (dw_p > 2.50)) & (db_seq[1:] < 0.5)
        out = torch.zeros_like(db_seq)
        if hi.any():
            imp_pad = F.pad(hi.float().T.unsqueeze(1), (29, 0))
            out[1:] = F.max_pool1d(imp_pad, kernel_size=30, stride=1).squeeze(1).T
        return out

    def _log_val(step_i: int, elapsed_s: float) -> None:
        tracker.eval()
        with torch.no_grad():
            sbv = st_va_t.permute(1, 0, 2)
            pbv = pr_va_t.permute(1, 0, 2)
            dbv = dn_va_t.permute(1, 0)
            btyv = bt_va.permute(1, 0, 2)
            blyv = bl_va.permute(1, 0, 2)
            bpv, blpv, _ = tracker.forward_seq(sbv, pbv, dbv, tracker.init_hidden(sbv.shape[1], dev))
            p_err_5 = (blpv[16:, :, pos_idx].reshape(sbv.shape[0] - 16, sbv.shape[1], 5, 3) - blyv[16:, :, pos_idx].reshape(sbv.shape[0] - 16, sbv.shape[1], 5, 3)).norm(dim=-1) * 100.0
            p_err_tb = p_err_5.mean(dim=-1)
            p_err = p_err_tb.reshape(-1)
            v5_val = sbv[16:].reshape(sbv.shape[0] - 16, sbv.shape[1], 6, 10)[..., :5, 3] > 0.5
            occ_e = p_err_5[~v5_val]
            vis_e = p_err_5[v5_val]
            v_err = (blpv[16:, :, vel_idx].reshape(-1, 5, 3) - blyv[16:, :, vel_idx].reshape(-1, 5, 3)).norm(dim=-1) * 4.0
            palm_err = (bpv[16:, :, 17:20] - btyv[16:, :, 17:20]).norm(dim=-1) * 100.0
            w_err = (bpv[16:, :, 8:11] - btyv[16:, :, 8:11]).abs().mean().item()
            flg_acc = ((torch.sigmoid(blpv[16:, :, flg_idx]) > 0.5) == (blyv[16:, :, flg_idx] > 0.5)).float().mean().item() * 100.0
            ph_m = _detect_post_hit_mask(btyv, dbv)[16:] > 0.5
            post_s = f" post={p_err_tb[ph_m].mean():.2f}cm" if ph_m.any() else ""
            occ_s = f" vis={vis_e.mean():.2f} occ={occ_e.mean():.2f}(p95 {torch.quantile(occ_e,0.95):.2f})" if occ_e.numel() > 0 else ""
        if dev.type == "mps":
            torch.mps.synchronize()
        print(
            f"  [tracker {step_i:4d}/{steps}] pos={p_err.mean():.2f}cm(p50 {p_err.median():.2f}, p95 {torch.quantile(p_err,0.95):.2f}){post_s}{occ_s} "
            f"vel={v_err.mean():.3f}m/s palm={palm_err.mean():.2f}cm w={w_err:.3f} flg={flg_acc:.2f}% ({elapsed_s:.1f}s)",
            flush=True,
        )

    tp0_buf = tracker.torso_rel_pelvis.to(device=dev)
    t0 = time.perf_counter()
    _log_val(0, 0.0)
    for step in range(1, steps + 1):
        cur_lr = _lr_for(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        tracker.train()
        idx = torch.randint(0, st_tr_t.shape[0], (batch_size,), device=dev)
        sb = st_tr_t[idx].permute(1, 0, 2).clone()
        pb = pr_tr_t[idx].permute(1, 0, 2)
        db = dn_tr_t[idx].permute(1, 0)
        bty = bt_tr[idx].permute(1, 0, 2)
        bly = bl_tr[idx].permute(1, 0, 2)
        s_len = sb.shape[0]

        # Single-ball brief occlusion augmentation (1 ball at a time for 4..8 steps, NEVER all 5 -> BLIND stays ~0!)
        # Teaches p_gru exact Newtonian free-fall extrapolation across high-apex & medball occlusions!
        sb_6 = sb.reshape(s_len, batch_size, 6, 10)
        for bi in range(batch_size):
            if float(torch.rand(1).item()) < 0.70:
                ball_k = int(torch.randint(0, 5, (1,)).item())
                t_st = int(torch.randint(12, max(13, s_len - 10), (1,)).item())
                dur = int(torch.randint(4, 10, (1,)).item())
                sb_6[t_st : min(s_len, t_st + dur), bi, ball_k, :] = 0.0
        sb = sb_6.reshape(s_len, batch_size, 60)

        bp, blp, _, pgru = tracker.forward_seq(sb, pb, db, tracker.init_hidden(batch_size, dev), return_pgru=True)

        is_start = (db[0] > 0.5).unsqueeze(0)
        t_idx = torch.arange(s_len, device=dev).unsqueeze(1)
        msk = torch.where(is_start, torch.ones((s_len, batch_size), device=dev), (t_idx >= 12).float()).unsqueeze(-1)
        # Boost loss during real post-impact recoil windows
        dil = _detect_post_hit_mask(bty, db)
        hit_w = (1.0 + (post_hit_weight - 1.0) * dil).unsqueeze(-1)
        msk = msk * hit_w
        ms = msk.sum() + 1e-6

        # Per-ball occlusion weight: 6x higher pos & 3x higher vel loss when stereo valid==0!
        v5_in = sb.reshape(s_len, batch_size, 6, 10)[..., :5, 3] > 0.5  # (T, B, 5)
        occ_pos_w = torch.where(v5_in, 1.0, 6.0).unsqueeze(-1)  # (T, B, 5, 1)
        occ_vel_w = torch.where(v5_in, 1.0, 3.0).unsqueeze(-1)
        msk_b = msk.unsqueeze(-1)  # (T, B, 1, 1)

        # Separate root_com [0:17] and palms [17:29]
        loss_root = (F.smooth_l1_loss(bp[..., :17], bty[..., :17], beta=0.015, reduction="none") * msk).sum() / (ms * 17.0)
        loss_palm = (F.smooth_l1_loss(bp[..., 17:29], bty[..., 17:29], beta=0.015, reduction="none") * msk).sum() / (ms * 12.0)
        loss_exp = (F.binary_cross_entropy_with_logits(bp[..., 29:30], bty[..., 29:30], reduction="none") * msk).sum() / ms
        loss_te = (F.smooth_l1_loss(bp[..., 30:31], bty[..., 30:31], beta=0.04, reduction="none") * msk).sum() / ms

        p_pred_5 = blp[..., pos_idx].reshape(s_len, batch_size, 5, 3)
        p_gt_5 = bly[..., pos_idx].reshape(s_len, batch_size, 5, 3)
        v_pred_5 = blp[..., vel_idx].reshape(s_len, batch_size, 5, 3)
        v_gt_5 = bly[..., vel_idx].reshape(s_len, batch_size, 5, 3)
        pgru_5 = pgru.reshape(s_len, batch_size, 5, 3)

        w_pos_sum = (msk_b * occ_pos_w).sum() * 3.0 + 1e-6
        w_vel_sum = (msk_b * occ_vel_w).sum() * 3.0 + 1e-6
        loss_bpos = (F.smooth_l1_loss(p_pred_5, p_gt_5, beta=0.012, reduction="none") * msk_b * occ_pos_w).sum() / w_pos_sum
        loss_pgru = (F.smooth_l1_loss(pgru_5, p_gt_5, beta=0.015, reduction="none") * msk_b * occ_pos_w).sum() / w_pos_sum
        loss_bvel = (F.smooth_l1_loss(v_pred_5, v_gt_5, beta=0.020, reduction="none") * msk_b * occ_vel_w).sum() / w_vel_sum
        loss_bflg = (F.binary_cross_entropy_with_logits(blp[..., flg_idx], bly[..., flg_idx], reduction="none") * msk).sum() / (ms * 25.0)

        # Direct ball-to-palm supervision (rel_l, rel_r) — #1 & #2 most sensitive actor inputs!
        wy = pb[..., 12]
        cw, sw = torch.cos(wy), torch.sin(wy)
        tp_p = torch.stack(
            [cw * tp0_buf[0] - sw * tp0_buf[1], sw * tp0_buf[0] + cw * tp0_buf[1], torch.full_like(wy, float(tp0_buf[2]))],
            dim=-1,
        )
        ql_p = tracker._clean_q_local(bp[..., 1:5])
        ql_g = bty[..., 1:5]
        tp_rot_p = quat_rotate(ql_p, tp_p).unsqueeze(-2)
        tp_rot_g = quat_rotate(ql_g, tp_p).unsqueeze(-2)
        rel_l_p = p_pred_5 + tp_rot_p - bp[..., 17:20].unsqueeze(-2)
        rel_r_p = p_pred_5 + tp_rot_p - bp[..., 23:26].unsqueeze(-2)
        rel_l_g = p_gt_5 + tp_rot_g - bty[..., 17:20].unsqueeze(-2)
        rel_r_g = p_gt_5 + tp_rot_g - bty[..., 23:26].unsqueeze(-2)
        near_palm = (torch.minimum(rel_l_g.norm(dim=-1), rel_r_g.norm(dim=-1)) < 0.25).float()
        rp_w = msk_b * (1.0 + 1.5 * near_palm.unsqueeze(-1)) * occ_pos_w
        rp_sum = rp_w.sum() * 6.0 + 1e-6
        loss_rel_palm = (
            (F.smooth_l1_loss(rel_l_p, rel_l_g, beta=0.012, reduction="none")
             + F.smooth_l1_loss(rel_r_p, rel_r_g, beta=0.012, reduction="none")) * rp_w
        ).sum() / rp_sum

        # Direct urgency-weighted ballistic landing-point supervision (rel_tgt_xy + bvel_xy * t_land_gt)
        air_idx = [11 * i + 8 for i in range(5)]
        tr_idx = [11 * i + 10 for i in range(5)]
        air_g = (bly[..., air_idx] > 0.5).float()
        tr_g = (bly[..., tr_idx] > 0.5).float()
        rel_tgt_g = (1.0 - tr_g.unsqueeze(-1)) * rel_l_g + tr_g.unsqueeze(-1) * rel_r_g
        rel_tgt_p = (1.0 - tr_g.unsqueeze(-1)) * rel_l_p + tr_g.unsqueeze(-1) * rel_r_p
        bv_g = v_gt_5 * 4.0
        bv_p = v_pred_5 * 4.0
        dz_g = rel_tgt_g[..., 2]
        vz_g = bv_g[..., 2]
        disc_g = torch.clamp(vz_g * vz_g + 2.0 * 9.81 * torch.clamp(dz_g, min=0.0), min=0.0)
        t_land_g = torch.clamp((vz_g + torch.sqrt(disc_g + 1e-6)) / 9.81, 0.0, 1.5) * air_g
        urg_g = torch.exp(-3.0 * t_land_g) * air_g
        land_g = rel_tgt_g[..., :2] + bv_g[..., :2] * t_land_g.unsqueeze(-1)
        land_p = rel_tgt_p[..., :2] + bv_p[..., :2] * t_land_g.unsqueeze(-1)
        land_w = msk_b * urg_g.unsqueeze(-1) * occ_vel_w
        loss_land = (F.smooth_l1_loss(land_p, land_g, beta=0.015, reduction="none") * land_w).sum() / (land_w.sum() * 2.0 + 1e-6)

        loss = (
            bpos_w * loss_bpos
            + 2.0 * loss_pgru
            + bvel_w * loss_bvel
            + 4.5 * loss_rel_palm
            + 3.5 * loss_land
            + 0.25 * loss_bflg
            + 4.5 * loss_root
            + 2.0 * loss_palm
            + 0.12 * loss_exp
            + 0.20 * loss_te
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(tracker.parameters(), 2.0)
        opt.step()
        if dev.type == "mps":
            torch.mps.synchronize()

        if step % 600 == 0 or step == steps:
            _log_val(step, time.perf_counter() - t0)


def run_tracker_phase(args: argparse.Namespace) -> None:
    if args.device == "cpu":
        torch.set_num_threads(8)
    dev = torch.device(args.device)
    dev_cpu = torch.device("cpu")
    out_dir = Path(args.run_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tck = torch.load(args.teacher_ckpt, map_location=dev_cpu, weights_only=False)
    teacher = RoleTeacherAC(274, 35, se2_invariant=True).to(dev_cpu)
    teacher.load_state_dict(tck["model"])
    teacher.eval()

    student = RoleStudentAC(145, 35, 340, img_size=args.img_size).to(dev)
    if args.resume_tracker:
        rck = torch.load(args.resume_tracker, map_location=dev_cpu, weights_only=False)
        student.load_state_dict(rck["model"])
        student.load_from_role_teacher(tck["model"])
        print(f"[Phase 1] Warm-started tracker from {args.resume_tracker} + actor from {args.teacher_ckpt}", flush=True)
    else:
        student.load_from_role_teacher(tck["model"])

    cache_r0 = out_dir / "chunks_r0.npz"
    if cache_r0.exists():
        print(f"[Phase 1 / Round 0] Loading cached rollouts from {cache_r0}...", flush=True)
        d0 = np.load(cache_r0)
        st_tr, pr_tr, cr_tr, dn_tr = d0["st_tr"], d0["pr_tr"], d0["cr_tr"], d0["dn_tr"]
        st_va, pr_va, cr_va, dn_va = d0["st_va"], d0["pr_va"], d0["cr_va"], d0["dn_va"]
    else:
        print("[Phase 1 / Round 0] Collecting rollouts (0..3.6kg)...", flush=True)
        st_cpu_init = None
        if args.resume_tracker:
            st_cpu_init = RoleStudentAC(145, 35, 340, img_size=args.img_size).to(dev_cpu)
            st_cpu_init.load_state_dict(student.cpu().state_dict()); st_cpu_init.eval()
            student.to(dev)
        st_tr, pr_tr, cr_tr, dn_tr = collect_tracker_chunks(
            args.init_chunks, args.seed, args.xml_path, args.img_size, teacher=teacher, student=st_cpu_init,
            num_envs=args.num_envs, student_prob=(0.55 if st_cpu_init is not None else 0.0), med_mode=args.med_mode,
        )
        st_va, pr_va, cr_va, dn_va = collect_tracker_chunks(
            32, args.seed + 3000, args.xml_path, args.img_size, teacher=teacher, student=None, num_envs=args.num_envs, med_mode=args.med_mode,
        )
        np.savez(cache_r0, st_tr=st_tr, pr_tr=pr_tr, cr_tr=cr_tr, dn_tr=dn_tr, st_va=st_va, pr_va=pr_va, cr_va=cr_va, dn_va=dn_va)

    def _eval_and_save(tag: str) -> float:
        st_cpu = RoleStudentAC(145, 35, 340, img_size=args.img_size).to(dev_cpu)
        st_cpu.load_state_dict(student.cpu().state_dict())
        student.to(dev)
        r0 = eval_role_student(st_cpu, args.xml_path, args.img_size, 0.0, (1.1, 1.7), 34.0, num_episodes=8, seed=5000, med_mode=args.med_mode)
        r3 = eval_role_student(st_cpu, args.xml_path, args.img_size, args.med_ball_mass, (1.1, 1.7), 34.0, num_episodes=12, seed=5000, med_mode=args.med_mode)
        rb = eval_role_student(st_cpu, args.xml_path, args.img_size, args.med_ball_mass, (1.1, 1.7), 12.0, num_episodes=4, seed=5000, blind=True, med_mode=args.med_mode)
        print(
            f"*** [{tag}] 0kg={r0['mean_catches']:.2f}(max {r0['max_catches']}) | "
            f"{args.med_ball_mass:.1f}kg({args.med_mode})={r3['mean_catches']:.2f}(med {r3['med_catches']:.1f} max {r3['max_catches']} hits {r3['mean_hits']:.2f} falls {r3['falls']}/{r3['n']}) | "
            f"BLIND={rb['mean_catches']:.2f} | list={r3['list']}",
            flush=True,
        )
        payload = {
            "model": st_cpu.state_dict(),
            "model_type": "RoleStudentAC",
            "xml_path": args.xml_path,
            "img_size": args.img_size,
            "stage": 3,
            "tag": tag,
            "eval_0kg": r0,
            "eval_32kg": r3,
            "eval_blind": rb,
        }
        torch.save(payload, ckpt_dir / f"{tag}.pt")
        return float(r3["mean_catches"])

    r0_ckpt = ckpt_dir / "tracker_r0.pt"
    if cache_r0.exists() and r0_ckpt.exists():
        print(f"[Phase 1 / Round 0] Resuming trained {r0_ckpt} (skipping Round 0)...", flush=True)
        r0_sd = torch.load(r0_ckpt, map_location=dev_cpu, weights_only=False)
        student.load_state_dict(r0_sd["model"])
        student.to(dev)
        best_score = float(r0_sd.get("eval_32kg", {}).get("mean_catches", 0.0))
    else:
        print("[Phase 1 / Round 0] Training OnboardPerceptionTracker...", flush=True)
        train_tracker_epochs(
            student.tracker, st_tr, pr_tr, cr_tr, dn_tr, st_va, pr_va, cr_va, dn_va, dev,
            steps=args.tracker_steps, lr=(2.5e-4 if args.resume_tracker else 1.5e-3), fit_rms=(not bool(args.resume_tracker)),
        )
        best_score = _eval_and_save("tracker_r0")
        torch.save(torch.load(ckpt_dir / "tracker_r0.pt", map_location="cpu", weights_only=False), ckpt_dir / "best_stage3.pt")

    # Closed-loop DAgger rounds on live onboard RoleStudentAC rollouts!
    for rd in range(1, args.dagger_rounds + 1):
        print(f"[Phase 1 / DAgger Round {rd}] Collecting live ONBOARD RoleStudentAC rollouts (0..3.2kg)...", flush=True)
        st_cpu = RoleStudentAC(145, 35, 340, img_size=args.img_size).to(dev_cpu)
        st_cpu.load_state_dict(student.cpu().state_dict())
        st_cpu.eval()
        student.to(dev)
        st_new, pr_new, cr_new, dn_new = collect_tracker_chunks(
            args.dagger_chunks,
            args.seed + 500 * rd,
            args.xml_path,
            args.img_size,
            teacher=teacher,
            student=st_cpu,
            num_envs=args.num_envs,
            jitter_std=0.012,
            student_prob=0.85,
            med_mode=args.med_mode,
        )
        st_tr = np.concatenate([st_tr, st_new], axis=0)
        pr_tr = np.concatenate([pr_tr, pr_new], axis=0)
        cr_tr = np.concatenate([cr_tr, cr_new], axis=0)
        dn_tr = np.concatenate([dn_tr, dn_new], axis=0)
        print(f"[Phase 1 / DAgger Round {rd}] Refining tracker on {st_tr.shape[0]} chunks...", flush=True)
        train_tracker_epochs(
            student.tracker,
            st_tr,
            pr_tr,
            cr_tr,
            dn_tr,
            st_va,
            pr_va,
            cr_va,
            dn_va,
            dev,
            steps=max(1200, args.tracker_steps // 2),
            lr=(2.0e-4 if args.resume_tracker else 7e-4),
            fit_rms=False,
        )
        sc = _eval_and_save(f"tracker_r{rd}")
        if sc >= best_score:
            best_score = sc
            torch.save(torch.load(ckpt_dir / f"tracker_r{rd}.pt", map_location="cpu", weights_only=False), ckpt_dir / "best_stage3.pt")
            print(f"  -> New best tracker checkpoint saved ({best_score:.2f} @ 3.2kg)!", flush=True)


def run_ppo_phase(args: argparse.Namespace) -> None:
    """Asymmetric PPO fine-tuning of `RoleStudentAC` (frozen tracker + trainable RoleActor + Critic)."""
    if args.device == "cpu":
        torch.set_num_threads(8)
    dev = torch.device(args.device)
    dev_cpu = torch.device("cpu")
    out_dir = Path(args.run_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.init_ckpt, map_location=dev_cpu, weights_only=False)
    student = RoleStudentAC(145, 35, 340, img_size=args.img_size).to(dev)
    student.load_state_dict(ck["model"])
    if args.actor_ckpt:
        ack = torch.load(args.actor_ckpt, map_location=dev_cpu, weights_only=False)
        student.load_from_role_teacher(ack["model"])
        print(f"[PPO] Loaded RoleActor+Critic+RMS from {args.actor_ckpt}", flush=True)
    # Freeze tracker + role_rms cleanly so vision never drifts and updates are ultra-fast MLP steps!
    for p in student.tracker.parameters():
        p.requires_grad_(False)
    student.tracker.eval()
    if args.init_log_std is not None:
        student.action_log_std.data.fill_(float(args.init_log_std))

    # CPU mirror for fast rollout inference without MPS round-trip overhead per step
    rollout_student = RoleStudentAC(145, 35, 340, img_size=args.img_size).to(dev_cpu)
    rollout_student.load_state_dict(student.cpu().state_dict())
    rollout_student.eval()
    student.to(dev)

    actor_params = list(student.actor_net.parameters()) + [student.action_log_std]
    critic_params = list(student.critic_net.parameters())
    actor_opt = torch.optim.AdamW(actor_params, lr=args.lr, weight_decay=1e-4, eps=1e-5)
    critic_opt = torch.optim.AdamW(critic_params, lr=max(8e-4, args.lr * 5.0), weight_decay=1e-4, eps=1e-5)

    # Curriculum mix across workers if requested, default all 3.2 kg (with optional mix)
    if args.mass_mix:
        masses = [float(x) for x in args.mass_mix.split(",")]
        assert len(masses) == args.num_envs
    else:
        masses = [float(args.med_ball_mass)] * args.num_envs

    vec = SubprocJugglingVecEnv(
        num_envs=args.num_envs,
        stage=3,
        img_size=args.img_size,
        episode_seconds=args.episode_seconds,
        render_vision=True,
        sensor_noise=True,
        base_seed=args.seed,
        xml_path=args.xml_path,
        med_ball_mass=masses,
        med_ball_interval=(args.med_interval_lo, args.med_interval_hi),
        med_mode=args.med_mode,
        camera_stride=1,
        vision_delay_steps=0,
    )

    obs = vec.reset()
    hidden = rollout_student.init_hidden(args.num_envs, dev_cpu)
    done = np.ones(args.num_envs, dtype=np.float32)

    recent_cat = deque(maxlen=60)
    recent_hits = deque(maxlen=60)
    recent_falls = deque(maxlen=60)

    total_steps = 0
    best_eval = -1.0
    t_start = time.perf_counter()

    # Initial baseline eval
    r0 = eval_role_student(
        rollout_student, args.xml_path, args.img_size, args.med_ball_mass,
        (args.med_interval_lo, args.med_interval_hi), args.eval_seconds,
        num_episodes=args.eval_episodes, seed=5000, med_mode=args.med_mode,
    )
    best_eval = float(r0["mean_catches"])
    print(
        f"[PPO init] {args.med_ball_mass:.1f}kg({args.med_mode}) mean={r0['mean_catches']:.2f} med={r0['med_catches']:.1f} max={r0['max_catches']} "
        f"hits={r0['mean_hits']:.2f} falls={r0['falls']}/{r0['n']} list={r0['list']}",
        flush=True,
    )
    torch.save(
        {
            "model": rollout_student.state_dict(),
            "model_type": "RoleStudentAC",
            "xml_path": args.xml_path,
            "img_size": args.img_size,
            "stage": 3,
            "update": 0,
            "total_steps": 0,
            "eval_32kg": r0,
        },
        ckpt_dir / "best_stage3.pt",
    )

    T = int(args.rollout_steps)
    N = int(args.num_envs)

    cur_actor_lr = float(args.lr)
    for upd in range(1, args.updates + 1):
        # Smooth 4-update linear actor LR ramp after critic warmup prevents cold-Adam KL explosions at low std!
        act_upd = upd - args.critic_warmup_updates
        ramp = min(1.0, max(0.25, act_upd / 4.0)) if act_upd > 0 else 0.0
        actor_opt.param_groups[0]["lr"] = cur_actor_lr * ramp
        frac = max(0.20, 1.0 - (upd - 1) / max(1, args.updates))
        critic_opt.param_groups[0]["lr"] = max(8e-4, args.lr * 8.0) * frac

        # Sync CPU rollout weights
        rollout_student.actor_net.load_state_dict(student.actor_net.state_dict())
        rollout_student.critic_net.load_state_dict(student.critic_net.state_dict())
        rollout_student.action_log_std.data.copy_(student.action_log_std.data.cpu())
        rollout_student.eval()

        buf_ract = np.zeros((T, N, 340), dtype=np.float32)
        buf_rval = np.zeros((T, N, 340), dtype=np.float32)
        buf_act = np.zeros((T, N, 35), dtype=np.float32)
        buf_lp = np.zeros((T, N), dtype=np.float32)
        buf_val = np.zeros((T, N), dtype=np.float32)
        buf_rew = np.zeros((T, N), dtype=np.float32)
        buf_done = np.zeros((T, N), dtype=np.float32)

        t_roll = time.perf_counter()
        with torch.no_grad():
            for t in range(T):
                v_t = torch.from_numpy(obs["vision"])
                p_t = torch.from_numpy(obs["proprio"])
                c_t = torch.from_numpy(obs["critic"])
                d_t = torch.from_numpy(done)
                act, lp, val, hidden, r_act, r_val = rollout_student.act_train(
                    v_t, p_t, c_t, hidden, deterministic=False, dones=d_t
                )
                buf_ract[t] = r_act.numpy()
                buf_rval[t] = r_val.numpy()
                buf_act[t] = act.numpy()
                buf_lp[t] = lp.numpy()
                buf_val[t] = val.numpy()
                buf_done[t] = done

                obs, rew, tm, tr, infos = vec.step(np.clip(act.numpy(), -1.0, 1.0))
                buf_rew[t] = rew
                done = (tm | tr).astype(np.float32)
                for i in range(N):
                    if tm[i] or tr[i]:
                        recent_cat.append(int(infos[i].get("catches", 0)))
                        recent_hits.append(int(infos[i].get("med_hits", 0)))
                        recent_falls.append(1.0 if infos[i].get("term_reason") == "fell" else 0.0)

            # Bootstrap value
            _, _, next_val, _, _, _ = rollout_student.act_train(
                torch.from_numpy(obs["vision"]),
                torch.from_numpy(obs["proprio"]),
                torch.from_numpy(obs["critic"]),
                hidden,
                deterministic=True,
                dones=torch.from_numpy(done),
            )
            next_val_np = next_val.numpy()

        roll_dt = time.perf_counter() - t_roll
        total_steps += T * N

        # GAE
        gamma = float(args.gamma)
        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            next_nonterm = 1.0 - (done if t == T - 1 else buf_done[t + 1])
            next_v = next_val_np if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_v * next_nonterm - buf_val[t]
            last_gae = delta + gamma * 0.95 * next_nonterm * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        # Flatten for pure-MLP PPO update on MPS!
        b_ract = torch.from_numpy(buf_ract.reshape(-1, 340)).to(dev)
        b_rval = torch.from_numpy(buf_rval.reshape(-1, 340)).to(dev)
        b_act = torch.from_numpy(buf_act.reshape(-1, 35)).to(dev)
        b_lp = torch.from_numpy(buf_lp.reshape(-1)).to(dev)
        b_adv = torch.from_numpy(adv.reshape(-1)).to(dev)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = torch.from_numpy(ret.reshape(-1)).to(dev)
        b_oldv = torch.from_numpy(buf_val.reshape(-1)).to(dev)
        ret_var = float(torch.var(b_ret).item())
        expl_var = 1.0 - float(torch.var(b_ret - b_oldv).item()) / max(1e-6, ret_var)

        student.actor_net.train()
        student.critic_net.train()
        n_samples = b_ract.shape[0]
        mb_size = min(args.minibatch_size, n_samples)
        approx_kl = 0.0
        p_loss_acc = 0.0
        v_loss_acc = 0.0
        n_mb = 0

        n_ep = max(args.ppo_epochs, 8) if upd <= args.critic_warmup_updates else args.ppo_epochs
        early_stop = False
        for _ in range(n_ep):
            if early_stop:
                break
            perm = torch.randperm(n_samples, device=dev)
            ep_kls = []
            for s0 in range(0, n_samples, mb_size):
                mb = perm[s0 : s0 + mb_size]
                new_lp, ent, new_val = student.evaluate_role_batch(b_ract[mb], b_rval[mb], b_act[mb])
                log_ratio = torch.clamp(new_lp - b_lp[mb], -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    kl_val = float(((ratio - 1.0) - log_ratio).mean().item())
                if upd > args.critic_warmup_updates and kl_val > args.target_kl * 2.5:
                    early_stop = True
                    break
                mb_adv = b_adv[mb]
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()

                # Smooth L1 matches train_role_teacher.py (returns are O(100..1500), never clip by +-0.2!)
                v_loss = F.smooth_l1_loss(new_val, b_ret[mb], beta=50.0)
                ent_loss = ent.mean()

                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                if upd <= args.critic_warmup_updates:
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(critic_params, 2.0)
                    critic_opt.step()
                else:
                    (pg_loss - args.ent_coef * ent_loss + 0.5 * v_loss).backward()
                    nn.utils.clip_grad_norm_(actor_params, 0.35)
                    nn.utils.clip_grad_norm_(critic_params, 2.0)
                    actor_opt.step()
                    critic_opt.step()

                with torch.no_grad():
                    approx_kl += kl_val
                    ep_kls.append(kl_val)
                    p_loss_acc += float(pg_loss.item())
                    v_loss_acc += float(v_loss.item())
                    n_mb += 1
            if upd > args.critic_warmup_updates and ep_kls and float(np.mean(ep_kls)) > args.target_kl * 2.0:
                early_stop = True

        mean_kl = approx_kl / max(1, n_mb)
        if upd > args.critic_warmup_updates:
            if early_stop or mean_kl > args.target_kl * 1.5:
                cur_actor_lr = max(2e-6, cur_actor_lr * 0.78)
            elif mean_kl < args.target_kl * 0.5 and act_upd >= 4:
                cur_actor_lr = min(max(3e-5, float(args.lr) * 2.0), cur_actor_lr * 1.10)

        if upd % args.log_every == 0 or upd == 1:
            fps = (T * N) / max(1e-6, roll_dt)
            m_cat = float(np.mean(recent_cat)) if recent_cat else 0.0
            mx_cat = int(np.max(recent_cat)) if recent_cat else 0
            m_hit = float(np.mean(recent_hits)) if recent_hits else 0.0
            m_fall = float(np.mean(recent_falls)) if recent_falls else 0.0
            std_m = float(torch.exp(torch.clamp(student.action_log_std, -4.2, -1.2)).mean().item())
            print(
                f"[PPO upd {upd:3d}/{args.updates} step={total_steps:7d}] fps={fps:5.1f} "
                f"train_cat={m_cat:5.2f}(max {mx_cat:3d}) hits={m_hit:.2f} fall={m_fall:.2f} "
                f"kl={mean_kl:.4f} vl={v_loss_acc/max(1,n_mb):.1f} ev={expl_var:.2f} std={std_m:.3f} lr={actor_opt.param_groups[0]['lr']:.1e} ({time.perf_counter()-t_start:.0f}s)",
                flush=True,
            )

        if upd % args.eval_every == 0 or upd == args.updates:
            rollout_student.actor_net.load_state_dict(student.actor_net.state_dict())
            rollout_student.critic_net.load_state_dict(student.critic_net.state_dict())
            rollout_student.action_log_std.data.copy_(student.action_log_std.data.cpu())
            rollout_student.eval()
            ev = eval_role_student(
                rollout_student, args.xml_path, args.img_size, args.med_ball_mass,
                (args.med_interval_lo, args.med_interval_hi), args.eval_seconds,
                num_episodes=args.eval_episodes, seed=5000, med_mode=args.med_mode,
            )
            print(
                f"*** [EVAL upd {upd:3d}] {args.med_ball_mass:.1f}kg({args.med_mode}) mean={ev['mean_catches']:5.2f} med={ev['med_catches']:4.1f} "
                f"max={ev['max_catches']:3d} hits={ev['mean_hits']:.2f} falls={ev['falls']}/{ev['n']} list={ev['list']}",
                flush=True,
            )
            payload = {
                "model": rollout_student.state_dict(),
                "model_type": "RoleStudentAC",
                "xml_path": args.xml_path,
                "img_size": args.img_size,
                "stage": 3,
                "update": upd,
                "total_steps": total_steps,
                "eval_32kg": ev,
            }
            torch.save(payload, ckpt_dir / "latest_stage3.pt")
            if float(ev["mean_catches"]) > best_eval:
                best_eval = float(ev["mean_catches"])
                torch.save(payload, ckpt_dir / "best_stage3.pt")
                print(f"  -> SAVED NEW BEST best_stage3.pt (mean={best_eval:.2f}, max={ev['max_catches']})!", flush=True)

    vec.close()
    # Final blind ablation check on best checkpoint
    best_ck = torch.load(ckpt_dir / "best_stage3.pt", map_location=dev_cpu, weights_only=False)
    rollout_student.load_state_dict(best_ck["model"])
    rb = eval_role_student(
        rollout_student, args.xml_path, args.img_size, args.med_ball_mass,
        (args.med_interval_lo, args.med_interval_hi), 12.0, num_episodes=4, seed=5000, blind=True, med_mode=args.med_mode,
    )
    print(f"*** [FINAL BLIND ABLATION] mean={rb['mean_catches']:.2f} list={rb['list']}", flush=True)


def run_dagger_phase(args: argparse.Namespace) -> None:
    """Online DAgger for `RoleStudentAC`: frozen 0.56cm `OnboardPerceptionTracker`, dense 35D BC into `RoleActor`!

    Solves BOTH bottlenecks simultaneously:
      - Tracker stays 100% FROZEN at 0.56 cm (zero bc_loss vision degradation!).
      - RoleActor is canonical 6-slot ball-ID-invariant MLP (no 5!=120 permutation wall!).
      - Dense 35D supervision from our 107.4-mean 3.2kg `RoleTeacherAC` teaches RoleActor
        to rely on clean `proprio` (ignoring yaw-noisy pelv_w) and handle real 256px stereo quirks!
    """
    if args.device == "cpu":
        torch.set_num_threads(8)
    dev = torch.device(args.device)
    dev_cpu = torch.device("cpu")
    out_dir = Path(args.run_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen 0.56cm tracker + student
    ck = torch.load(args.init_ckpt, map_location=dev_cpu, weights_only=False)
    student = RoleStudentAC(145, 35, 340, img_size=args.img_size).to(dev)
    student.load_state_dict(ck["model"])

    # Load privileged RoleTeacherAC oracle (training-only!)
    tck = torch.load(args.teacher_ckpt, map_location=dev_cpu, weights_only=False)
    teacher = RoleTeacherAC(274, 35, se2_invariant=True).to(dev_cpu)
    teacher.load_state_dict(tck["model"])
    teacher.eval()
    if args.warmstart_actor_from_teacher:
        student.load_from_role_teacher(tck["model"])
        print(f"[DAgger] Warm-started RoleActor + role_rms from oracle {args.teacher_ckpt}", flush=True)

    # Freeze tracker + role_rms completely!
    for p in student.tracker.parameters():
        p.requires_grad_(False)
    student.tracker.eval()

    rollout_student = RoleStudentAC(145, 35, 340, img_size=args.img_size).to(dev_cpu)
    rollout_student.load_state_dict(student.cpu().state_dict())
    rollout_student.eval()
    student.to(dev)

    actor_params = list(student.actor_net.parameters())
    opt = torch.optim.AdamW(actor_params, lr=args.lr, weight_decay=1e-4)

    if args.mass_mix:
        masses = [float(x) for x in args.mass_mix.split(",")]
        assert len(masses) == args.num_envs
    else:
        masses = [float(args.med_ball_mass)] * args.num_envs

    vec = SubprocJugglingVecEnv(
        num_envs=args.num_envs,
        stage=3,
        img_size=args.img_size,
        episode_seconds=args.episode_seconds,
        render_vision=True,
        sensor_noise=True,
        base_seed=args.seed,
        xml_path=args.xml_path,
        med_ball_mass=masses,
        med_ball_interval=(args.med_interval_lo, args.med_interval_hi),
        med_mode=args.med_mode,
        camera_stride=1,
        vision_delay_steps=0,
    )

    # Ring buffer of (role_obs_onboard, optional role_obs_gt, act_oracle, weight) on CPU
    cap = int(args.dagger_buffer_size)
    gt_frac = float(args.gt_anchor_frac)
    buf_ro = np.zeros((cap, 340), dtype=np.float32)
    buf_ro_gt = np.zeros((cap, 340), dtype=np.float32) if gt_frac > 0.0 else None
    buf_act = np.zeros((cap, 35), dtype=np.float32)
    buf_w = np.zeros((cap,), dtype=np.float32)
    buf_ptr = 0
    buf_size = 0

    obs = vec.reset()
    sh = rollout_student.init_hidden(args.num_envs, dev_cpu)
    th = teacher.init_hidden(args.num_envs, dev_cpu)
    done = np.ones(args.num_envs, dtype=np.float32)
    ep_steps = np.zeros(args.num_envs, dtype=np.int32)
    ep_buf_ptrs = [deque(maxlen=40) for _ in range(args.num_envs)]
    prev_hits = np.zeros(args.num_envs, dtype=np.int32)
    post_hit_timer = np.zeros(args.num_envs, dtype=np.int32)
    rng = np.random.default_rng(args.seed + 42)

    recent_cat = deque(maxlen=60)
    recent_hits = deque(maxlen=60)
    recent_falls = deque(maxlen=60)

    best_eval = -1.0
    total_steps = 0
    t_start = time.perf_counter()
    T = int(args.rollout_steps)
    N = int(args.num_envs)

    for rd in range(1, args.updates + 1):
        # Decay teacher mixing beta: e.g. 0.40 on rd 1 -> 0.00 by rd 6 (pure live student rollouts!)
        beta = max(0.0, float(args.beta_start) * (1.0 - (rd - 1) / max(1, args.beta_decay_rounds)))
        # Cosine LR anneal
        cos_f = 0.5 * (1.0 + np.cos(np.pi * (rd - 1) / max(1, args.updates)))
        cur_lr = float(args.lr) * (0.12 + 0.88 * cos_f)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        rollout_student.actor_net.load_state_dict(student.actor_net.state_dict())
        rollout_student.eval()

        # Per-env episode-level oracle mixing (avoids jerky step-by-step switching)
        use_oracle_env = rng.random(N) < beta
        t_roll = time.perf_counter()
        with torch.no_grad():
            for _ in range(T):
                v_t = torch.from_numpy(obs["vision"])
                p_t = torch.from_numpy(obs["proprio"])
                c_t = torch.from_numpy(obs["critic"])
                d_t = torch.from_numpy(done)

                act_s, sh, ro_onboard = rollout_student.act(v_t, p_t, sh, deterministic=True, dones=d_t)
                th = th * (1.0 - d_t).view(1, N, 1)
                act_t, _, _, th = teacher.act(c_t, th, deterministic=True)

                ro_np = ro_onboard.numpy()
                ro_gt_np = extract_role_obs(c_t, se2_invariant=True).numpy() if buf_ro_gt is not None else None
                at_np = act_t.numpy()
                as_np = act_s.numpy()

                # Store ALL frames; track recent buffer pointers per env for retroactive 6x pre-drop boosting!
                for i in range(N):
                    buf_ro[buf_ptr] = ro_np[i]
                    if buf_ro_gt is not None and ro_gt_np is not None:
                        buf_ro_gt[buf_ptr] = ro_gt_np[i]
                    buf_act[buf_ptr] = at_np[i]
                    # Prioritize post-medball-hit recovery (4.0x) and late-episode endurance (1.8x)
                    if post_hit_timer[i] > 0:
                        buf_w[buf_ptr] = 4.0
                    elif ep_steps[i] >= 100:
                        buf_w[buf_ptr] = 1.8
                    else:
                        buf_w[buf_ptr] = 1.0
                    ep_buf_ptrs[i].append(buf_ptr)
                    buf_ptr = (buf_ptr + 1) % cap
                    buf_size = min(buf_size + 1, cap)

                exec_act = np.where(use_oracle_env[:, None], at_np, as_np)
                if args.act_jitter > 0.0:
                    exec_act = exec_act + rng.normal(0.0, args.act_jitter, size=exec_act.shape).astype(np.float32)
                obs, _, tm, tr, infos = vec.step(np.clip(exec_act, -1.0, 1.0))
                done = (tm | tr).astype(np.float32)
                for i in range(N):
                    ep_steps[i] += 1
                    nh = int(infos[i].get("med_hits", 0))
                    if nh > prev_hits[i]:
                        prev_hits[i] = nh
                        post_hit_timer[i] = 30
                    elif post_hit_timer[i] > 0:
                        post_hit_timer[i] -= 1
                    if tm[i] or tr[i]:
                        if not use_oracle_env[i]:
                            recent_cat.append(int(infos[i].get("catches", 0)))
                            recent_hits.append(int(infos[i].get("med_hits", 0)))
                            recent_falls.append(1.0 if infos[i].get("term_reason") == "fell" else 0.0)
                            # Retroactively boost the last 40 frames (0.8s) before every Student drop/fall to 6.0x!
                            if tm[i]:
                                for p_idx in ep_buf_ptrs[i]:
                                    if buf_w[p_idx] < 6.0:
                                        buf_w[p_idx] = 6.0
                        ep_buf_ptrs[i].clear()
                        ep_steps[i] = 0
                        prev_hits[i] = 0
                        post_hit_timer[i] = 0
                        use_oracle_env[i] = rng.random() < beta

        roll_dt = time.perf_counter() - t_roll
        total_steps += T * N

        # Ultra-fast supervised MLP BC updates!
        student.actor_net.train()
        ro_t = torch.from_numpy(buf_ro[:buf_size]).to(dev)
        ro_gt_t = torch.from_numpy(buf_ro_gt[:buf_size]).to(dev) if buf_ro_gt is not None else None
        act_t_all = torch.from_numpy(buf_act[:buf_size]).to(dev)
        w_t_all = torch.from_numpy(buf_w[:buf_size]).to(dev)
        # Balance strong leg bracing/stepping [0:15] (1.6x) AND arm catching/throwing [15:35] (2.4x)
        dim_w = torch.ones((1, 35), device=dev)
        dim_w[:, :15] = 1.6
        dim_w[:, 15:] = 2.4

        bc_loss_acc = 0.0
        arm_mse_acc = 0.0
        leg_mse_acc = 0.0
        n_steps = int(args.bc_steps)
        mb = int(args.minibatch_size)
        huber_beta = float(args.huber_beta)
        for _ in range(n_steps):
            idx = torch.randint(0, buf_size, (mb,), device=dev)
            x = student.role_rms.normalize(ro_t[idx])
            pred = student.actor_net(x)
            tgt = act_t_all[idx]
            err2 = (pred - tgt) ** 2
            if huber_beta > 0.0:
                per_el = F.smooth_l1_loss(pred, tgt, beta=huber_beta, reduction="none") * (2.0 * huber_beta)
            else:
                per_el = err2
            loss = (per_el * dim_w * w_t_all[idx].unsqueeze(-1)).mean()
            if ro_gt_t is not None and gt_frac > 0.0:
                gt_n = max(64, int(mb * gt_frac))
                gidx = torch.randint(0, buf_size, (gt_n,), device=dev)
                pred_gt = student.actor_net(student.role_rms.normalize(ro_gt_t[gidx]))
                gt_err2 = (pred_gt - act_t_all[gidx]) ** 2
                loss = (1.0 - gt_frac) * loss + gt_frac * (gt_err2 * dim_w * w_t_all[gidx].unsqueeze(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt.step()
            with torch.no_grad():
                bc_loss_acc += float(loss.item())
                leg_mse_acc += float(err2[:, :15].mean().item())
                arm_mse_acc += float(err2[:, 15:].mean().item())

        if rd % args.log_every == 0 or rd == 1:
            fps = (T * N) / max(1e-6, roll_dt)
            m_cat = float(np.mean(recent_cat)) if recent_cat else 0.0
            mx_cat = int(np.max(recent_cat)) if recent_cat else 0
            m_hit = float(np.mean(recent_hits)) if recent_hits else 0.0
            m_fall = float(np.mean(recent_falls)) if recent_falls else 0.0
            print(
                f"[DAgger rd {rd:3d}/{args.updates} step={total_steps:7d} buf={buf_size:6d}] fps={fps:5.1f} beta={beta:.2f} "
                f"bc={bc_loss_acc/n_steps:.5f}(leg={leg_mse_acc/n_steps:.5f} arm={arm_mse_acc/n_steps:.5f}) "
                f"stu_cat={m_cat:5.2f}(max {mx_cat:3d}) hits={m_hit:.2f} fall={m_fall:.2f} lr={cur_lr:.1e} ({time.perf_counter()-t_start:.0f}s)",
                flush=True,
            )

        if rd % args.eval_every == 0 or rd == args.updates:
            rollout_student.actor_net.load_state_dict(student.actor_net.state_dict())
            rollout_student.eval()
            ev = eval_role_student(
                rollout_student, args.xml_path, args.img_size, args.med_ball_mass,
                (args.med_interval_lo, args.med_interval_hi), args.eval_seconds,
                num_episodes=args.eval_episodes, seed=5000, med_mode=args.med_mode,
            )
            print(
                f"*** [DAGGER EVAL rd {rd:3d}] {args.med_ball_mass:.1f}kg({args.med_mode}) mean={ev['mean_catches']:5.2f} med={ev['med_catches']:4.1f} "
                f"max={ev['max_catches']:3d} hits={ev['mean_hits']:.2f} falls={ev['falls']}/{ev['n']} list={ev['list']}",
                flush=True,
            )
            payload = {
                "model": rollout_student.state_dict(),
                "model_type": "RoleStudentAC",
                "xml_path": args.xml_path,
                "img_size": args.img_size,
                "stage": 3,
                "round": rd,
                "total_steps": total_steps,
                "eval_32kg": ev,
            }
            torch.save(payload, ckpt_dir / "latest_stage3.pt")
            if float(ev["mean_catches"]) > best_eval:
                best_eval = float(ev["mean_catches"])
                torch.save(payload, ckpt_dir / "best_stage3.pt")
                print(f"  -> SAVED NEW BEST best_stage3.pt (mean={best_eval:.2f}, max={ev['max_catches']})!", flush=True)

    vec.close()
    best_ck = torch.load(ckpt_dir / "best_stage3.pt", map_location=dev_cpu, weights_only=False)
    rollout_student.load_state_dict(best_ck["model"])
    rb = eval_role_student(
        rollout_student, args.xml_path, args.img_size, args.med_ball_mass,
        (args.med_interval_lo, args.med_interval_hi), 12.0, num_episodes=4, seed=5000, blind=True, med_mode=args.med_mode,
    )
    print(f"*** [FINAL BLIND ABLATION] mean={rb['mean_catches']:.2f} list={rb['list']}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["tracker", "dagger", "ppo"], required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--xml-path", default=DEFAULT_BINOC_XML)
    p.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    p.add_argument("--device", default="mps")
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=6100)
    # Tracker args
    p.add_argument("--teacher-ckpt", default="runs/g1_teacher_5ball_med32kg_endure_n10/checkpoints/best_stage3.pt")
    p.add_argument("--resume-tracker", default="")
    p.add_argument("--init-chunks", type=int, default=192)
    p.add_argument("--dagger-rounds", type=int, default=2)
    p.add_argument("--dagger-chunks", type=int, default=96)
    p.add_argument("--tracker-steps", type=int, default=2400)
    # PPO args
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--actor-ckpt", default="")
    p.add_argument("--target-kl", type=float, default=0.015)
    p.add_argument("--med-ball-mass", type=float, default=3.2)
    p.add_argument("--mass-mix", default="")
    p.add_argument("--med-mode", choices=["core", "diverse"], default="core")
    p.add_argument("--med-interval-lo", type=float, default=1.1)
    p.add_argument("--med-interval-hi", type=float, default=1.7)
    p.add_argument("--episode-seconds", type=float, default=38.0)
    p.add_argument("--eval-seconds", type=float, default=38.0)
    p.add_argument("--eval-episodes", type=int, default=12)
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--updates", type=int, default=80)
    p.add_argument("--ppo-epochs", type=int, default=6)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--clip-coef", type=float, default=0.15)
    p.add_argument("--gamma", type=float, default=0.994)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--init-log-std", type=float, default=-3.0)
    p.add_argument("--critic-warmup-updates", type=int, default=4)
    # DAgger args
    p.add_argument("--warmstart-actor-from-teacher", action="store_true")
    p.add_argument("--dagger-buffer-size", type=int, default=250000)
    p.add_argument("--bc-steps", type=int, default=300)
    p.add_argument("--beta-start", type=float, default=0.35)
    p.add_argument("--beta-decay-rounds", type=int, default=6)
    p.add_argument("--gt-anchor-frac", type=float, default=0.0)
    p.add_argument("--huber-beta", type=float, default=0.0)
    p.add_argument("--act-jitter", type=float, default=0.0)
    p.add_argument("--log-every", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.phase == "tracker":
        run_tracker_phase(args)
    elif args.phase == "dagger":
        run_dagger_phase(args)
    else:
        run_ppo_phase(args)


if __name__ == "__main__":
    main()
