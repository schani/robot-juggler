"""On-policy DAgger distillation: Privileged Teacher -> Strictly Sensor-Only Stereo-Vision Student.

Zero-cheating guarantee:
  - The Teacher (`PrivilegedTeacherAC`) is used ONLY during training to label recovery
    actions on visited states (analogous to a Privileged Critic in Asymmetric RL).
  - The Student (`AsymmetricJugglingAC`) NEVER receives `critic_obs` or any ground-truth
    ball/root state — ONLY 25 Hz 48x48 stereo RGB eyes (with 20 ms latency & shot noise)
    + proprioception + noisy IMUs + tactile sensors.
  - Every evaluation calls `model.act(vis, prop, hidden, critic_obs=None)` and ALSO logs
    a blind-eye ablation check to prove genuine closed-loop visual control.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_juggler.env import G1JugglingEnv
from robot_juggler.model import AsymmetricJugglingAC
from robot_juggler.model_builder import GENERATED_SCENE_PATH, build_g1_juggling_xml
from robot_juggler.train import evaluate_and_record, select_device
from robot_juggler.train_role_teacher import RoleTeacherAC
from robot_juggler.train_teacher import PrivilegedTeacherAC
from robot_juggler.vec_env import SubprocJugglingVecEnv


@torch.no_grad()
def eval_student_with_ablation(
    student: AsymmetricJugglingAC,
    stage: int,
    device: torch.device,
    img_size: int,
    num_episodes: int = 8,
    seed: int = 1000,
    video_path: Path | None = None,
    xml_path: str | None = None,
    med_ball_mass: float = 0.0,
    med_ball_interval: tuple[float, float] = (1.6, 2.5),
    episode_seconds: float = 12.0,
    camera_stride: int = 2,
    vision_delay_steps: int = 1,
) -> dict[str, float]:
    """Evaluate strictly sensor-only Student + blind-eye ablation proof."""
    stats = evaluate_and_record(
        student,
        stage=stage,
        device=device,
        img_size=img_size,
        video_path=video_path,
        num_episodes=num_episodes,
        seed=seed,
        xml_path=xml_path,
        med_ball_mass=med_ball_mass,
        med_ball_interval=med_ball_interval,
        episode_seconds=episode_seconds,
        camera_stride=camera_stride,
        vision_delay_steps=vision_delay_steps,
    )
    # Quick 4-episode blind ablation (vision=0) to prove genuine visual closed-loop control
    student.eval()
    env = G1JugglingEnv(
        stage=stage,
        img_size=img_size,
        episode_seconds=episode_seconds,
        render_vision=False,
        camera_stride=camera_stride,
        vision_delay_steps=vision_delay_steps,
        sensor_noise=True,
        respawn_on_drop=False,
        xml_path=xml_path,
        med_ball_mass=med_ball_mass,
        med_ball_interval=med_ball_interval,
        seed=seed,
    )
    blind_cats, blind_rets = [], []
    for ep in range(min(4, num_episodes)):
        obs, _ = env.reset(seed=seed + ep)
        hidden = student.init_hidden(1, device)
        ret = 0.0
        info = {"cascade_catches": 0}
        while True:
            vis_t = torch.zeros((1, 6, img_size, img_size), dtype=torch.uint8, device=device)
            prop_t = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
            act, _, _, hidden = student.act(vis_t, prop_t, hidden, critic_obs=None, deterministic=True)
            obs, r, term, trunc, info = env.step(np.clip(act.squeeze(0).cpu().numpy(), -1.0, 1.0))
            ret += r
            if term or trunc:
                break
        blind_cats.append(info["cascade_catches"])
        blind_rets.append(ret)
    env.close()
    student.train()
    stats["blind_cascade"] = float(np.mean(blind_cats))
    stats["blind_return"] = float(np.mean(blind_rets))
    return stats


def distill(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    vid_dir = run_dir / "videos"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    # Build custom stereo-optics scene XML if non-default FoV or IPD requested (unless explicit --xml provided)
    xml_path: str | None = args.xml if args.xml else None
    if xml_path is None and (abs(args.eye_fovy - 105.0) > 1e-3 or abs(args.eye_ipd - 0.063) > 1e-4):
        custom_xml = GENERATED_SCENE_PATH.parent / f"g1_juggling_fov{int(round(args.eye_fovy))}_ipd{int(round(args.eye_ipd * 1000))}.xml"
        build_g1_juggling_xml(custom_xml, eye_fovy=args.eye_fovy, eye_ipd=args.eye_ipd)
        xml_path = str(custom_xml)
        print(f"[dagger] Built custom optics XML: {custom_xml.name} (fovy={args.eye_fovy} deg, ipd={args.eye_ipd*100:.1f} cm)", flush=True)
    elif xml_path is not None:
        print(f"[dagger] Using explicit XML: {xml_path}", flush=True)

    # 1. Load frozen Privileged Teacher (training oracle ONLY)
    t_ckpt = torch.load(args.teacher_ckpt, map_location=device, weights_only=False)
    clean_n = max(0, min(args.clean_env_count, args.num_envs - 1)) if args.med_ball_mass > 0.0 else 0
    env_masses = [0.0] * clean_n + [float(args.med_ball_mass)] * (args.num_envs - clean_n)
    med_interval = (float(args.med_interval_min), float(args.med_interval_max))
    if clean_n > 0:
        print(f"[dagger] Mixed env masses: {clean_n} clean (0.0kg) + {args.num_envs - clean_n} heavy ({args.med_ball_mass:.1f}kg, interval={med_interval})", flush=True)
    vec_env = SubprocJugglingVecEnv(
        num_envs=args.num_envs,
        stage=args.stage,
        img_size=args.img_size,
        episode_seconds=args.episode_seconds,
        render_vision=True,
        sensor_noise=True,
        base_seed=args.seed,
        xml_path=xml_path,
        med_ball_mass=env_masses,
        med_ball_interval=med_interval,
        camera_stride=args.camera_stride,
        vision_delay_steps=args.vision_delay_steps,
    )

    if t_ckpt.get("arch") == "RoleTeacherAC":
        t_se2 = bool(t_ckpt.get("se2_invariant", t_ckpt.get("args", {}).get("se2_invariant", False)))
        teacher: nn.Module = RoleTeacherAC(
            critic_dim=vec_env.critic_dim,
            action_dim=vec_env.action_dim,
            se2_invariant=t_se2,
        ).to(device)
    else:
        t_se2 = False
        teacher = PrivilegedTeacherAC(
            critic_dim=vec_env.critic_dim,
            action_dim=vec_env.action_dim,
            hidden_dim=int(t_ckpt.get("args", {}).get("hidden_dim", 256)),
        ).to(device)
    teacher.load_state_dict(t_ckpt["model"], strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[dagger] Loaded frozen Teacher ({t_ckpt.get('arch', 'PrivilegedTeacherAC')}, se2={t_se2}) from {args.teacher_ckpt} (step={t_ckpt.get('global_step', 0):,})", flush=True)

    # 2. Initialize strictly sensor-only Stereo-Vision Student
    student = AsymmetricJugglingAC(
        img_size=args.img_size,
        proprio_dim=vec_env.proprio_dim,
        critic_dim=vec_env.critic_dim,
        action_dim=vec_env.action_dim,
        hidden_dim=args.hidden_dim,
        split_ballistic_head=args.split_ballistic_head,
        predict_body_vel=args.predict_body_vel,
        role_sorted_arms=args.role_sorted_arms,
        upright_role_slots=args.upright_role_slots,
        pure_arm_slots=args.pure_arm_slots,
        soft_role_attn=args.soft_role_attn,
        vis_arch=args.vis_arch,
    ).to(device)

    # Warm-start Critic from Teacher if shapes match (238-dim)
    with torch.no_grad():
        if t_ckpt.get("arch") != "RoleTeacherAC":
            student.critic_net.load_state_dict(teacher.critic_net.state_dict())
        student.critic_rms.load_state_dict(teacher.obs_rms.state_dict())

    if args.resume:
        s_ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        src_sd = s_ckpt["model"]
        cur_sd = student.state_dict()
        compat = {}
        sliced = 0
        for k, v in src_sd.items():
            if k not in cur_sd:
                continue
            if cur_sd[k].shape == v.shape:
                compat[k] = v
            elif k in ("leg_head.0.weight", "arm_head.0.weight") and cur_sd[k].ndim == 2 and v.ndim == 2 and cur_sd[k].shape[0] == v.shape[0] and cur_sd[k].shape[1] > v.shape[1]:
                expanded = torch.zeros_like(cur_sd[k])
                expanded[:, : v.shape[1]] = v
                compat[k] = expanded
                sliced += 1
        student.load_state_dict(compat, strict=False)
        print(f"[dagger] Warm-started Student from {args.resume} ({len(compat)}/{len(cur_sd)} tensors, expanded={sliced})", flush=True)

    if args.vision_init:
        v_sd = torch.load(args.vision_init, map_location=device, weights_only=False)
        student.vision_encoder.load_state_dict(v_sd["vision_encoder"])
        student.vis_aux_head.load_state_dict(v_sd["vis_aux_head"])
        print(f"[dagger] Loaded calibrated StereoVisionEncoder from {args.vision_init}", flush=True)

    # Set clean exploration stds for later PPO fine-tuning
    with torch.no_grad():
        student.action_log_std[:15].fill_(float(np.log(0.045)))
        student.action_log_std[15:].fill_(float(np.log(0.065)))

    if args.freeze_vision:
        for p in student.vision_encoder.parameters():
            p.requires_grad_(False)
        for p in student.vis_aux_head.parameters():
            p.requires_grad_(False)
        print("[dagger] Froze vision_encoder + vis_aux_head (cached vis_f fast-DAgger mode)", flush=True)

    student_params = [
        p for n, p in student.named_parameters()
        if p.requires_grad and not n.startswith("critic_net.") and n != "action_log_std"
    ]
    head_params = [
        p for n, p in student.named_parameters()
        if n.startswith(("arm_head.", "arm_soft_enc.", "palm_head.", "role_flag_head."))
    ]
    full_iters = max(1, args.iters - args.freeze_backbone_iters)
    optimizer = torch.optim.AdamW(student_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=full_iters, eta_min=args.lr * 0.15
    )
    head_optimizer = torch.optim.AdamW(head_params, lr=args.head_warmup_lr, weight_decay=1e-4) if args.freeze_backbone_iters > 0 and head_params else None

    # Action weighting: keep legs/waist crisp under heavy impacts while emphasizing arms/hands
    act_weights = torch.ones(vec_env.action_dim, device=device)
    act_weights[15:] = args.arm_weight if args.arm_weight > 0.0 else (1.25 if args.med_ball_mass > 0.0 else 1.4)

    # Sequence Replay Buffers:
    #   1) Anchor buffer (permanent clean Teacher trajectories -> prevents forgetting catches 5..53!)
    #   2) Live DAgger ring buffer (recent Student + mixed recovery trajectories!)
    N = args.num_envs
    T = args.rollout_steps
    S = args.seq_len
    assert T % S == 0, "rollout_steps must be divisible by seq_len"
    chunks_per_iter = (T // S) * N
    max_chunks = args.buffer_chunks
    anchor_iters = args.anchor_iters
    max_anchor = chunks_per_iter * anchor_iters

    if args.freeze_vision:
        rb_vis = np.zeros((max_chunks, S, student.vis_dim), dtype=np.float32)
    else:
        rb_vis = np.zeros((max_chunks, S, 6, args.img_size, args.img_size), dtype=np.uint8)
    rb_prop = np.zeros((max_chunks, S, vec_env.proprio_dim), dtype=np.float32)
    rb_crit = np.zeros((max_chunks, S, vec_env.critic_dim), dtype=np.float32)
    rb_tact = np.zeros((max_chunks, S, vec_env.action_dim), dtype=np.float32)
    rb_done = np.zeros((max_chunks, S), dtype=np.float32)
    rb_valid = np.ones((max_chunks, S), dtype=np.float32)
    rb_impact = np.zeros((max_chunks,), dtype=np.bool_)
    rb_size = 0
    rb_ptr = 0

    if args.freeze_vision:
        ab_vis = np.zeros((max_anchor, S, student.vis_dim), dtype=np.float32)
    else:
        ab_vis = np.zeros((max_anchor, S, 6, args.img_size, args.img_size), dtype=np.uint8)
    ab_prop = np.zeros((max_anchor, S, vec_env.proprio_dim), dtype=np.float32)
    ab_crit = np.zeros((max_anchor, S, vec_env.critic_dim), dtype=np.float32)
    ab_tact = np.zeros((max_anchor, S, vec_env.action_dim), dtype=np.float32)
    ab_done = np.zeros((max_anchor, S), dtype=np.float32)
    ab_valid = np.ones((max_anchor, S), dtype=np.float32)
    ab_size = 0

    vis_pos_idx = [3 + 7 * bi + j for bi in range(student.num_balls) for j in (1, 2, 3)]
    obs = vec_env.reset()
    t_hidden = teacher.init_hidden(N, device)
    s_hidden = student.init_hidden(N, device)
    prev_done = np.ones(N, dtype=np.float32)  # Mark step 0 as clean episode start!

    # Per-env controller selection (True = Teacher acts for this episode, False = Student acts!)
    use_teacher_env = np.ones(N, dtype=np.bool_)
    prev_med_hits_env = np.zeros(N, dtype=np.int32)
    impact_boost_rem = np.zeros(N, dtype=np.int32)
    best_eval_score = -1e9
    total_env_steps = 0
    metrics_file = run_dir / "metrics.jsonl"
    t_start = time.perf_counter()

    try:
        for it in range(1, args.iters + 1):
            # Hold beta=1.0 for first `anchor_iters` (build pristine 53-catch anchor + converge imitation!),
            # then decay smoothly to min_beta so Student learns 100% closed-loop self-recovery!
            if it <= anchor_iters:
                beta = 1.0
            elif it <= args.beta_decay_iters:
                frac = (it - anchor_iters) / max(1, args.beta_decay_iters - anchor_iters)
                beta = max(args.min_beta, 0.75 * ((1.0 - frac) ** 1.3))
            else:
                beta = args.min_beta

            # ---- 1. Collect Stereo-Vision Rollout with Teacher Labels ----
            t_roll = time.perf_counter()
            student.eval()
            buf_vis = np.zeros((T, N, 6, args.img_size, args.img_size), dtype=np.uint8)
            buf_prop = np.zeros((T, N, vec_env.proprio_dim), dtype=np.float32)
            buf_crit = np.zeros((T, N, vec_env.critic_dim), dtype=np.float32)
            buf_tact = np.zeros((T, N, vec_env.action_dim), dtype=np.float32)
            buf_done = np.zeros((T, N), dtype=np.float32)
            buf_valid = np.ones((T, N), dtype=np.float32)

            ep_cats_t, ep_cats_s = [], []
            for t in range(T):
                buf_vis[t] = obs["vision"]
                buf_prop[t] = obs["proprio"]
                buf_crit[t] = obs["critic"]
                buf_done[t] = prev_done

                if np.any(prev_done > 0.5):
                    mask = torch.from_numpy(1.0 - prev_done).to(device).view(1, N, 1)
                    t_hidden = t_hidden * mask
                    s_hidden = s_hidden * mask
                    for i in range(N):
                        if prev_done[i] > 0.5:
                            use_teacher_env[i] = bool(np.random.rand() < beta)

                vis_t = torch.from_numpy(obs["vision"]).to(device)
                prop_t = torch.from_numpy(obs["proprio"]).to(device)
                crit_t = torch.from_numpy(obs["critic"]).to(device)

                with torch.no_grad():
                    t_act_t, _, _, t_hidden = teacher.act(crit_t, t_hidden, deterministic=True)
                    s_act_t, _, _, s_hidden = student.act(vis_t, prop_t, s_hidden, critic_obs=None, deterministic=True)

                t_act_np = np.clip(t_act_t.cpu().numpy(), -0.995, 0.995)
                s_act_np = np.clip(s_act_t.cpu().numpy(), -1.0, 1.0)
                buf_tact[t] = t_act_np

                exec_act = np.where(use_teacher_env[:, None], t_act_np, s_act_np)
                # Tiny exploration jitter on Teacher rollouts helps Student generalize recovery!
                if beta > 0.0 and args.teacher_noise > 0.0:
                    noise = np.random.normal(0.0, args.teacher_noise, size=exec_act.shape).astype(np.float32)
                    exec_act = np.where(use_teacher_env[:, None], np.clip(exec_act + noise, -1.0, 1.0), exec_act)

                obs, _, terms, truncs, infos = vec_env.step(exec_act)
                dones = np.logical_or(terms, truncs)
                prev_done = dones.astype(np.float32)
                for i in range(N):
                    h_now = int(infos[i].get("med_hits", 0))
                    if h_now > prev_med_hits_env[i]:
                        impact_boost_rem[i] = 50  # 1.0s critical post-impact recovery window!
                    prev_med_hits_env[i] = h_now
                    if impact_boost_rem[i] > 0:
                        buf_valid[t, i] = float(args.impact_weight)
                        impact_boost_rem[i] -= 1
                    if terms[i] and args.crash_mask_steps > 0:
                        # Mask unrecoverable dying frames right before a drop/fall from BC loss
                        for k in range(args.crash_mask_steps):
                            tk = t - k
                            if tk < 0:
                                break
                            buf_valid[tk, i] = 0.0
                            if buf_done[tk, i] > 0.5:
                                break
                    if dones[i]:
                        prev_med_hits_env[i] = 0
                        impact_boost_rem[i] = 0
                        c = int(infos[i].get("cascade_catches", 0))
                        if i >= clean_n:
                            if use_teacher_env[i]:
                                ep_cats_t.append(c)
                            else:
                                ep_cats_s.append(c)
                total_env_steps += N

            # Update Student's proprio & upright arm normalizers cleanly during early iterations
            has_arm_rms = student.upright_role_slots or student.soft_role_attn
            if args.freeze_backbone_iters > 0:
                if has_arm_rms and it <= args.freeze_backbone_iters:
                    with torch.no_grad():
                        v_all = torch.from_numpy(buf_vis).to(device)
                        p_all = torch.from_numpy(buf_prop).to(device)
                        d_all = torch.from_numpy(buf_done).to(device)
                        ai_all, go_all, _ = student._actor_features_seq(
                            v_all, p_all, d_all, student.init_hidden(N, device)
                        )
                        student.decode_action(ai_all, go_all, proprio=p_all, update_arm_rms=True)
            elif it <= 15:
                student.proprio_rms.update(torch.from_numpy(buf_prop).to(device))
                if has_arm_rms:
                    with torch.no_grad():
                        v_all = torch.from_numpy(buf_vis).to(device)
                        p_all = torch.from_numpy(buf_prop).to(device)
                        d_all = torch.from_numpy(buf_done).to(device)
                        ai_all, go_all, _ = student._actor_features_seq(
                            v_all, p_all, d_all, student.init_hidden(N, device)
                        )
                        student.decode_action(ai_all, go_all, proprio=p_all, update_arm_rms=True)

            # Precompute cached vis_f features once if --freeze-vision
            if args.freeze_vision:
                with torch.no_grad():
                    v_flat_cpu = buf_vis.reshape(T * N, 6, args.img_size, args.img_size)
                    visf_chunks = []
                    for s0 in range(0, T * N, 512):
                        vt_c = torch.from_numpy(v_flat_cpu[s0 : s0 + 512]).to(device)
                        visf_chunks.append(student.vision_encoder(vt_c).cpu().numpy())
                    buf_vis_store = np.concatenate(visf_chunks, axis=0).reshape(T, N, student.vis_dim)
            else:
                buf_vis_store = buf_vis

            # Push chunks into anchor buffer (first anchor_iters) & live ring buffer
            for ci in range(T // S):
                s0, s1 = ci * S, (ci + 1) * S
                for ei in range(N):
                    if ab_size < max_anchor:
                        ab_vis[ab_size] = buf_vis_store[s0:s1, ei]
                        ab_prop[ab_size] = buf_prop[s0:s1, ei]
                        ab_crit[ab_size] = buf_crit[s0:s1, ei]
                        ab_tact[ab_size] = buf_tact[s0:s1, ei]
                        ab_done[ab_size] = buf_done[s0:s1, ei]
                        ab_valid[ab_size] = buf_valid[s0:s1, ei]
                        ab_size += 1
                    rb_vis[rb_ptr] = buf_vis_store[s0:s1, ei]
                    rb_prop[rb_ptr] = buf_prop[s0:s1, ei]
                    rb_crit[rb_ptr] = buf_crit[s0:s1, ei]
                    rb_tact[rb_ptr] = buf_tact[s0:s1, ei]
                    rb_done[rb_ptr] = buf_done[s0:s1, ei]
                    rb_valid[rb_ptr] = buf_valid[s0:s1, ei]
                    rb_impact[rb_ptr] = bool(buf_valid[s0:s1, ei].max() > 1.01)
                    rb_ptr = (rb_ptr + 1) % max_chunks
                    rb_size = min(rb_size + 1, max_chunks)
            roll_dt = time.perf_counter() - t_roll

            # ---- 2. Supervised Sequence DAgger Updates on MPS ----
            t_upd = time.perf_counter()
            student.train()
            bc_losses, aux_losses, vaux_losses = [], [], []
            burn_in = min(12, S // 4)
            t_idx = torch.arange(S, device=device).unsqueeze(1)  # (S, 1)

            for _ in range(args.grad_steps):
                bs = min(args.batch_chunks, rb_size)
                if it > anchor_iters and ab_size > 0:
                    imp_pool = np.flatnonzero(rb_impact[:rb_size])
                    if args.onpolicy_focus:
                        n_anc = max(1, int(bs * 0.10))
                        n_imp = int(bs * 0.20) if len(imp_pool) > 0 else 0
                        n_live = bs - n_anc - n_imp
                        recent_w = min(rb_size, 2 * chunks_per_iter)
                        n_new = int(n_live * 0.75)
                    else:
                        n_anc = max(2, int(bs * 0.30))
                        n_imp = int(bs * 0.30) if len(imp_pool) > 0 else 0
                        n_live = bs - n_anc - n_imp
                        recent_w = chunks_per_iter
                        n_new = min(n_live // 2, chunks_per_iter)
                    n_old = n_live - n_new
                    recent_start = (rb_ptr - recent_w) % max_chunks
                    new_idx = (recent_start + np.random.randint(0, recent_w, size=n_new)) % max_chunks
                    old_idx = np.random.randint(0, rb_size, size=n_old)
                    imp_idx = imp_pool[np.random.randint(0, len(imp_pool), size=n_imp)] if n_imp > 0 else np.empty(0, dtype=np.int64)
                    live_idx = np.concatenate([new_idx, old_idx, imp_idx])
                    anc_idx = np.random.randint(0, ab_size, size=n_anc)

                    v_np = np.concatenate([rb_vis[live_idx], ab_vis[anc_idx]], axis=0)
                    p_np = np.concatenate([rb_prop[live_idx], ab_prop[anc_idx]], axis=0)
                    c_np = np.concatenate([rb_crit[live_idx], ab_crit[anc_idx]], axis=0)
                    a_np = np.concatenate([rb_tact[live_idx], ab_tact[anc_idx]], axis=0)
                    d_np = np.concatenate([rb_done[live_idx], ab_done[anc_idx]], axis=0)
                    m_np = np.concatenate([rb_valid[live_idx], ab_valid[anc_idx]], axis=0)
                else:
                    idx = np.random.randint(0, rb_size, size=bs)
                    v_np, p_np, c_np, a_np, d_np, m_np = (
                        rb_vis[idx], rb_prop[idx], rb_crit[idx], rb_tact[idx], rb_done[idx], rb_valid[idx]
                    )

                # Shape (S, B, ...)
                v_b = torch.from_numpy(v_np).permute(1, 0, 2).to(device) if v_np.ndim == 3 else torch.from_numpy(v_np).permute(1, 0, 2, 3, 4).to(device)
                p_b = torch.from_numpy(p_np).permute(1, 0, 2).to(device)
                c_b = torch.from_numpy(c_np).permute(1, 0, 2).to(device)
                a_b = torch.from_numpy(a_np).permute(1, 0, 2).to(device)
                d_b = torch.from_numpy(d_np).permute(1, 0).to(device)
                m_b = torch.from_numpy(m_np).permute(1, 0).to(device)

                # Zero-init h0 + burn-in mask ONLY on mid-episode chunks + crash-frame mask!
                h0_b = student.init_hidden(bs, device)
                is_ep_start = (d_b[0] > 0.5).unsqueeze(0)  # (1, B)
                step_mask = torch.where(is_ep_start, torch.ones((S, bs), device=device), (t_idx >= burn_in).float()) * m_b

                actor_in, gru_out, vis_f = student._actor_features_seq(v_b, p_b, d_b, h0_b)
                # CRITICAL: apply exact same bounded decoding as student.act()!
                pred_act = student.decode_action(actor_in, gru_out, proprio=p_b)

                diff = pred_act - a_b
                bc_l1 = F.smooth_l1_loss(pred_act, a_b, beta=0.10, reduction="none")
                bc_l2 = 0.5 * diff.pow(2)
                w_mask = step_mask.unsqueeze(-1) * act_weights.view(1, 1, -1)
                bc_loss = ((bc_l1 + bc_l2) * w_mask).sum() / (w_mask.sum() + 1e-6)

                # Auxiliary perception losses (training-only! Mask out unrecoverable crash frames too!)
                valid_aux = (m_b > 0.0).float().unsqueeze(-1)
                aux_targets, aux_masks = student.extract_aux_targets(c_b, vec_env.proprio_dim)
                aux_pred = student.aux_head(gru_out)
                am = aux_masks * valid_aux
                aux_loss = ((aux_pred - aux_targets).pow(2) * am).sum() / (am.sum() + 1e-6)

                neck_q = student._vis_aux_cond(p_b)
                if args.freeze_vision:
                    with torch.no_grad():
                        vis_aux_pred = student.vis_aux_head(torch.cat([vis_f, neck_q], dim=-1))
                        vt = aux_targets[..., vis_pos_idx]
                        upright_vis = (aux_targets[..., :3].norm(dim=-1, keepdim=True) < 0.35).float()
                        vm = aux_masks[..., vis_pos_idx] * upright_vis * valid_aux
                        vaux_loss = ((vis_aux_pred - vt).pow(2) * vm).sum() / (vm.sum() + 1e-6)
                else:
                    vis_aux_pred = student.vis_aux_head(torch.cat([vis_f, neck_q], dim=-1))
                    vt = aux_targets[..., vis_pos_idx]
                    # Body-frame targets are yaw-invariant; only gate extreme >20deg tilts
                    upright_vis = (aux_targets[..., :3].norm(dim=-1, keepdim=True) < 0.35).float()
                    vm = aux_masks[..., vis_pos_idx] * upright_vis * valid_aux
                    vaux_loss = ((vis_aux_pred - vt).pow(2) * vm).sum() / (vm.sum() + 1e-6)

                bvel_loss = torch.tensor(0.0, device=device)
                if student.predict_body_vel and student.body_vel_head is not None:
                    bvel_tgt = student.extract_body_vel_targets(c_b, vec_env.proprio_dim)
                    bvel_pred = student.body_vel_head(gru_out)
                    bvel_loss = ((bvel_pred - bvel_tgt).pow(2) * valid_aux).sum() / (valid_aux.sum() * 6.0 + 1e-6)

                upright_aux_loss = torch.tensor(0.0, device=device)
                if (student.upright_role_slots or student.soft_role_attn) and student.palm_head is not None and student.role_flag_head is not None:
                    palm_tgt = student.extract_palm_targets(c_b, vec_env.proprio_dim)
                    palm_pred = student.palm_head(student.proprio_rms.normalize(p_b))
                    palm_loss = ((palm_pred - palm_tgt).pow(2) * valid_aux).sum() / (valid_aux.sum() * 12.0 + 1e-6)

                    air_tgt, tgt_r_tgt, act_m = student.extract_role_flag_targets(c_b, vec_env.proprio_dim)
                    f_logits = student.role_flag_head(actor_in)
                    nb = student.num_balls
                    f_mask = act_m * valid_aux
                    air_bce = F.binary_cross_entropy_with_logits(f_logits[..., :nb], air_tgt, reduction="none")
                    tgt_bce = F.binary_cross_entropy_with_logits(f_logits[..., nb:], tgt_r_tgt, reduction="none")
                    flag_loss = ((air_bce + tgt_bce) * f_mask).sum() / (2.0 * f_mask.sum() + 1e-6)
                    upright_aux_loss = 0.5 * palm_loss + 0.25 * flag_loss

                loss = bc_loss + args.aux_coef * (aux_loss + 0.5 * bvel_loss + upright_aux_loss) + (0.0 if args.freeze_vision else args.vis_aux_coef * vaux_loss)
                active_opt = head_optimizer if (head_optimizer is not None and it <= args.freeze_backbone_iters) else optimizer
                active_params = head_params if (head_optimizer is not None and it <= args.freeze_backbone_iters) else student_params
                active_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(active_params, 1.0)
                active_opt.step()

                bc_losses.append(bc_loss.item())
                aux_losses.append(aux_loss.item())
                vaux_losses.append(vaux_loss.item())

            if head_optimizer is None or it > args.freeze_backbone_iters:
                scheduler.step()
            upd_dt = time.perf_counter() - t_upd

            t_cas = float(np.mean(ep_cats_t)) if ep_cats_t else -1.0
            s_cas = float(np.mean(ep_cats_s)) if ep_cats_s else -1.0
            rec = {
                "iter": it,
                "steps": total_env_steps,
                "beta": round(beta, 3),
                "bc": round(float(np.mean(bc_losses)), 5),
                "aux": round(float(np.mean(aux_losses)), 4),
                "vaux": round(float(np.mean(vaux_losses)), 4),
                "t_cas": round(t_cas, 2),
                "s_cas": round(s_cas, 2),
                "lr": (head_optimizer if (head_optimizer is not None and it <= args.freeze_backbone_iters) else optimizer).param_groups[0]["lr"],
                "roll_s": round(roll_dt, 1),
                "upd_s": round(upd_dt, 1),
                "elapsed_m": round((time.perf_counter() - t_start) / 60.0, 2),
            }
            print(
                f"[DAgger {it:3d}/{args.iters} | steps={total_env_steps:7,d} | beta={beta:.2f}] "
                f"bc={rec['bc']:.5f} aux={rec['aux']:.4f} vaux={rec['vaux']:.4f} "
                f"t_cas={t_cas:5.2f} s_cas={s_cas:5.2f} lr={rec['lr']:.1e} "
                f"(r={rec['roll_s']}s u={rec['upd_s']}s)",
                flush=True,
            )
            with metrics_file.open("a") as f:
                f.write(json.dumps(rec) + "\n")

            if it % args.eval_every == 0 or it == args.iters:
                vid_path = vid_dir / f"student_dagger_it{it}.mp4"
                ev = eval_student_with_ablation(
                    student,
                    stage=args.stage,
                    device=device,
                    img_size=args.img_size,
                    num_episodes=12,
                    seed=8800,
                    video_path=vid_path,
                    xml_path=xml_path,
                    med_ball_mass=args.med_ball_mass,
                    med_ball_interval=med_interval,
                    episode_seconds=args.episode_seconds,
                    camera_stride=args.camera_stride,
                    vision_delay_steps=args.vision_delay_steps,
                )
                print(
                    f"  [STUDENT SENSOR-ONLY EVAL @ it {it}] "
                    f"ret={ev['eval_return']:+.1f} len={ev['eval_len']:.1f} "
                    f"thr={ev['eval_throws']:.2f} cat={ev['eval_catches']:.2f} "
                    f"cas={ev['eval_cascade']:.2f} max_cat={ev['eval_max_catches']:.0f} "
                    f"hits={ev.get('eval_med_hits', 0.0):.2f} fall={ev.get('eval_fall_rate', 0.0):.2f} "
                    f"| BLIND_ABLATION: cas={ev['blind_cascade']:.2f} ret={ev['blind_return']:+.1f}",
                    flush=True,
                )
                ckpt_payload = {
                    "model": student.state_dict(),
                    "global_step": total_env_steps,
                    "stage": args.stage,
                    "args": vars(args),
                    "eval": ev,
                }
                torch.save(ckpt_payload, ckpt_dir / "latest.pt")
                score = ev["eval_return"] + 120.0 * ev["eval_cascade"] + 40.0 * ev["eval_max_catches"]
                if score > best_eval_score:
                    best_eval_score = score
                    torch.save(ckpt_payload, ckpt_dir / f"best_stage{args.stage}.pt")
    finally:
        torch.save(
            {
                "model": student.state_dict(),
                "global_step": total_env_steps,
                "stage": args.stage,
                "args": vars(args),
            },
            ckpt_dir / "latest.pt",
        )
        vec_env.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DAgger distillation: Privileged Teacher -> Stereo-Vision Student")
    p.add_argument("--teacher-ckpt", type=str, required=True)
    p.add_argument("--run-dir", type=str, default="runs/g1_student_dagger_v1")
    p.add_argument("--stage", type=int, default=3)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--img-size", type=int, default=48)
    p.add_argument("--camera-stride", type=int, default=2)
    p.add_argument("--vision-delay-steps", type=int, default=1)
    p.add_argument("--vis-arch", type=str, default="legacy", choices=["legacy", "hd", "binoc"])
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--episode-seconds", type=float, default=12.0)
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--anchor-iters", type=int, default=6)
    p.add_argument("--beta-decay-iters", type=int, default=35)
    p.add_argument("--min-beta", type=float, default=0.0)
    p.add_argument("--teacher-noise", type=float, default=0.015)
    p.add_argument("--buffer-chunks", type=int, default=1600)
    p.add_argument("--batch-chunks", type=int, default=32)
    p.add_argument("--grad-steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--aux-coef", type=float, default=0.35)
    p.add_argument("--vis-aux-coef", type=float, default=1.5)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--vision-init", type=str, default="runs/calibrated_stereo_vision_12x12.pt")
    p.add_argument("--eye-fovy", type=float, default=105.0, help="Stereo camera vertical/horizontal FoV in degrees")
    p.add_argument("--eye-ipd", type=float, default=0.063, help="Stereo camera baseline / interpupillary distance in meters")
    p.add_argument("--xml", type=str, default="", help="Optional explicit MJCF XML path (e.g. 5-ball scene)")
    p.add_argument("--med-ball-mass", type=float, default=0.0, help="Medicine ball mass in kg (>0 enables 360-deg throws)")
    p.add_argument("--med-interval-min", type=float, default=1.6, help="Min pause (s) after park before next med-ball throw")
    p.add_argument("--med-interval-max", type=float, default=2.5, help="Max pause (s) after park before next med-ball throw")
    p.add_argument("--clean-env-count", type=int, default=0, help="Number of clean (0kg) anchor envs to mix with med-ball envs")
    p.add_argument("--crash-mask-steps", type=int, default=8, help="Mask last K steps before early termination from BC loss")
    p.add_argument("--impact-weight", type=float, default=1.0, help="BC loss weight multiplier for 1.0s post-impact recovery frames")
    p.add_argument("--split-ballistic-head", action="store_true", help="Use high-capacity split leg/arm heads with onboard predicted ballistic features")
    p.add_argument("--predict-body-vel", action="store_true", help="Supervise onboard GRU pelvis_vel + com_vel head for post-impact recoil compensation")
    p.add_argument("--role-sorted-arms", action="store_true", help="Feed permutation-invariant role-sorted onboard ball slots into arm_head")
    p.add_argument("--upright-role-slots", action="store_true", help="Use onboard gravity-aligned role-sorted ball/palm slots and high-capacity normalized arm_head")
    p.add_argument("--pure-arm-slots", action="store_true", help="Feed ONLY normalized proprio + upright_role_slots to arm_head (no vision/GRU pollution)")
    p.add_argument("--soft-role-attn", action="store_true", help="Smooth C^inf SoftRoleArmEncoder over onboard balls + actor_in + proprio")
    p.add_argument("--freeze-backbone-iters", type=int, default=0, help="Warm up arm/palm/flag heads with vision/GRU/leg_head frozen for first N iters")
    p.add_argument("--freeze-vision", action="store_true", help="Freeze calibrated vision_encoder and cache vis_f for ~20x faster DAgger updates")
    p.add_argument("--head-warmup-lr", type=float, default=4e-4, help="LR during --freeze-backbone-iters")
    p.add_argument("--onpolicy-focus", action="store_true", help="Prioritize recent on-policy Student drift chunks (52%% recent / 20%% impact / 10%% anchor)")
    p.add_argument("--arm-weight", type=float, default=0.0, help="Optional BC action-loss weight override for arm/hand joints [15:]")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    distill(parse_args())
