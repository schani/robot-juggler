"""Asymmetric Actor-Critic PPO trainer for full standing Unitree G1 stereo-vision juggling.

Features:
  - Parallel MuJoCo stereo-vision workers (`SubprocJugglingVecEnv`) + PyTorch MPS GPU updates
  - Exact recurrent PPO (chunked GRU sequences with episode-boundary hidden resets)
  - Auxiliary visual perception loss (bootstraps stereo 3D ball tracking without feeding
    privileged state to the Actor)
  - Automatic curriculum progression (Stage 0 -> 1 -> 2 -> 3) with checkpointing & MP4 eval videos
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robot_juggler.env import G1JugglingEnv
from robot_juggler.model import AsymmetricJugglingAC
from robot_juggler.model_builder import GENERATED_SCENE_PATH, build_g1_juggling_xml
from robot_juggler.vec_env import SubprocJugglingVecEnv


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_and_record(
    model: AsymmetricJugglingAC,
    stage: int,
    device: torch.device,
    img_size: int,
    video_path: Path | None = None,
    num_episodes: int = 3,
    seed: int = 1000,
    xml_path: str | None = None,
    med_ball_mass: float = 0.0,
    med_ball_interval: tuple[float, float] = (1.6, 2.5),
    episode_seconds: float = 12.0,
    camera_stride: int = 2,
    vision_delay_steps: int = 1,
) -> dict[str, float]:
    """Evaluate strictly sensor-only Actor (NO critic inputs used!) and optionally save MP4."""
    model.eval()
    env = G1JugglingEnv(
        stage=stage,
        img_size=img_size,
        episode_seconds=episode_seconds,
        render_vision=True,
        camera_stride=camera_stride,
        vision_delay_steps=vision_delay_steps,
        sensor_noise=True,
        respawn_on_drop=False,  # Strict evaluation: episode ends on first drop!
        xml_path=xml_path,
        med_ball_mass=med_ball_mass,
        med_ball_interval=med_ball_interval,
        seed=seed,
    )
    ep_returns = []
    ep_lengths = []
    ep_catches = []
    ep_throws = []
    ep_cascade = []
    ep_med_hits = []
    ep_falls = []
    frames: list[np.ndarray] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        hidden = model.init_hidden(1, device)
        ret = 0.0
        steps = 0
        info = {"catches": 0, "throws": 0, "cascade_catches": 0, "med_hits": 0, "fell": False}
        while True:
            vis_t = torch.from_numpy(obs["vision"]).unsqueeze(0).to(device)
            prop_t = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
            # Notice: critic_obs=None -> Actor runs 100% purely from onboard sensors!
            action, _, _, hidden = model.act(vis_t, prop_t, hidden, critic_obs=None, deterministic=True)
            obs, r, term, trunc, info = env.step(np.clip(action.squeeze(0).cpu().numpy(), -1.0, 1.0))
            ret += r
            steps += 1
            if video_path is not None and ep == 0 and steps % 2 == 0:
                frames.append(env.render_eval_frame(width=320, height=320))
            if term or trunc:
                break
        ep_returns.append(ret)
        ep_lengths.append(steps)
        ep_catches.append(info["catches"])
        ep_throws.append(info["throws"])
        ep_cascade.append(info["cascade_catches"])
        ep_med_hits.append(info.get("med_hits", 0))
        ep_falls.append(float(bool(info.get("fell", False))))

    env.close()
    if video_path is not None and frames:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(video_path), frames, fps=25)

    model.train()
    return {
        "eval_return": float(np.mean(ep_returns)),
        "eval_len": float(np.mean(ep_lengths)),
        "eval_catches": float(np.mean(ep_catches)),
        "eval_throws": float(np.mean(ep_throws)),
        "eval_cascade": float(np.mean(ep_cascade)),
        "eval_max_catches": float(np.max(ep_catches)),
        "eval_med_hits": float(np.mean(ep_med_hits)),
        "eval_fall_rate": float(np.mean(ep_falls)),
    }


def train(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    vid_dir = run_dir / "videos"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    xml_path: str | None = args.xml if args.xml else None
    if xml_path is None and (abs(args.eye_fovy - 105.0) > 1e-3 or abs(args.eye_ipd - 0.063) > 1e-4):
        custom_xml = GENERATED_SCENE_PATH.parent / f"g1_juggling_fov{int(round(args.eye_fovy))}_ipd{int(round(args.eye_ipd * 1000))}.xml"
        build_g1_juggling_xml(custom_xml, eye_fovy=args.eye_fovy, eye_ipd=args.eye_ipd)
        xml_path = str(custom_xml)

    clean_n = max(0, min(args.clean_env_count, args.num_envs - 1)) if args.med_ball_mass > 0.0 else 0
    env_masses = [0.0] * clean_n + [float(args.med_ball_mass)] * (args.num_envs - clean_n)
    med_interval = (float(args.med_interval_min), float(args.med_interval_max))

    print(
        f"[train] device={device} num_envs={args.num_envs} stage={args.stage} "
        f"auto_curriculum={args.auto_curriculum} img_size={args.img_size} "
        f"fovy={args.eye_fovy} ipd={args.eye_ipd*100:.1f}cm med={args.med_ball_mass:.1f}kg "
        f"interval={med_interval} clean_envs={clean_n} total_steps={args.total_steps:,}",
        flush=True,
    )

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

    model = AsymmetricJugglingAC(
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

    frozen_prefixes: tuple[str, ...] = ()
    if args.freeze_perception:
        frozen_prefixes = frozen_prefixes + (
            "vision_encoder.", "proprio_encoder.", "gru.",
            "aux_head.", "vis_aux_head.", "body_vel_head.",
            "palm_head.", "role_flag_head.", "arm_in_rms.",
        )
    if args.freeze_legs:
        frozen_prefixes = frozen_prefixes + ("leg_head.",)
    if frozen_prefixes:
        n_frozen = 0
        for n, p in model.named_parameters():
            if n.startswith(frozen_prefixes):
                p.requires_grad_(False)
                n_frozen += 1
        print(f"[train] Froze {n_frozen} parameters matching {frozen_prefixes}", flush=True)

    # Decouple Actor (+Stereo/GRU/Aux) and Critic optimizers + grad clipping!
    # In Asymmetric Actor-Critic, Critic returns (~300+) create 100x larger gradient norms
    # than Actor policy gradients; joint clip_grad_norm_ previously shrank Actor grads by ~100x
    # on high-advantage catch minibatches!
    actor_decay_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("critic_net.") and n != "action_log_std"
    ]
    actor_no_decay_params = [
        p for n, p in model.named_parameters() if p.requires_grad and n == "action_log_std"
    ]
    actor_all_params = actor_decay_params + actor_no_decay_params
    critic_params = [p for n, p in model.named_parameters() if n.startswith("critic_net.")]

    optimizer = torch.optim.AdamW(
        [
            {"params": actor_decay_params, "weight_decay": 1e-4, "lr": args.lr},
            {"params": actor_no_decay_params, "weight_decay": 0.0, "lr": args.lr * 5.0},
        ],
        lr=args.lr,
        eps=1e-5,
    )
    critic_optimizer = torch.optim.AdamW(
        critic_params,
        lr=max(3e-4, args.lr),
        weight_decay=1e-4,
        eps=1e-5,
    )

    global_step = 0
    current_stage = args.stage
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        # Filter any shape-mismatched keys (e.g. upgraded 12x12 StereoVisionEncoder) cleanly
        src_sd = ckpt["model"]
        cur_sd = model.state_dict()
        compat_sd = {k: v for k, v in src_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(compat_sd, strict=False)
        if missing:
            print(f"[train] Partial resume loaded {len(compat_sd)}/{len(cur_sd)} tensors (fresh init: {len(missing)} keys)", flush=True)
        if not args.reset_optimizer and "optimizer" in ckpt and not missing:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
                if "critic_optimizer" in ckpt:
                    critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
            except Exception:
                print("[train] Optimizer param groups changed; starting fresh optimizer states.", flush=True)
        global_step = 0 if args.reset_optimizer else int(ckpt.get("global_step", 0))
        if args.stage < 0:
            current_stage = int(ckpt.get("stage", 0))
            vec_env.set_stage(current_stage)
        if args.vision_init:
            v_sd = torch.load(args.vision_init, map_location=device, weights_only=False)
            model.vision_encoder.load_state_dict(v_sd["vision_encoder"])
            model.vis_aux_head.load_state_dict(v_sd["vis_aux_head"])
            # Smooth handoff: gently damp old blind GRU vision-input weights so 6M-step motor skill
            # stays 100% intact on step 1 while PPO immediately wires real stereo vision into the arms!
            with torch.no_grad():
                model.gru.weight_ih_l0[:, :128].mul_(0.15)
            print(f"[train] Loaded calibrated StereoVisionEncoder from {args.vision_init} (smooth GRU handoff)", flush=True)
        if args.leg_std > 0:
            with torch.no_grad():
                model.action_log_std[:15].fill_(float(np.log(args.leg_std)))
        if args.arm_std > 0:
            with torch.no_grad():
                # Widen/tighten upper-body/arm exploration (indices 15..28, neck 29..30, & hands 31..34)
                model.action_log_std[15:29].fill_(float(np.log(args.arm_std)))
                model.action_log_std[29:31].fill_(float(np.log(args.arm_std)))
                model.action_log_std[31:35].fill_(float(np.log(args.arm_std)))
        print(f"[train] Resumed from {args.resume} at step {global_step:,}, stage={current_stage}", flush=True)

    obs = vec_env.reset()
    hidden = model.init_hidden(args.num_envs, device)

    # Rollout buffers (CPU RAM -> batch moved to MPS for PPO updates)
    T = args.rollout_steps
    N = args.num_envs
    buf_vision = np.zeros((T, N, 6, args.img_size, args.img_size), dtype=np.uint8)
    buf_proprio = np.zeros((T, N, vec_env.proprio_dim), dtype=np.float32)
    buf_critic = np.zeros((T, N, vec_env.critic_dim), dtype=np.float32)
    buf_actions = np.zeros((T, N, vec_env.action_dim), dtype=np.float32)
    buf_logprobs = np.zeros((T, N), dtype=np.float32)
    buf_rewards = np.zeros((T, N), dtype=np.float32)
    buf_dones = np.zeros((T, N), dtype=np.float32)  # 1 if episode reset BEFORE step t
    buf_values = np.zeros((T, N), dtype=np.float32)

    ep_ret_acc = np.zeros(N, dtype=np.float64)
    ep_len_acc = np.zeros(N, dtype=np.int64)
    recent_returns: deque[float] = deque(maxlen=60)
    recent_lens: deque[int] = deque(maxlen=60)
    recent_catches: deque[int] = deque(maxlen=60)
    recent_throws: deque[int] = deque(maxlen=60)
    recent_cascade: deque[int] = deque(maxlen=60)
    recent_falls: deque[int] = deque(maxlen=60)

    prev_done = np.zeros(N, dtype=np.float32)
    t_start = time.perf_counter()
    update_idx = 0
    stage_updates = 0
    latest_eval_stats: dict[str, float] | None = None
    best_eval_score = -1e9
    metrics_file = run_dir / "metrics.jsonl"

    try:
        while global_step < args.total_steps:
            update_idx += 1
            stage_updates += 1
            init_hidden_rollout = hidden.detach().clone()

            # ---- 1. Collect Rollout ----
            t_roll = time.perf_counter()
            model.eval()
            for t in range(T):
                buf_vision[t] = obs["vision"]
                buf_proprio[t] = obs["proprio"]
                buf_critic[t] = obs["critic"]
                buf_dones[t] = prev_done

                vis_t = torch.from_numpy(obs["vision"]).to(device)
                prop_t = torch.from_numpy(obs["proprio"]).to(device)
                crit_t = torch.from_numpy(obs["critic"]).to(device)

                # Reset GRU hidden state for envs that terminated on previous step
                if np.any(prev_done > 0.5):
                    mask = torch.from_numpy(1.0 - prev_done).to(device).view(1, N, 1)
                    hidden = hidden * mask

                action_t, logp_t, val_t, hidden = model.act(vis_t, prop_t, hidden, critic_obs=crit_t)
                action_np = action_t.cpu().numpy()

                buf_actions[t] = action_np
                buf_logprobs[t] = logp_t.cpu().numpy()
                buf_values[t] = val_t.cpu().numpy()

                obs, rewards, terms, truncs, infos = vec_env.step(np.clip(action_np, -1.0, 1.0))
                dones = np.logical_or(terms, truncs)
                buf_rewards[t] = rewards
                prev_done = dones.astype(np.float32)

                ep_ret_acc += rewards
                ep_len_acc += 1
                for i in range(N):
                    if dones[i]:
                        recent_returns.append(float(ep_ret_acc[i]))
                        recent_lens.append(int(ep_len_acc[i]))
                        recent_catches.append(int(infos[i].get("catches", 0)))
                        recent_throws.append(int(infos[i].get("throws", 0)))
                        recent_cascade.append(int(infos[i].get("cascade_catches", 0)))
                        recent_falls.append(1 if infos[i].get("term_reason") == "fell" else 0)
                        ep_ret_acc[i] = 0.0
                        ep_len_acc[i] = 0

                global_step += N

            roll_dt = time.perf_counter() - t_roll

            # Bootstrap final value using Critic
            with torch.no_grad():
                crit_last = torch.from_numpy(obs["critic"]).to(device)
                next_val = model.critic_net(model.critic_rms.normalize(crit_last)).squeeze(-1).cpu().numpy()

            # Compute GAE(lambda)
            advantages = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(T)):
                if t == T - 1:
                    next_nonterm = 1.0 - prev_done
                    next_v = next_val
                else:
                    next_nonterm = 1.0 - buf_dones[t + 1]
                    next_v = buf_values[t + 1]
                delta = buf_rewards[t] + args.gamma * next_v * next_nonterm - buf_values[t]
                last_gae = delta + args.gamma * args.gae_lambda * next_nonterm * last_gae
                advantages[t] = last_gae
            returns = advantages + buf_values

            # Normalize advantages across rollout
            adv_mean = float(advantages.mean())
            adv_std = float(advantages.std()) + 1e-8
            adv_norm = (advantages - adv_mean) / adv_std

            # ---- 2. Recurrent Asymmetric PPO Update ----
            t_upd = time.perf_counter()
            model.train()

            # Move rollout tensors to MPS once per update (fast with 96 GB unified memory!)
            t_vis = torch.from_numpy(buf_vision).to(device)
            t_prop = torch.from_numpy(buf_proprio).to(device)
            t_crit = torch.from_numpy(buf_critic).to(device)
            t_act = torch.from_numpy(buf_actions).to(device)
            t_old_lp = torch.from_numpy(buf_logprobs).to(device)
            t_adv = torch.from_numpy(adv_norm).to(device)
            t_ret = torch.from_numpy(returns).to(device)
            t_done = torch.from_numpy(buf_dones).to(device)

            aux_targets, aux_masks = model.extract_aux_targets(t_crit, vec_env.proprio_dim)
            # Extract per-ball 3D positions for pure vision-only vis_aux_head (supports 3 or 5 balls!)
            vis_pos_idx = [3 + 7 * bi + j for bi in range(model.num_balls) for j in (1, 2, 3)]
            vis_targets = aux_targets[..., vis_pos_idx]
            vis_masks = aux_masks[..., vis_pos_idx]

            # Precompute chunk initial hidden states along rollout with current weights (fresh each epoch)
            seq_len = args.seq_len
            n_chunks = T // seq_len
            pg_losses, vf_losses, ent_vals, aux_losses, vis_aux_losses, kl_vals = [], [], [], [], [], []
            early_stop_kl = False

            for _ in range(args.ppo_epochs):
                if early_stop_kl:
                    break
                # Recompute exact hidden states at chunk boundaries
                chunk_hiddens = [init_hidden_rollout]
                with torch.no_grad():
                    h_cur = init_hidden_rollout
                    for ci in range(n_chunks - 1):
                        s0, s1 = ci * seq_len, (ci + 1) * seq_len
                        vis_c = t_vis[s0:s1]
                        prop_c = t_prop[s0:s1]
                        done_c = t_done[s0:s1]
                        vis_f = model.vision_encoder(vis_c.reshape(seq_len * N, *vis_c.shape[2:]))
                        prop_f = model.proprio_encoder(model.proprio_rms.normalize(prop_c.reshape(seq_len * N, -1)))
                        fused = torch.cat([vis_f, prop_f], dim=-1).reshape(seq_len, N, 256)
                        for tt in range(seq_len):
                            m = (1.0 - done_c[tt]).view(1, N, 1)
                            h_cur = h_cur * m
                            _, h_cur = model.gru(fused[tt : tt + 1], h_cur)
                        chunk_hiddens.append(h_cur.detach())

                # Shuffle (chunk, env_minibatch) pairs
                chunk_order = np.random.permutation(n_chunks)
                epoch_kls = []
                for ci in chunk_order:
                    s0, s1 = int(ci * seq_len), int((ci + 1) * seq_len)
                    env_perm = np.random.permutation(N)
                    mb_envs = max(1, N // args.env_minibatches)
                    for ei in range(0, N, mb_envs):
                        eidx = env_perm[ei : ei + mb_envs]
                        eidx_t = torch.as_tensor(eidx, dtype=torch.long, device=device)

                        new_lp, ent, vals, aux_pred, vis_aux_pred = model.evaluate_sequence(
                            t_vis[s0:s1, eidx_t],
                            t_prop[s0:s1, eidx_t],
                            t_crit[s0:s1, eidx_t],
                            t_act[s0:s1, eidx_t],
                            t_done[s0:s1, eidx_t],
                            chunk_hiddens[ci][:, eidx_t, :],
                        )

                        old_lp = t_old_lp[s0:s1, eidx_t]
                        log_ratio = torch.clamp(new_lp - old_lp, -10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        mb_adv = t_adv[s0:s1, eidx_t]

                        pg1 = -mb_adv * ratio
                        pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                        pg_loss = torch.max(pg1, pg2).mean()

                        vf_loss = F.smooth_l1_loss(vals, t_ret[s0:s1, eidx_t], beta=30.0)
                        ent_loss = ent.mean()

                        if args.freeze_perception:
                            aux_loss = torch.zeros((), device=device)
                            vis_aux_loss = torch.zeros((), device=device)
                            actor_loss = pg_loss - args.ent_coef * ent_loss
                        else:
                            # Auxiliary visual state estimation losses (GRU temporal + PURE vision-only 3D ball pos!)
                            at = aux_targets[s0:s1, eidx_t]
                            am = aux_masks[s0:s1, eidx_t]
                            aux_loss = ((aux_pred - at).pow(2) * am).sum() / (am.sum() + 1e-6)

                            vt = vis_targets[s0:s1, eidx_t]
                            # Body-frame targets are already yaw-invariant; only gate extreme >20deg tilts
                            upright_vis = (at[..., :3].norm(dim=-1, keepdim=True) < 0.35).float()
                            vm = vis_masks[s0:s1, eidx_t] * upright_vis
                            vis_aux_loss = ((vis_aux_pred - vt).pow(2) * vm).sum() / (vm.sum() + 1e-6)

                            actor_loss = (
                                pg_loss
                                - args.ent_coef * ent_loss
                                + args.aux_coef * aux_loss
                                + args.vis_aux_coef * vis_aux_loss
                            )
                        critic_loss = args.vf_coef * vf_loss

                        in_critic_warmup = update_idx <= args.critic_warmup_updates
                        critic_optimizer.zero_grad(set_to_none=True)
                        if in_critic_warmup:
                            critic_loss.backward()
                            nn.utils.clip_grad_norm_(critic_params, 2.0)
                            critic_optimizer.step()
                            approx_kl = 0.0
                        else:
                            optimizer.zero_grad(set_to_none=True)
                            (actor_loss + critic_loss).backward()
                            if args.freeze_legs and model.action_log_std.grad is not None:
                                model.action_log_std.grad[:15].zero_()
                            # Independent gradient clipping: Critic TD spikes can NEVER crush Actor policy grads!
                            nn.utils.clip_grad_norm_(actor_all_params, args.max_grad_norm)
                            nn.utils.clip_grad_norm_(critic_params, 2.0)
                            optimizer.step()
                            critic_optimizer.step()
                            with torch.no_grad():
                                if args.freeze_legs:
                                    model.action_log_std.data[15:].clamp_(float(np.log(0.025)), float(np.log(0.30)))
                                else:
                                    model.action_log_std.clamp_(float(np.log(0.03)), float(np.log(0.30)))
                                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        pg_losses.append(pg_loss.item())
                        vf_losses.append(vf_loss.item())
                        ent_vals.append(ent_loss.item())
                        aux_losses.append(aux_loss.item())
                        vis_aux_losses.append(vis_aux_loss.item())
                        kl_vals.append(approx_kl)
                        epoch_kls.append(approx_kl)

                # Early stop remaining PPO epochs if KL grows too large
                if epoch_kls and float(np.mean(epoch_kls)) > args.target_kl * 2.5:
                    early_stop_kl = True

            # RSL-RL style adaptive LR based on measured KL divergence (skip during critic warmup)
            mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
            cur_lr = optimizer.param_groups[0]["lr"]
            if update_idx > args.critic_warmup_updates:
                if mean_kl > args.target_kl * 1.6:
                    new_lr = max(1e-6, cur_lr * 0.82)
                    optimizer.param_groups[0]["lr"] = new_lr
                    optimizer.param_groups[1]["lr"] = new_lr * 5.0
                elif mean_kl < args.target_kl * 0.5:
                    new_lr = min(3e-4, cur_lr * 1.08)
                    optimizer.param_groups[0]["lr"] = new_lr
                    optimizer.param_groups[1]["lr"] = new_lr * 5.0

            # Update running observation normalizers AFTER PPO epochs so old_lp == new_lp at epoch 0
            if update_idx > args.critic_warmup_updates and not args.freeze_perception:
                model.proprio_rms.update(t_prop)
            model.critic_rms.update(t_crit)

            upd_dt = time.perf_counter() - t_upd

            # ---- 3. Logging & Curriculum Advancement ----
            if update_idx % args.log_every == 0 or update_idx == 1:
                elapsed = time.perf_counter() - t_start
                fps = (T * N) / (roll_dt + upd_dt)
                mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
                mean_len = float(np.mean(recent_lens)) if recent_lens else 0.0
                mean_cat = float(np.mean(recent_catches)) if recent_catches else 0.0
                mean_thr = float(np.mean(recent_throws)) if recent_throws else 0.0
                mean_cas = float(np.mean(recent_cascade)) if recent_cascade else 0.0
                fall_rate = float(np.mean(recent_falls)) if recent_falls else 1.0
                rec = {
                    "step": global_step,
                    "update": update_idx,
                    "stage": current_stage,
                    "fps": round(fps, 1),
                    "roll_s": round(roll_dt, 2),
                    "upd_s": round(upd_dt, 2),
                    "ep_ret": round(mean_ret, 2),
                    "ep_len": round(mean_len, 1),
                    "catches": round(mean_cat, 2),
                    "throws": round(mean_thr, 2),
                    "cascade": round(mean_cas, 2),
                    "fall_rate": round(fall_rate, 2),
                    "pg": round(float(np.mean(pg_losses)), 4),
                    "vf": round(float(np.mean(vf_losses)), 3),
                    "aux": round(float(np.mean(aux_losses)), 4),
                    "vaux": round(float(np.mean(vis_aux_losses)), 4),
                    "kl": round(float(np.mean(kl_vals)), 4),
                    "std": round(float(torch.exp(model.action_log_std).mean().item()), 3),
                    "elapsed_m": round(elapsed / 60.0, 2),
                }
                print(
                    f"[upd {update_idx:4d} | step {global_step:7,d} | S{current_stage}] "
                    f"fps={rec['fps']:5.1f} (r={rec['roll_s']}s u={rec['upd_s']}s) "
                    f"ret={rec['ep_ret']:+6.1f} len={rec['ep_len']:5.1f} "
                    f"thr={rec['throws']:.2f} cat={rec['catches']:.2f} cas={rec['cascade']:.2f} fall={rec['fall_rate']:.2f} "
                    f"vf={rec['vf']:.2f} aux={rec['aux']:.4f} vaux={rec['vaux']:.4f} kl={rec['kl']:.4f} std={rec['std']:.3f} lr={optimizer.param_groups[0]['lr']:.1e}",
                    flush=True,
                )
                with metrics_file.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

            # Periodic checkpoint + sensor-only evaluation video
            if update_idx % args.eval_every == 0:
                vid_path = vid_dir / f"stage{current_stage}_step{global_step}.mp4"
                eval_stats = evaluate_and_record(
                    model,
                    stage=current_stage,
                    device=device,
                    img_size=args.img_size,
                    video_path=vid_path,
                    num_episodes=10,
                    seed=args.seed + update_idx,
                    xml_path=xml_path,
                    med_ball_mass=args.med_ball_mass,
                    med_ball_interval=med_interval,
                    episode_seconds=args.episode_seconds,
                    camera_stride=args.camera_stride,
                    vision_delay_steps=args.vision_delay_steps,
                )
                latest_eval_stats = eval_stats
                print(
                    f"  [EVAL S{current_stage} @ {global_step:,}] "
                    f"ret={eval_stats['eval_return']:+.1f} len={eval_stats['eval_len']:.1f} "
                    f"thr={eval_stats['eval_throws']:.2f} cat={eval_stats['eval_catches']:.2f} "
                    f"cas={eval_stats['eval_cascade']:.2f} max_cat={eval_stats['eval_max_catches']:.0f} "
                    f"hits={eval_stats['eval_med_hits']:.2f} fall={eval_stats['eval_fall_rate']:.2f} "
                    f"video={vid_path.name}",
                    flush=True,
                )
                ckpt_payload = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "critic_optimizer": critic_optimizer.state_dict(),
                    "global_step": global_step,
                    "stage": current_stage,
                    "args": vars(args),
                    "eval": eval_stats,
                }
                torch.save(ckpt_payload, ckpt_dir / "latest.pt")
                score = eval_stats["eval_return"] + 80.0 * eval_stats["eval_cascade"] + 30.0 * eval_stats["eval_max_catches"]
                if score > best_eval_score:
                    best_eval_score = score
                    torch.save(ckpt_payload, ckpt_dir / f"best_stage{current_stage}.pt")

            # Auto-curriculum promotion check (using BOTH training stability and strict deterministic eval!)
            if args.auto_curriculum and current_stage < 3 and stage_updates >= args.min_stage_updates and len(recent_returns) >= 12:
                mean_cat = float(np.mean(recent_catches))
                mean_cas = float(np.mean(recent_cascade))
                fall_rate = float(np.mean(recent_falls))
                mean_len = float(np.mean(recent_lens))
                ev_cat = latest_eval_stats["eval_catches"] if latest_eval_stats else 0.0
                ev_cas = latest_eval_stats["eval_cascade"] if latest_eval_stats else 0.0
                ev_len = latest_eval_stats["eval_len"] if latest_eval_stats else 0.0
                promote = False
                if current_stage == 0 and fall_rate < 0.35 and ((ev_cat >= 2.0 and ev_len >= 160) or (mean_cat >= 2.5 and mean_len >= 350)):
                    promote = True
                elif current_stage == 1 and fall_rate < 0.35 and (ev_cas >= 1.0 or mean_cas >= 1.5):
                    promote = True
                elif current_stage == 2 and fall_rate < 0.35 and (ev_cas >= 2.0 or mean_cas >= 2.0):
                    promote = True

                if promote:
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "global_step": global_step,
                            "stage": current_stage,
                            "args": vars(args),
                        },
                        ckpt_dir / f"graduated_stage{current_stage}.pt",
                    )
                    current_stage += 1
                    stage_updates = 0
                    best_eval_score = -1e9
                    latest_eval_stats = None
                    vec_env.set_stage(current_stage)
                    obs = vec_env.reset()
                    hidden = model.init_hidden(N, device)
                    prev_done[:] = 0.0
                    recent_returns.clear()
                    recent_lens.clear()
                    recent_catches.clear()
                    recent_throws.clear()
                    recent_cascade.clear()
                    recent_falls.clear()
                    print(f"\n>>> [CURRICULUM] Promoted to Stage {current_stage} at step {global_step:,}! <<<\n", flush=True)

    finally:
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "critic_optimizer": critic_optimizer.state_dict(),
                "global_step": global_step,
                "stage": current_stage,
                "args": vars(args),
            },
            ckpt_dir / "latest.pt",
        )
        vec_env.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train standing Unitree G1 stereo-vision juggler with Asymmetric PPO")
    p.add_argument("--run-dir", type=str, default="runs/g1_juggler_v1")
    p.add_argument("--stage", type=int, default=0, help="Starting curriculum stage (0..3)")
    p.add_argument("--auto-curriculum", action="store_true", default=True)
    p.add_argument("--no-auto-curriculum", dest="auto_curriculum", action="store_false")
    p.add_argument("--min-stage-updates", type=int, default=25)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--env-minibatches", type=int, default=2)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--img-size", type=int, default=48)
    p.add_argument("--camera-stride", type=int, default=2)
    p.add_argument("--vision-delay-steps", type=int, default=1)
    p.add_argument("--vis-arch", type=str, default="legacy", choices=["legacy", "hd", "binoc"])
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--episode-seconds", type=float, default=12.0)
    p.add_argument("--total-steps", type=int, default=600_000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--target-kl", type=float, default=0.015)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0002)
    p.add_argument("--aux-coef", type=float, default=1.5)
    p.add_argument("--vis-aux-coef", type=float, default=2.5, help="Pure vision-only 3D ball pos aux loss weight")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--vision-init", type=str, default="", help="Optional calibrated StereoVisionEncoder weights")
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument("--leg-std", type=float, default=0.0, help="Optional leg/waist exploration std override on resume")
    p.add_argument("--arm-std", type=float, default=0.0, help="Optional arm/hand exploration std override on resume")
    p.add_argument("--eye-fovy", type=float, default=105.0, help="Stereo camera vertical/horizontal FoV in degrees")
    p.add_argument("--eye-ipd", type=float, default=0.063, help="Stereo camera baseline / interpupillary distance in meters")
    p.add_argument("--xml", type=str, default="", help="Optional explicit MJCF XML path (e.g. 5-ball scene)")
    p.add_argument("--split-ballistic-head", action="store_true", help="Use high-capacity split leg/arm heads with onboard predicted ballistic features")
    p.add_argument("--predict-body-vel", action="store_true", help="Include onboard GRU pelvis_vel + com_vel head")
    p.add_argument("--role-sorted-arms", action="store_true", help="Feed permutation-invariant role-sorted onboard ball slots into arm_head")
    p.add_argument("--upright-role-slots", action="store_true", help="Use onboard gravity-aligned role-sorted ball/palm slots and high-capacity normalized arm_head")
    p.add_argument("--pure-arm-slots", action="store_true", help="Feed ONLY normalized proprio + upright_role_slots to arm_head (no vision/GRU pollution)")
    p.add_argument("--soft-role-attn", action="store_true", help="Smooth C^inf SoftRoleArmEncoder over onboard balls + actor_in + proprio")
    p.add_argument("--freeze-perception", action="store_true", help="Freeze vision_encoder, proprio_encoder, gru, aux/bvel heads during PPO")
    p.add_argument("--freeze-legs", action="store_true", help="Freeze leg_head and leg log_std during arm-focused PPO")
    p.add_argument("--med-ball-mass", type=float, default=0.0, help="Medicine ball mass in kg (>0 enables 360-deg throws)")
    p.add_argument("--med-interval-min", type=float, default=1.6, help="Min pause (s) after park before next med-ball throw")
    p.add_argument("--med-interval-max", type=float, default=2.5, help="Max pause (s) after park before next med-ball throw")
    p.add_argument("--clean-env-count", type=int, default=0, help="Number of clean (0kg) anchor envs to mix with med-ball envs")
    p.add_argument("--critic-warmup-updates", type=int, default=0, help="Warm up Privileged Critic before stepping Actor")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
