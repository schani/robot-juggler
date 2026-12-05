"""Fast Privileged-Teacher PPO trainer (training-only oracle for Teacher->Student DAgger).

Why this exists (100% zero-cheating Two-Stage Teacher-Student robotics pipeline):
  - Rendering stereo RGB eyes in MuJoCo limits pure vision-RL throughput to ~250 FPS.
  - A training-only Privileged Teacher (`render_vision=False`) runs at ~4,000-5,500 FPS
    (16-22x faster!), enabling rapid mastery of continuous, symmetric, standing 3-ball
    cascade juggling across 15M-30M environment steps.
  - The Teacher is NEVER deployed or evaluated as the final controller! Instead, it is
    distilled via on-policy DAgger + sensor-only PPO (`distill_dagger.py`) into the
    strictly onboard-sensor Stereo-Vision Student (`AsymmetricJugglingAC`), which sees
    ONLY 25 Hz 48x48 stereo RGB eyes + proprioception + noisy IMUs + tactile sensors.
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
from torch.distributions import Normal

from robot_juggler.env import G1JugglingEnv
from robot_juggler.model import RunningMeanStd
from robot_juggler.vec_env import SubprocJugglingVecEnv


def select_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class PrivilegedTeacherAC(nn.Module):
    """Recurrent Privileged-State Teacher (training-only oracle; never deployed)."""

    BALLISTIC_DIM = 27  # 3 balls * 9 exact ballistic landing features

    def __init__(
        self,
        critic_dim: int = 238,
        action_dim: int = 35,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.critic_dim = critic_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        self.obs_rms = RunningMeanStd(critic_dim)

        # Actor encoder -> GRU(256) -> action mean (tracks 0.26s stagger beat & 0.12s catch dwell!)
        self.actor_enc = nn.Sequential(
            nn.Linear(critic_dim + self.BALLISTIC_DIM, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.gru = nn.GRU(input_size=256, hidden_size=hidden_dim, batch_first=False)
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim + 256 + self.BALLISTIC_DIM, 256),
            nn.SiLU(),
            nn.Linear(256, action_dim),
        )
        nn.init.orthogonal_(self.actor_head[-1].weight, gain=0.02)
        nn.init.zeros_(self.actor_head[-1].bias)
        self.action_log_std = nn.Parameter(torch.full((action_dim,), -1.70))

        # Decoupled Critic MLP (stays critic_dim=238 so Student can warm-start critic directly!)
        self.critic_net = nn.Sequential(
            nn.Linear(critic_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        nn.init.orthogonal_(self.critic_net[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic_net[-1].bias)

    @staticmethod
    def _ballistic_features(critic_obs: torch.Tensor) -> torch.Tensor:
        """Compute exact analytical ballistic landing offsets relative to L/R palms (27 dims)."""
        feats = []
        base = 176  # 145 proprio + 13 root + 6 com + 12 palms
        for i in range(3):
            b = base + 18 * i
            active = critic_obs[..., b]
            bvel = critic_obs[..., b + 4 : b + 7] * 4.0
            rel_l = critic_obs[..., b + 7 : b + 10]
            rel_r = critic_obs[..., b + 10 : b + 13]
            air = critic_obs[..., b + 15] * active
            tgt_r = torch.clamp(critic_obs[..., b + 17], 0.0, 1.0)
            rel_tgt = (1.0 - tgt_r).unsqueeze(-1) * rel_l + tgt_r.unsqueeze(-1) * rel_r
            dz = rel_tgt[..., 2]
            vz = bvel[..., 2]
            disc = torch.clamp(vz * vz + 2.0 * 9.81 * torch.clamp(dz, min=0.0), min=0.0)
            t_land = torch.clamp((vz + torch.sqrt(disc + 1e-6)) / 9.81, 0.0, 1.2) * air
            err_l_xy = torch.clamp(rel_l[..., :2] + bvel[..., :2] * t_land.unsqueeze(-1), -0.8, 0.8) * air.unsqueeze(-1) * 3.0
            err_r_xy = torch.clamp(rel_r[..., :2] + bvel[..., :2] * t_land.unsqueeze(-1), -0.8, 0.8) * air.unsqueeze(-1) * 3.0
            err_tgt_xy = (1.0 - tgt_r).unsqueeze(-1) * err_l_xy + tgt_r.unsqueeze(-1) * err_r_xy
            urgency = torch.exp(-3.0 * t_land) * air
            is_desc = (vz < 0.25).float() * air
            feats.append(
                torch.cat(
                    [err_l_xy, err_r_xy, err_tgt_xy, t_land.unsqueeze(-1), urgency.unsqueeze(-1), is_desc.unsqueeze(-1)],
                    dim=-1,
                )
            )
        return torch.cat(feats, dim=-1)  # (..., 27)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)

    def _run_gru_seq(
        self,
        enc: torch.Tensor,
        dones: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast sequence GRU with exact episode-boundary resets."""
        t_len, b_size = enc.shape[0], enc.shape[1]
        # Fast path: if no resets happen mid-chunk (t > 0), run fused cuDNN/MPS GRU in one kernel!
        if t_len <= 1 or not bool(torch.any(dones[1:] > 0.5).item()):
            out, h = self.gru(enc, init_hidden)
            return out, h

        h = init_hidden
        outputs = []
        for t in range(t_len):
            if t > 0:
                mask = (1.0 - dones[t].float()).view(1, b_size, 1)
                h = h * mask
            out_t, h = self.gru(enc[t : t + 1], h)
            outputs.append(out_t)
        return torch.cat(outputs, dim=0), h

    @torch.no_grad()
    def act(
        self,
        critic_obs: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.obs_rms.normalize(critic_obs)
        bf = self._ballistic_features(critic_obs)
        enc = self.actor_enc(torch.cat([x, bf], dim=-1))
        gru_out, new_hidden = self.gru(enc.unsqueeze(0), hidden)
        feat = torch.cat([gru_out.squeeze(0), enc, bf], dim=-1)
        mean = self.actor_head(feat)
        std = torch.exp(torch.clamp(self.action_log_std, -3.5, -0.5)).expand_as(mean)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic_net(x).squeeze(-1)
        return action, log_prob, value, new_hidden

    def evaluate_sequence(
        self,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        dones: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_len, b_size = critic_obs.shape[0], critic_obs.shape[1]
        c_flat = critic_obs.reshape(t_len * b_size, -1)
        x_flat = self.obs_rms.normalize(c_flat)
        bf_flat = self._ballistic_features(c_flat)
        enc_flat = self.actor_enc(torch.cat([x_flat, bf_flat], dim=-1))
        enc = enc_flat.reshape(t_len, b_size, -1)
        bf = bf_flat.reshape(t_len, b_size, -1)
        gru_out, _ = self._run_gru_seq(enc, dones, init_hidden)
        feat = torch.cat([gru_out, enc, bf], dim=-1)
        mean = self.actor_head(feat)
        std = torch.exp(torch.clamp(self.action_log_std, -3.5, -0.5)).expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic_net(x_flat).reshape(t_len, b_size)
        return log_prob, entropy, values


@torch.no_grad()
def evaluate_teacher(
    model: PrivilegedTeacherAC,
    stage: int,
    device: torch.device,
    video_path: Path | None = None,
    num_episodes: int = 8,
    seed: int = 1000,
) -> dict[str, float]:
    """Evaluate Privileged Teacher (training oracle diagnostics only)."""
    model.eval()
    env = G1JugglingEnv(
        stage=stage,
        img_size=4,
        episode_seconds=12.0,
        render_vision=False,
        sensor_noise=True,
        respawn_on_drop=False,
        seed=seed,
    )
    ep_returns, ep_lengths, ep_catches, ep_throws, ep_cascade, ep_falls = [], [], [], [], [], []
    frames: list[np.ndarray] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        hidden = model.init_hidden(1, device)
        ret = 0.0
        steps = 0
        info = {"catches": 0, "throws": 0, "cascade_catches": 0, "term_reason": "alive"}
        while True:
            crit_t = torch.from_numpy(obs["critic"]).unsqueeze(0).to(device)
            action, _, _, hidden = model.act(crit_t, hidden, deterministic=True)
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
        ep_falls.append(1 if info.get("term_reason") == "fell" else 0)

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
        "eval_min_catches": float(np.min(ep_catches)),
        "eval_fall_rate": float(np.mean(ep_falls)),
    }


def train(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    vid_dir = run_dir / "videos"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vid_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[teacher] device={device} num_envs={args.num_envs} stage={args.stage} "
        f"auto_curriculum={args.auto_curriculum} total_steps={args.total_steps:,}",
        flush=True,
    )

    vec_env = SubprocJugglingVecEnv(
        num_envs=args.num_envs,
        stage=args.stage,
        img_size=4,
        episode_seconds=args.episode_seconds,
        render_vision=False,
        sensor_noise=True,
        base_seed=args.seed,
    )

    model = PrivilegedTeacherAC(
        critic_dim=vec_env.critic_dim,
        action_dim=vec_env.action_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)

    actor_decay = [
        p for n, p in model.named_parameters()
        if not n.startswith("critic_net.") and n != "action_log_std"
    ]
    actor_std = [p for n, p in model.named_parameters() if n == "action_log_std"]
    actor_all = actor_decay + actor_std
    critic_params = [p for n, p in model.named_parameters() if n.startswith("critic_net.")]

    optimizer = torch.optim.AdamW(
        [
            {"params": actor_decay, "weight_decay": 1e-4, "lr": args.lr},
            {"params": actor_std, "weight_decay": 0.0, "lr": args.lr * 4.0},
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
        src_sd = ckpt["model"]
        cur_sd = model.state_dict()
        merged_sd = {}
        expanded = []
        for k, cur_v in cur_sd.items():
            if k in src_sd:
                v = src_sd[k]
                if v.shape == cur_v.shape:
                    merged_sd[k] = v
                elif v.ndim == 2 and cur_v.ndim == 2 and v.shape[0] == cur_v.shape[0] and v.shape[1] < cur_v.shape[1]:
                    # Zero-init appended ballistic feature columns so 4.75M-step motor skill is preserved 100%!
                    new_w = torch.zeros_like(cur_v)
                    new_w[:, : v.shape[1]] = v
                    merged_sd[k] = new_w
                    expanded.append(k)
        model.load_state_dict(merged_sd, strict=False)
        if expanded:
            print(f"[teacher] Smoothly zero-expanded ballistic columns for: {expanded}", flush=True)
        if not args.reset_optimizer and "optimizer" in ckpt and not expanded:
            optimizer.load_state_dict(ckpt["optimizer"])
            if "critic_optimizer" in ckpt:
                critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
        global_step = int(ckpt.get("global_step", 0))
        if args.stage < 0:
            current_stage = int(ckpt.get("stage", 0))
            vec_env.set_stage(current_stage)
        if args.leg_std > 0:
            with torch.no_grad():
                model.action_log_std[:15].fill_(float(np.log(args.leg_std)))
        if args.arm_std > 0:
            with torch.no_grad():
                model.action_log_std[15:].fill_(float(np.log(args.arm_std)))
        print(f"[teacher] Resumed {args.resume} at step {global_step:,}, stage={current_stage}", flush=True)

    obs = vec_env.reset()
    hidden = model.init_hidden(args.num_envs, device)

    T = args.rollout_steps
    N = args.num_envs
    buf_critic = np.zeros((T, N, vec_env.critic_dim), dtype=np.float32)
    buf_actions = np.zeros((T, N, vec_env.action_dim), dtype=np.float32)
    buf_logprobs = np.zeros((T, N), dtype=np.float32)
    buf_rewards = np.zeros((T, N), dtype=np.float32)
    buf_dones = np.zeros((T, N), dtype=np.float32)
    buf_values = np.zeros((T, N), dtype=np.float32)

    ep_ret_acc = np.zeros(N, dtype=np.float64)
    ep_len_acc = np.zeros(N, dtype=np.int64)
    recent_returns: deque[float] = deque(maxlen=120)
    recent_lens: deque[int] = deque(maxlen=120)
    recent_catches: deque[int] = deque(maxlen=120)
    recent_throws: deque[int] = deque(maxlen=120)
    recent_cascade: deque[int] = deque(maxlen=120)
    recent_falls: deque[int] = deque(maxlen=120)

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

            # ---- 1. Collect Fast Headless Rollout ----
            t_roll = time.perf_counter()
            model.eval()
            for t in range(T):
                buf_critic[t] = obs["critic"]
                buf_dones[t] = prev_done

                crit_t = torch.from_numpy(obs["critic"]).to(device)
                if np.any(prev_done > 0.5):
                    mask = torch.from_numpy(1.0 - prev_done).to(device).view(1, N, 1)
                    hidden = hidden * mask

                action_t, logp_t, val_t, hidden = model.act(crit_t, hidden)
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

            # Bootstrap final value
            with torch.no_grad():
                crit_last = torch.from_numpy(obs["critic"]).to(device)
                next_val = model.critic_net(model.obs_rms.normalize(crit_last)).squeeze(-1).cpu().numpy()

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
            adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # ---- 2. Recurrent PPO Update ----
            t_upd = time.perf_counter()
            model.train()

            t_crit = torch.from_numpy(buf_critic).to(device)
            t_act = torch.from_numpy(buf_actions).to(device)
            t_old_lp = torch.from_numpy(buf_logprobs).to(device)
            t_adv = torch.from_numpy(adv_norm).to(device)
            t_ret = torch.from_numpy(returns).to(device)
            t_done = torch.from_numpy(buf_dones).to(device)

            seq_len = args.seq_len
            n_chunks = T // seq_len
            pg_losses, vf_losses, kl_vals = [], [], []
            early_stop_kl = False

            for _ in range(args.ppo_epochs):
                if early_stop_kl:
                    break
                # Recompute chunk initial hidden states (with exact t_done[s0] reset even for ci==0!)
                chunk_hiddens = [init_hidden_rollout]
                with torch.no_grad():
                    c_all = t_crit.reshape(T * N, -1)
                    x_all = model.obs_rms.normalize(c_all)
                    bf_all = model._ballistic_features(c_all)
                    enc_all = model.actor_enc(torch.cat([x_all, bf_all], dim=-1)).reshape(T, N, -1)
                    h_cur = init_hidden_rollout
                    for ci in range(n_chunks - 1):
                        s0, s1 = ci * seq_len, (ci + 1) * seq_len
                        if bool(torch.any(t_done[s0] > 0.5).item()):
                            h_cur = h_cur * (1.0 - t_done[s0]).view(1, N, 1)
                        _, h_cur = model._run_gru_seq(enc_all[s0:s1], t_done[s0:s1], h_cur)
                        chunk_hiddens.append(h_cur.detach())

                chunk_order = np.random.permutation(n_chunks)
                epoch_kls = []
                for ci in chunk_order:
                    s0, s1 = int(ci * seq_len), int((ci + 1) * seq_len)
                    env_perm = np.random.permutation(N)
                    mb_envs = max(1, N // args.env_minibatches)
                    for ei in range(0, N, mb_envs):
                        eidx_t = torch.as_tensor(env_perm[ei : ei + mb_envs], dtype=torch.long, device=device)
                        h0 = chunk_hiddens[ci][:, eidx_t, :]
                        h0 = h0 * (1.0 - t_done[s0, eidx_t]).view(1, -1, 1)

                        new_lp, ent, vals = model.evaluate_sequence(
                            t_crit[s0:s1, eidx_t],
                            t_act[s0:s1, eidx_t],
                            t_done[s0:s1, eidx_t],
                            h0,
                        )
                        old_lp = t_old_lp[s0:s1, eidx_t]
                        log_ratio = torch.clamp(new_lp - old_lp, -10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        mb_adv = t_adv[s0:s1, eidx_t]

                        pg_loss = torch.max(
                            -mb_adv * ratio,
                            -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps),
                        ).mean()
                        vf_loss = F.smooth_l1_loss(vals, t_ret[s0:s1, eidx_t], beta=40.0)

                        actor_loss = pg_loss - args.ent_coef * ent.mean()
                        critic_loss = args.vf_coef * vf_loss

                        optimizer.zero_grad(set_to_none=True)
                        critic_optimizer.zero_grad(set_to_none=True)
                        (actor_loss + critic_loss).backward()
                        nn.utils.clip_grad_norm_(actor_all, args.max_grad_norm)
                        nn.utils.clip_grad_norm_(critic_params, 2.0)
                        optimizer.step()
                        critic_optimizer.step()
                        with torch.no_grad():
                            model.action_log_std.clamp_(float(np.log(0.03)), float(np.log(0.35)))

                        with torch.no_grad():
                            approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        pg_losses.append(pg_loss.item())
                        vf_losses.append(vf_loss.item())
                        kl_vals.append(approx_kl)
                        epoch_kls.append(approx_kl)

                if epoch_kls and float(np.mean(epoch_kls)) > args.target_kl * 2.5:
                    early_stop_kl = True

            # Adaptive LR
            mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
            cur_lr = optimizer.param_groups[0]["lr"]
            if mean_kl > args.target_kl * 1.6:
                new_lr = max(1.5e-5, cur_lr * 0.85)
                optimizer.param_groups[0]["lr"] = new_lr
                optimizer.param_groups[1]["lr"] = new_lr * 4.0
            elif mean_kl < args.target_kl * 0.5:
                new_lr = min(4e-4, cur_lr * 1.08)
                optimizer.param_groups[0]["lr"] = new_lr
                optimizer.param_groups[1]["lr"] = new_lr * 4.0

            model.obs_rms.update(t_crit)
            upd_dt = time.perf_counter() - t_upd

            # ---- 3. Logging & Curriculum ----
            if update_idx % args.log_every == 0 or update_idx == 1:
                elapsed = time.perf_counter() - t_start
                fps = (T * N) / (roll_dt + upd_dt)
                rec = {
                    "step": global_step,
                    "update": update_idx,
                    "stage": current_stage,
                    "fps": round(fps, 1),
                    "roll_s": round(roll_dt, 2),
                    "upd_s": round(upd_dt, 2),
                    "ep_ret": round(float(np.mean(recent_returns)) if recent_returns else 0.0, 1),
                    "ep_len": round(float(np.mean(recent_lens)) if recent_lens else 0.0, 1),
                    "throws": round(float(np.mean(recent_throws)) if recent_throws else 0.0, 2),
                    "catches": round(float(np.mean(recent_catches)) if recent_catches else 0.0, 2),
                    "cascade": round(float(np.mean(recent_cascade)) if recent_cascade else 0.0, 2),
                    "fall_rate": round(float(np.mean(recent_falls)) if recent_falls else 1.0, 2),
                    "vf": round(float(np.mean(vf_losses)), 2),
                    "kl": round(mean_kl, 4),
                    "std": round(float(torch.exp(model.action_log_std).mean().item()), 3),
                    "elapsed_m": round(elapsed / 60.0, 2),
                }
                print(
                    f"[T upd {update_idx:4d} | step {global_step:9,d} | S{current_stage}] "
                    f"fps={rec['fps']:6.1f} (r={rec['roll_s']}s u={rec['upd_s']}s) "
                    f"ret={rec['ep_ret']:+7.1f} len={rec['ep_len']:5.1f} "
                    f"thr={rec['throws']:.2f} cat={rec['catches']:.2f} cas={rec['cascade']:.2f} fall={rec['fall_rate']:.2f} "
                    f"vf={rec['vf']:.1f} kl={rec['kl']:.4f} std={rec['std']:.3f} lr={optimizer.param_groups[0]['lr']:.1e}",
                    flush=True,
                )
                with metrics_file.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

            if update_idx % args.eval_every == 0:
                vid_path = (vid_dir / f"teacher_s{current_stage}_step{global_step}.mp4") if args.record_video else None
                eval_stats = evaluate_teacher(
                    model,
                    stage=current_stage,
                    device=device,
                    video_path=vid_path,
                    num_episodes=8,
                    seed=args.seed + update_idx,
                )
                latest_eval_stats = eval_stats
                print(
                    f"  [TEACHER EVAL S{current_stage} @ {global_step:,}] "
                    f"ret={eval_stats['eval_return']:+.1f} len={eval_stats['eval_len']:.1f} "
                    f"thr={eval_stats['eval_throws']:.2f} cat={eval_stats['eval_catches']:.2f} "
                    f"cas={eval_stats['eval_cascade']:.2f} min/max_cat={eval_stats['eval_min_catches']:.0f}/{eval_stats['eval_max_catches']:.0f} "
                    f"fall={eval_stats['eval_fall_rate']:.2f}",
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
                score = eval_stats["eval_return"] + 120.0 * eval_stats["eval_cascade"] + 40.0 * eval_stats["eval_min_catches"]
                if score > best_eval_score:
                    best_eval_score = score
                    torch.save(ckpt_payload, ckpt_dir / f"best_stage{current_stage}.pt")

            # Auto-curriculum promotion (Stage 0 -> 1 -> 2 -> 3)
            if args.auto_curriculum and current_stage < 3 and stage_updates >= args.min_stage_updates and len(recent_returns) >= 20:
                mean_cat = float(np.mean(recent_catches))
                mean_cas = float(np.mean(recent_cascade))
                fall_rate = float(np.mean(recent_falls))
                mean_len = float(np.mean(recent_lens))
                ev_cat = latest_eval_stats["eval_catches"] if latest_eval_stats else 0.0
                ev_cas = latest_eval_stats["eval_cascade"] if latest_eval_stats else 0.0
                ev_len = latest_eval_stats["eval_len"] if latest_eval_stats else 0.0
                promote = False
                if current_stage == 0 and fall_rate < 0.20 and ((ev_cat >= 2.5 and ev_len >= 180) or (mean_cat >= 3.0 and mean_len >= 350)):
                    promote = True
                elif current_stage == 1 and fall_rate < 0.20 and (ev_cas >= 1.5 or mean_cas >= 1.5):
                    promote = True
                elif current_stage == 2 and fall_rate < 0.20 and (ev_cas >= 2.0 or mean_cas >= 2.0):
                    promote = True

                if promote:
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "critic_optimizer": critic_optimizer.state_dict(),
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
                    print(f"\n>>> [TEACHER CURRICULUM] Promoted to Stage {current_stage} at step {global_step:,}! <<<\n", flush=True)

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
    p = argparse.ArgumentParser(description="Fast Privileged Teacher PPO trainer (for DAgger distillation)")
    p.add_argument("--run-dir", type=str, default="runs/g1_teacher_v1")
    p.add_argument("--stage", type=int, default=0)
    p.add_argument("--auto-curriculum", action="store_true", default=True)
    p.add_argument("--no-auto-curriculum", dest="auto_curriculum", action="store_false")
    p.add_argument("--min-stage-updates", type=int, default=20)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--env-minibatches", type=int, default=2)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--episode-seconds", type=float, default=12.0)
    p.add_argument("--total-steps", type=int, default=30_000_000)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--target-kl", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.992)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0001)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--record-video", action="store_true", default=False)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument("--leg-std", type=float, default=0.0)
    p.add_argument("--arm-std", type=float, default=0.0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
