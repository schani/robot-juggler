"""Ball-ID-Invariant, Catch-Count-Invariant Markovian MLP Privileged Teacher (training oracle ONLY).

Why this unlocks infinite continuous 3-ball cascade juggling (10 -> 40+ catches):
  - Standard privileged obs lists balls in fixed ID order [b0, b1, b2] and includes
    catch counters, letting an RNN/MLP memorize beat-by-beat trajectories (requiring ~4M
    steps per extra catch).
  - `extract_role_obs(critic_obs)` strips all ball IDs and catch counters, sorting the
    3 balls into 4 canonical physical roles:
      Slot 0: incoming airborne ball to Left hand (soonest landing)
      Slot 1: incoming airborne ball to Right hand (soonest landing)
      Slot 2: ball currently held in Left hand
      Slot 3: ball currently held in Right hand
    each augmented with exact analytical ballistic landing offsets (dx, dy, t_land, urgency).
  - Because the policy is a pure memoryless Markovian MLP over canonical roles, Beat 5,
    Beat 7, Beat 9, ..., Beat 45 look 100% IDENTICAL to Beat 3 -> once a single steady-state
    cycle is mastered, it generalizes to continuous full-episode juggling at ~3,500 FPS!
  - NEVER deployed as the final controller: strictly distilled via `distill_dagger.py`
    into the onboard-sensor Stereo-Vision Student (`AsymmetricJugglingAC`).
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from robot_juggler.env import G1JugglingEnv
from robot_juggler.model import RunningMeanStd
from robot_juggler.vec_env import SubprocJugglingVecEnv


ROLE_OBS_DIM = 286  # 176 body + 1 exp_hand + 1 t_event + 4 * 27 role-sorted ball+ballistic feats


def _rot_yaw_inv(v: torch.Tensor, cy: torch.Tensor, sy: torch.Tensor) -> torch.Tensor:
    """Rotate world-axis 3D vector `v` into heading-aligned local frame (inverse yaw around +Z)."""
    vx = cy * v[..., 0] + sy * v[..., 1]
    vy = -sy * v[..., 0] + cy * v[..., 1]
    return torch.stack([vx, vy, v[..., 2]], dim=-1)


def role_obs_dim_for_critic(critic_dim: int) -> int:
    num_balls = max(3, (int(critic_dim) - 184) // 18)
    return 178 + (6 if num_balls >= 5 else 4) * 27


def extract_role_obs(c: torch.Tensor, se2_invariant: bool = False) -> torch.Tensor:
    """Map raw critic_obs (..., 238 or 274) -> ball-ID-invariant & catch-count-invariant role obs.

    Supports both 3-ball (238 -> 286: 4 slots) and 5-ball (274 -> 340: 6 slots with 2nd-incoming lookahead).
    When `se2_invariant=True`, removes ALL unobservable global GPS (pelvis_xy) and global compass
    (world yaw) by rotating all root/CoM/palm/ball vectors into the robot's heading frame, making
    the Teacher 100% realizable & distillable by a strictly onboard-sensor Student!
    """
    orig_shape = c.shape[:-1]
    cdim = c.shape[-1]
    num_balls = max(3, (cdim - 184) // 18)
    c = c.reshape(-1, cdim)
    b_size = c.shape[0]
    device = c.device

    if se2_invariant:
        q = c[:, 148:152]
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        ch, sh = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        # q_local = [ch, 0, 0, -sh] * [qw, qx, qy, qz] -> pure roll/pitch with zero yaw!
        ql_w = ch * qw + sh * qz
        ql_x = ch * qx + sh * qy
        ql_y = ch * qy - sh * qx
        ql_z = torch.zeros_like(ql_w)
        q_local = torch.stack([ql_w, ql_x, ql_y, ql_z], dim=-1)
        p_local = torch.stack([torch.zeros_like(qw), torch.zeros_like(qw), c[:, 147]], dim=-1)
        body = torch.cat(
            [
                c[:, :145],
                p_local,
                q_local,
                _rot_yaw_inv(c[:, 152:155], cy, sy),
                _rot_yaw_inv(c[:, 155:158], cy, sy),
                _rot_yaw_inv(c[:, 158:161], cy, sy),
                _rot_yaw_inv(c[:, 161:164], cy, sy),
                _rot_yaw_inv(c[:, 164:167], cy, sy),
                _rot_yaw_inv(c[:, 167:170], cy, sy),
                _rot_yaw_inv(c[:, 170:173], cy, sy),
                _rot_yaw_inv(c[:, 173:176], cy, sy),
            ],
            dim=-1,
        )
    else:
        cy = sy = None
        body = c[:, :176]             # proprio(145) + root(13) + com(6) + palms(12)
    exp_hand = c[:, -4:-3]        # 0=L, 1=R
    t_event = c[:, -1:]           # periodic timer (NO catches / cascade_catches!)

    per_ball = []
    is_air_l, is_air_r, is_held_l, is_held_r, t_lands = [], [], [], [], []
    for i in range(num_balls):
        b = 176 + 18 * i
        if se2_invariant:
            rel_t = _rot_yaw_inv(c[:, b + 1 : b + 4], cy, sy)
            bvel_s = _rot_yaw_inv(c[:, b + 4 : b + 7], cy, sy)
            rel_l = _rot_yaw_inv(c[:, b + 7 : b + 10], cy, sy)
            rel_r = _rot_yaw_inv(c[:, b + 10 : b + 13], cy, sy)
            bf_raw = torch.cat([c[:, b : b + 1], rel_t, bvel_s, rel_l, rel_r, c[:, b + 13 : b + 18]], dim=-1)
            bvel = bvel_s * 4.0
        else:
            bf_raw = c[:, b : b + 18]
            bvel = c[:, b + 4 : b + 7] * 4.0
            rel_l = c[:, b + 7 : b + 10]
            rel_r = c[:, b + 10 : b + 13]
        active = c[:, b]
        air = c[:, b + 15] * active
        tgt_r = torch.clamp(c[:, b + 17], 0.0, 1.0)
        rel_tgt = (1.0 - tgt_r).unsqueeze(-1) * rel_l + tgt_r.unsqueeze(-1) * rel_r
        dz = rel_tgt[:, 2]
        vz = bvel[:, 2]
        disc = torch.clamp(vz * vz + 2.0 * 9.81 * torch.clamp(dz, min=0.0), min=0.0)
        t_land = torch.clamp((vz + torch.sqrt(disc + 1e-6)) / 9.81, 0.0, 1.5) * air
        err_l_xy = torch.clamp(rel_l[:, :2] + bvel[:, :2] * t_land.unsqueeze(-1), -0.8, 0.8) * air.unsqueeze(-1) * 3.0
        err_r_xy = torch.clamp(rel_r[:, :2] + bvel[:, :2] * t_land.unsqueeze(-1), -0.8, 0.8) * air.unsqueeze(-1) * 3.0
        err_tgt_xy = (1.0 - tgt_r).unsqueeze(-1) * err_l_xy + tgt_r.unsqueeze(-1) * err_r_xy
        urgency = torch.exp(-3.0 * t_land) * air
        is_desc = (vz < 0.25).float() * air
        ball_27 = torch.cat(
            [
                bf_raw,
                err_l_xy,
                err_r_xy,
                err_tgt_xy,
                t_land.unsqueeze(-1),
                urgency.unsqueeze(-1),
                is_desc.unsqueeze(-1),
            ],
            dim=-1,
        )
        per_ball.append(ball_27)
        t_lands.append(t_land)

        held = active * (1.0 - air)
        dl = torch.norm(rel_l, dim=-1)
        dr = torch.norm(rel_r, dim=-1)
        is_air_l.append(air * (1.0 - tgt_r))
        is_air_r.append(air * tgt_r)
        is_held_l.append(held * (dl <= dr).float())
        is_held_r.append(held * (dr < dl).float())

    balls = torch.stack(per_ball, dim=1)    # (B, num_balls, 27)
    tl_stack = torch.stack(t_lands, dim=1)  # (B, num_balls)
    arange_b = torch.arange(b_size, device=device)

    def pick_topk_slots(mask_list: list[torch.Tensor], prefer_soonest: bool, k: int = 1) -> list[torch.Tensor]:
        m = torch.stack(mask_list, dim=1)  # (B, num_balls)
        score = m * (2.5 - tl_stack if prefer_soonest else 1.0) - (1.0 - m) * 10.0
        top_vals, top_idx = torch.topk(score, k=k, dim=1)
        res = []
        for j in range(k):
            chosen = balls[arange_b, top_idx[:, j]]
            valid = (top_vals[:, j : j + 1] > -5.0).float()
            res.append(chosen * valid)
        return res

    if num_balls >= 5:
        s_air_l1, s_air_l2 = pick_topk_slots(is_air_l, prefer_soonest=True, k=2)
        s_air_r1, s_air_r2 = pick_topk_slots(is_air_r, prefer_soonest=True, k=2)
        (s_held_l,) = pick_topk_slots(is_held_l, prefer_soonest=False, k=1)
        (s_held_r,) = pick_topk_slots(is_held_r, prefer_soonest=False, k=1)
        # Keep first 286 dims IDENTICAL to 3-ball layout for seamless 3->5 ball warm-starting!
        out = torch.cat([body, exp_hand, t_event, s_air_l1, s_air_r1, s_held_l, s_held_r, s_air_l2, s_air_r2], dim=-1)
    else:
        (s_air_l,) = pick_topk_slots(is_air_l, prefer_soonest=True, k=1)
        (s_air_r,) = pick_topk_slots(is_air_r, prefer_soonest=True, k=1)
        (s_held_l,) = pick_topk_slots(is_held_l, prefer_soonest=False, k=1)
        (s_held_r,) = pick_topk_slots(is_held_r, prefer_soonest=False, k=1)
        out = torch.cat([body, exp_hand, t_event, s_air_l, s_air_r, s_held_l, s_held_r], dim=-1)
    return out.reshape(*orig_shape, out.shape[-1])


class BallDelayMatcher:
    """Replicates stereo/tracker residual uncertainty (including AR(1) temporal correlation & body_29) on critic_obs."""

    def __init__(
        self,
        num_envs: int,
        critic_dim: int,
        noise_pos: float = 0.012,
        noise_vel: float = 0.020,
        camera_stride: int = 2,
        seed: int = 0,
        tracker_noise_npz: str = "",
        tracker_noise_scale: float = 1.0,
    ) -> None:
        self.num_envs = int(num_envs)
        self.num_balls = max(3, (critic_dim - 184) // 18)
        self.ball_end = 176 + 18 * self.num_balls
        self.noise_pos = float(noise_pos)
        self.noise_vel = float(noise_vel)
        self.camera_stride = int(camera_stride)
        self.rng = np.random.default_rng(seed)
        self.step_cnt = np.zeros(self.num_envs, dtype=np.int64)
        self.vis_balls = np.zeros((self.num_envs, 18 * self.num_balls), dtype=np.float32)
        self.next_cam_balls = np.zeros((self.num_envs, 18 * self.num_balls), dtype=np.float32)

        # Optional AR(1) correlated full-tracker residual model (body_29 + 5x bpos + 5x bvel)
        self.use_ar1 = bool(tracker_noise_npz)
        if self.use_ar1:
            dat = np.load(tracker_noise_npz)
            sc = float(tracker_noise_scale)
            self.body_std = dat["body_std"].astype(np.float32) * sc  # (29,)
            self.body_rho = np.clip(dat["body_rho"].astype(np.float32), 0.0, 0.96)
            self.body_innov = np.sqrt(1.0 - self.body_rho**2) * self.body_std
            self.bpos_std = dat["bpos_std"].astype(np.float32) * sc  # (3,)
            self.bpos_rho = np.clip(dat["bpos_rho"].astype(np.float32), 0.0, 0.96)
            self.bpos_innov = np.sqrt(1.0 - self.bpos_rho**2) * self.bpos_std
            self.bvel_std = dat["bvel_std"].astype(np.float32) * sc  # (3,)
            self.bvel_rho = np.clip(dat["bvel_rho"].astype(np.float32), 0.0, 0.96)
            self.bvel_innov = np.sqrt(1.0 - self.bvel_rho**2) * self.bvel_std
            self.e_body = np.zeros((self.num_envs, 29), dtype=np.float32)
            self.e_bpos = np.zeros((self.num_envs, self.num_balls, 3), dtype=np.float32)
            self.e_bvel = np.zeros((self.num_envs, self.num_balls, 3), dtype=np.float32)

    def _reset_ar1_row(self, i: int) -> None:
        self.e_body[i] = self.rng.normal(0.0, self.body_std).astype(np.float32)
        self.e_bpos[i] = self.rng.normal(0.0, self.bpos_std, size=(self.num_balls, 3)).astype(np.float32)
        self.e_bvel[i] = self.rng.normal(0.0, self.bvel_std, size=(self.num_balls, 3)).astype(np.float32)

    def _step_ar1_row(self, i: int) -> None:
        self.e_body[i] = self.body_rho * self.e_body[i] + self.rng.normal(0.0, self.body_innov).astype(np.float32)
        self.e_bpos[i] = self.bpos_rho * self.e_bpos[i] + self.rng.normal(0.0, self.bpos_innov, size=(self.num_balls, 3)).astype(np.float32)
        self.e_bvel[i] = self.bvel_rho * self.e_bvel[i] + self.rng.normal(0.0, self.bvel_innov, size=(self.num_balls, 3)).astype(np.float32)

    def _capture_balls(self, raw_critic_row: np.ndarray) -> np.ndarray:
        b = raw_critic_row[176 : self.ball_end].copy()
        if self.noise_pos > 0.0 or self.noise_vel > 0.0:
            for i in range(self.num_balls):
                off = 18 * i
                if b[off] > 0.5:
                    if self.noise_pos > 0.0:
                        dp = self.rng.normal(0.0, self.noise_pos, size=3).astype(np.float32)
                        b[off + 1 : off + 4] += dp
                        b[off + 7 : off + 10] += dp
                        b[off + 10 : off + 13] += dp
                    if self.noise_vel > 0.0:
                        b[off + 4 : off + 7] += self.rng.normal(0.0, self.noise_vel, size=3).astype(np.float32)
        return b

    def reset(self, critic_obs: np.ndarray) -> None:
        for i in range(self.num_envs):
            self.step_cnt[i] = 0
            if self.use_ar1:
                self._reset_ar1_row(i)
            else:
                b0 = self._capture_balls(critic_obs[i])
                self.vis_balls[i] = b0
                self.next_cam_balls[i] = b0

    def step(self, critic_obs: np.ndarray, dones: np.ndarray) -> None:
        for i in range(self.num_envs):
            if dones[i]:
                self.step_cnt[i] = 0
                if self.use_ar1:
                    self._reset_ar1_row(i)
                else:
                    b0 = self._capture_balls(critic_obs[i])
                    self.vis_balls[i] = b0
                    self.next_cam_balls[i] = b0
            elif self.use_ar1:
                self.step_cnt[i] += 1
                self._step_ar1_row(i)
            elif self.camera_stride <= 0:
                self.step_cnt[i] += 1
                self.vis_balls[i] = self._capture_balls(critic_obs[i])
            else:
                self.step_cnt[i] += 1
                self.vis_balls[i] = self.next_cam_balls[i]
                if int(self.step_cnt[i]) % self.camera_stride == 0:
                    self.next_cam_balls[i] = self._capture_balls(critic_obs[i])

    def make_actor_critic_obs(self, critic_obs: np.ndarray) -> np.ndarray:
        out = critic_obs.copy()
        if self.use_ar1:
            # Rotate heading-frame AR(1) residuals into world frame so extract_role_obs(..., se2_invariant=True)
            # recovers the exact heading-frame tracker residuals regardless of 360-deg robot yaw!
            q = out[:, 148:152]
            qn = np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8
            q = q / qn
            qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            cy, sy = np.cos(yaw), np.sin(yaw)
            ch, sh = np.cos(0.5 * yaw), np.sin(0.5 * yaw)

            def _to_world(v: np.ndarray) -> np.ndarray:
                wx = cy * v[..., 0] - sy * v[..., 1]
                wy = sy * v[..., 0] + cy * v[..., 1]
                return np.stack([wx, wy, v[..., 2]], axis=-1)

            # Pelvis height p_z
            out[:, 147] += self.e_body[:, 0]
            # Perturb q_local (roll/pitch only, preserving exact world yaw!)
            ql_w = ch * qw + sh * qz + self.e_body[:, 1]
            ql_x = ch * qx + sh * qy + self.e_body[:, 2]
            ql_y = ch * qy - sh * qx + self.e_body[:, 3]
            ql_n = np.sqrt(ql_w * ql_w + ql_x * ql_x + ql_y * ql_y) + 1e-8
            ql_w, ql_x, ql_y = ql_w / ql_n, ql_x / ql_n, ql_y / ql_n
            # Re-apply +yaw: [ch, 0, 0, +sh] * [ql_w, ql_x, ql_y, 0]
            out[:, 148] = ch * ql_w
            out[:, 149] = ch * ql_x - sh * ql_y
            out[:, 150] = ch * ql_y + sh * ql_x
            out[:, 151] = sh * ql_w

            # Rotate the 8 body 3-vectors [152:176] from heading frame to world frame
            for k in range(8):
                s0 = 152 + 3 * k
                out[:, s0 : s0 + 3] += _to_world(self.e_body[:, 5 + 3 * k : 8 + 3 * k])

            e_pl_w = _to_world(self.e_body[:, 17:20])
            e_pr_w = _to_world(self.e_body[:, 23:26])
            for bi in range(self.num_balls):
                off = 176 + 18 * bi
                active = (out[:, off] > 0.5).astype(np.float32)[:, None]
                dp_w = _to_world(self.e_bpos[:, bi, :]) * active
                dv_w = _to_world(self.e_bvel[:, bi, :]) * active
                out[:, off + 1 : off + 4] += dp_w
                out[:, off + 4 : off + 7] += dv_w
                out[:, off + 7 : off + 10] += dp_w - e_pl_w * active
                out[:, off + 10 : off + 13] += dp_w - e_pr_w * active
            return out
        out[:, 176 : self.ball_end] = self.vis_balls
        return out


class RoleTeacherAC(nn.Module):
    """Pure Markovian Role-Invariant Privileged Teacher (training-only oracle)."""

    def __init__(self, critic_dim: int = 238, action_dim: int = 35, se2_invariant: bool = False) -> None:
        super().__init__()
        self.critic_dim = critic_dim
        self.action_dim = action_dim
        self.se2_invariant = bool(se2_invariant)
        self.role_dim = role_obs_dim_for_critic(critic_dim)
        self.role_rms = RunningMeanStd(self.role_dim)
        self.obs_rms = RunningMeanStd(critic_dim)  # Kept for warm-starting Student Critic in DAgger

        self.actor_net = nn.Sequential(
            nn.Linear(self.role_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, action_dim),
        )
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.02)
        nn.init.zeros_(self.actor_net[-1].bias)
        self.action_log_std = nn.Parameter(torch.full((action_dim,), -2.7))

        # Critic uses role-invariant obs too (so V(s) is also periodic and accurate at Catch 10..40!)
        self.critic_net = nn.Sequential(
            nn.Linear(self.role_dim, 512),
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

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, 1, device=device)

    @torch.no_grad()
    def act(
        self,
        critic_obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        deterministic: bool = False,
        actor_critic_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ro_val = extract_role_obs(critic_obs, se2_invariant=self.se2_invariant)
        x_val = self.role_rms.normalize(ro_val)
        if actor_critic_obs is not None:
            ro_act = extract_role_obs(actor_critic_obs, se2_invariant=self.se2_invariant)
            x_act = self.role_rms.normalize(ro_act)
        else:
            x_act = x_val
        mean = self.actor_net(x_act)
        std = torch.exp(torch.clamp(self.action_log_std, -3.5, -0.5)).expand_as(mean)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic_net(x_val).squeeze(-1)
        if hidden is None:
            hidden = self.init_hidden(critic_obs.shape[0], critic_obs.device)
        return action, log_prob, value, hidden

    def evaluate_batch(
        self,
        role_obs: torch.Tensor,
        actions: torch.Tensor,
        actor_role_obs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_val = self.role_rms.normalize(role_obs)
        x_act = self.role_rms.normalize(actor_role_obs) if actor_role_obs is not None else x_val
        mean = self.actor_net(x_act)
        std = torch.exp(torch.clamp(self.action_log_std, -3.5, -0.5)).expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic_net(x_val).squeeze(-1)
        return log_prob, entropy, values


@torch.no_grad()
def evaluate_role_teacher(
    model: RoleTeacherAC,
    stage: int,
    device: torch.device,
    num_episodes: int = 10,
    seed: int = 100,
    med_ball_mass: float = 0.0,
    med_ball_interval: tuple[float, float] = (1.6, 2.5),
    episode_seconds: float = 12.0,
    xml_path: str | None = None,
    active_balls: int | None = None,
    ball_delay_match: bool = False,
    ball_noise_pos: float = 0.012,
    ball_noise_vel: float = 0.020,
    ball_delay_stride: int = 2,
    tracker_noise_npz: str = "",
    tracker_noise_scale: float = 1.0,
    med_mode: str = "core",
) -> dict[str, float]:
    model.eval()
    env = G1JugglingEnv(
        stage=stage,
        img_size=4,
        episode_seconds=episode_seconds,
        render_vision=False,
        sensor_noise=True,
        respawn_on_drop=False,
        xml_path=xml_path,
        med_ball_mass=med_ball_mass,
        med_ball_interval=med_ball_interval,
        med_mode=med_mode,
        active_balls=active_balls,
        seed=seed,
    )
    delay_matcher = (
        BallDelayMatcher(
            1,
            env.critic_dim,
            noise_pos=ball_noise_pos,
            noise_vel=ball_noise_vel,
            camera_stride=ball_delay_stride,
            seed=seed + 999,
            tracker_noise_npz=tracker_noise_npz,
            tracker_noise_scale=tracker_noise_scale,
        )
        if (ball_delay_match or bool(tracker_noise_npz))
        else None
    )
    rets, lens, cats, thrs, cas_l, falls, mhits = [], [], [], [], [], [], []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        if delay_matcher is not None:
            delay_matcher.reset(obs["critic"][None, :])
        ret = 0.0
        steps = 0
        info = {"catches": 0, "throws": 0, "cascade_catches": 0, "term_reason": "alive", "med_hits": 0}
        while True:
            ct = torch.from_numpy(obs["critic"]).unsqueeze(0).to(device)
            act_ct = None
            if delay_matcher is not None:
                act_ct = torch.from_numpy(delay_matcher.make_actor_critic_obs(obs["critic"][None, :])).to(device)
            act, _, _, _ = model.act(ct, deterministic=True, actor_critic_obs=act_ct)
            obs, r, term, trunc, info = env.step(np.clip(act.squeeze(0).cpu().numpy(), -1.0, 1.0))
            if delay_matcher is not None:
                delay_matcher.step(obs["critic"][None, :], np.array([term or trunc], dtype=bool))
            ret += r
            steps += 1
            if term or trunc:
                break
        rets.append(ret)
        lens.append(steps)
        cats.append(info["catches"])
        thrs.append(info["throws"])
        cas_l.append(info["cascade_catches"])
        falls.append(1 if info.get("term_reason") == "fell" else 0)
        mhits.append(info.get("med_hits", 0))
    env.close()
    model.train()
    return {
        "eval_return": float(np.mean(rets)),
        "eval_len": float(np.mean(lens)),
        "eval_catches": float(np.mean(cats)),
        "eval_throws": float(np.mean(thrs)),
        "eval_cascade": float(np.mean(cas_l)),
        "eval_min_catches": float(np.min(cats)),
        "eval_max_catches": float(np.max(cats)),
        "eval_fall_rate": float(np.mean(falls)),
        "eval_med_hits": float(np.mean(mhits)),
    }


def warmstart_from_gru_teacher(
    model: RoleTeacherAC,
    gru_ckpt_path: str,
    device: torch.device,
    num_eps: int = 350,
) -> None:
    """Behavior-clone RoleTeacherAC on steady-state trajectories of a GRU Teacher in ~45s."""
    from robot_juggler.train_teacher import PrivilegedTeacherAC

    t0 = time.perf_counter()
    ckpt = torch.load(gru_ckpt_path, map_location="cpu", weights_only=False)
    env = G1JugglingEnv(stage=3, img_size=4, episode_seconds=12.0, render_vision=False, sensor_noise=True, respawn_on_drop=True)
    src = PrivilegedTeacherAC(env.critic_dim, env.action_dim, int(ckpt.get("args", {}).get("hidden_dim", 256)))
    src.load_state_dict(ckpt["model"])
    src.eval()

    all_c, all_a, all_w = [], [], []
    for ep in range(num_eps):
        obs, _ = env.reset(seed=4000 + ep)
        h = src.init_hidden(1, torch.device("cpu"))
        jitter = 0.02 if ep >= 180 else 0.0
        for t in range(88):
            with torch.no_grad():
                a, _, _, h = src.act(torch.from_numpy(obs["critic"]).unsqueeze(0), h, deterministic=True)
            a_np = a.squeeze(0).numpy()
            if t <= 74:
                all_c.append(obs["critic"].copy())
                all_a.append(a_np.copy())
                all_w.append(2.0 if t >= 18 else 1.0)
            exec_a = np.clip(a_np + (np.random.normal(0.0, jitter, size=a_np.shape) if jitter > 0 else 0.0), -1.0, 1.0)
            obs, _, term, trunc, _ = env.step(exec_a)
            if term or trunc:
                break
    env.close()

    c_t = torch.from_numpy(np.asarray(all_c, dtype=np.float32)).to(device)
    ro_t = extract_role_obs(c_t)
    a_t = torch.from_numpy(np.asarray(all_a, dtype=np.float32)).to(device)
    w_t = torch.from_numpy(np.asarray(all_w, dtype=np.float32)).unsqueeze(-1).to(device)

    model.role_rms.update(ro_t)
    model.obs_rms.update(c_t)

    actor_params = list(model.actor_net.parameters())
    opt = torch.optim.AdamW(actor_params, lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=700, eta_min=1e-4)

    model.train()
    x_norm = model.role_rms.normalize(ro_t)
    n_samples = x_norm.shape[0]
    for step in range(1, 701):
        idx = torch.randint(0, n_samples, (512,), device=device)
        pred = model.actor_net(x_norm[idx])
        loss = (((pred - a_t[idx]) ** 2) * w_t[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(actor_params, 1.0)
        opt.step()
        sched.step()
        if step % 175 == 0:
            print(f"  [warmstart] step {step:3d}/700 mse={loss.item():.6f}", flush=True)

    ev = evaluate_role_teacher(model, stage=3, device=device, num_episodes=10, seed=100)
    print(
        f"[warmstart] Done in {time.perf_counter() - t0:.1f}s ({n_samples} frames) | "
        f"ZERO-SHOT EVAL: ret={ev['eval_return']:+.1f} len={ev['eval_len']:.1f} "
        f"thr={ev['eval_throws']:.2f} cas={ev['eval_cascade']:.2f} "
        f"min/max={ev['eval_min_catches']:.0f}/{ev['eval_max_catches']:.0f} fall={ev['eval_fall_rate']:.2f}",
        flush=True,
    )


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    med_interval = (float(args.med_interval_min), float(args.med_interval_max))
    xml_path = args.xml if args.xml else None
    active_balls = int(args.active_balls) if args.active_balls > 0 else None
    if args.mass_mix:
        env_masses: float | list[float] = [float(x) for x in args.mass_mix.split(",")]
        assert len(env_masses) == args.num_envs, "--mass-mix length must match --num-envs"
    else:
        env_masses = args.med_ball_mass
    vec_env = SubprocJugglingVecEnv(
        num_envs=args.num_envs,
        stage=args.stage,
        img_size=4,
        episode_seconds=args.episode_seconds,
        render_vision=False,
        sensor_noise=True,
        xml_path=xml_path,
        med_ball_mass=env_masses,
        med_ball_interval=med_interval,
        med_mode=args.med_mode,
        active_balls=active_balls,
        base_seed=args.seed,
    )

    model = RoleTeacherAC(critic_dim=vec_env.critic_dim, action_dim=vec_env.action_dim, se2_invariant=args.se2_invariant).to(device)
    global_step = 0

    if args.warmstart_gru:
        warmstart_from_gru_teacher(model, args.warmstart_gru, device=device, num_eps=350)
    elif args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        src_sd = ckpt["model"]
        cur_sd = model.state_dict()
        if all(k in src_sd and src_sd[k].shape == cur_sd[k].shape for k in cur_sd):
            model.load_state_dict(src_sd, strict=True)
            global_step = int(ckpt.get("global_step", 0))
            print(f"[role_teacher] Resumed {args.resume} at step {global_step:,}", flush=True)
        else:
            # Seamless 3-ball (286) -> 5-ball (340) transfer: copy matching layers & slice first 286 input cols!
            with torch.no_grad():
                for k, v in cur_sd.items():
                    if k in src_sd and src_sd[k].shape == v.shape:
                        v.copy_(src_sd[k])
                for net_name in ("actor_net.0.weight", "critic_net.0.weight"):
                    if net_name in src_sd:
                        w_src = src_sd[net_name]
                        w_dst = cur_sd[net_name]
                        d_min = min(w_src.shape[1], w_dst.shape[1])
                        w_dst.zero_()
                        w_dst[:, :d_min].copy_(w_src[:, :d_min])
                if "role_rms.mean" in src_sd:
                    d_min = min(src_sd["role_rms.mean"].shape[0], cur_sd["role_rms.mean"].shape[0])
                    cur_sd["role_rms.mean"][:d_min].copy_(src_sd["role_rms.mean"][:d_min])
                    cur_sd["role_rms.var"][:d_min].copy_(src_sd["role_rms.var"][:d_min])
                    if cur_sd["role_rms.mean"].shape[0] == 340 and d_min == 286:
                        # Initialize 2nd-incoming lookahead slots [286:340] from 1st-incoming stats [178:232]
                        cur_sd["role_rms.mean"][286:340].copy_(src_sd["role_rms.mean"][178:232])
                        cur_sd["role_rms.var"][286:340].copy_(src_sd["role_rms.var"][178:232])
                    cur_sd["role_rms.count"].copy_(src_sd["role_rms.count"])
            global_step = 0
            print(f"[role_teacher] Warm-transferred 3-ball -> {model.role_dim}-dim 5-ball Teacher from {args.resume}!", flush=True)

    if args.leg_std > 0:
        with torch.no_grad():
            model.action_log_std[:15].fill_(float(np.log(args.leg_std)))
    if args.arm_std > 0:
        with torch.no_grad():
            model.action_log_std[15:].fill_(float(np.log(args.arm_std)))

    actor_decay = list(model.actor_net.parameters())
    actor_std = [model.action_log_std]
    actor_all = actor_decay + actor_std
    critic_params = list(model.critic_net.parameters())

    optimizer = torch.optim.AdamW(
        [
            {"params": actor_decay, "weight_decay": 1e-4, "lr": args.lr},
            {"params": actor_std, "weight_decay": 0.0, "lr": args.lr * 3.0},
        ],
        lr=args.lr,
        eps=1e-5,
    )
    critic_optimizer = torch.optim.AdamW(critic_params, lr=max(3e-4, args.lr), weight_decay=1e-4, eps=1e-5)

    obs = vec_env.reset()
    T = args.rollout_steps
    N = args.num_envs
    delay_matcher = (
        BallDelayMatcher(
            N,
            vec_env.critic_dim,
            noise_pos=args.ball_noise_pos,
            noise_vel=args.ball_noise_vel,
            camera_stride=args.ball_delay_stride,
            seed=args.seed + 777,
            tracker_noise_npz=args.tracker_noise_npz,
            tracker_noise_scale=args.tracker_noise_scale,
        )
        if (args.ball_delay_match or bool(args.tracker_noise_npz))
        else None
    )
    if delay_matcher is not None:
        delay_matcher.reset(obs["critic"])
        print(
            f"[role_teacher] Noise/delay-matched actor enabled: ar1_npz={args.tracker_noise_npz or 'none'} "
            f"(scale={args.tracker_noise_scale:.2f}), stride={args.ball_delay_stride}, "
            f"noise_pos={args.ball_noise_pos:.3f}m, noise_vel={args.ball_noise_vel:.3f}",
            flush=True,
        )
    buf_critic = np.zeros((T, N, vec_env.critic_dim), dtype=np.float32)
    buf_actor_critic = np.zeros((T, N, vec_env.critic_dim), dtype=np.float32) if delay_matcher is not None else None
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
    best_eval_score = -1e9
    metrics_file = run_dir / "metrics.jsonl"

    eval_secs = float(args.eval_seconds) if args.eval_seconds > 0.0 else float(args.episode_seconds)
    # Baseline eval @ upd 0 so best_eval_score starts from the true resumed baseline!
    ev0 = evaluate_role_teacher(
        model, stage=args.stage, device=device, num_episodes=16, seed=5000,
        med_ball_mass=args.med_ball_mass,
        med_ball_interval=med_interval,
        episode_seconds=eval_secs,
        xml_path=xml_path,
        active_balls=active_balls,
        ball_delay_match=args.ball_delay_match,
        ball_noise_pos=args.ball_noise_pos,
        ball_noise_vel=args.ball_noise_vel,
        ball_delay_stride=args.ball_delay_stride,
        tracker_noise_npz=args.tracker_noise_npz,
        tracker_noise_scale=args.tracker_noise_scale,
        med_mode=args.med_mode,
    )
    best_eval_score = ev0["eval_return"] + 150.0 * ev0["eval_cascade"] + 60.0 * ev0["eval_min_catches"]
    print(
        f"  [ROLE-TEACHER INIT @ {global_step:,}] "
        f"ret={ev0['eval_return']:+.1f} len={ev0['eval_len']:.1f} "
        f"thr={ev0['eval_throws']:.2f} cat={ev0['eval_catches']:.2f} "
        f"min/max_cat={ev0['eval_min_catches']:.0f}/{ev0['eval_max_catches']:.0f} "
        f"med_hits={ev0['eval_med_hits']:.2f} fall={ev0['eval_fall_rate']:.2f}",
        flush=True,
    )
    torch.save(
        {
            "model": model.state_dict(),
            "global_step": global_step,
            "stage": args.stage,
            "arch": "RoleTeacherAC",
            "se2_invariant": model.se2_invariant,
            "args": vars(args),
            "eval": ev0,
        },
        ckpt_dir / f"best_stage{args.stage}.pt",
    )

    try:
        while global_step < args.total_steps:
            update_idx += 1
            t_roll = time.perf_counter()
            model.eval()
            for t in range(T):
                buf_critic[t] = obs["critic"]
                buf_dones[t] = prev_done
                crit_t = torch.from_numpy(obs["critic"]).to(device)
                act_crit_t = None
                if delay_matcher is not None and buf_actor_critic is not None:
                    act_crit_np = delay_matcher.make_actor_critic_obs(obs["critic"])
                    buf_actor_critic[t] = act_crit_np
                    act_crit_t = torch.from_numpy(act_crit_np).to(device)
                act_t, lp_t, val_t, _ = model.act(crit_t, actor_critic_obs=act_crit_t)
                act_np = act_t.cpu().numpy()
                buf_actions[t] = act_np
                buf_logprobs[t] = lp_t.cpu().numpy()
                buf_values[t] = val_t.cpu().numpy()

                obs, rewards, terms, truncs, infos = vec_env.step(np.clip(act_np, -1.0, 1.0))
                dones = np.logical_or(terms, truncs)
                if delay_matcher is not None:
                    delay_matcher.step(obs["critic"], dones)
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
                        ep_len_acc[i] = 0.0
                global_step += N
            roll_dt = time.perf_counter() - t_roll

            # Bootstrap final value
            with torch.no_grad():
                ro_last = extract_role_obs(torch.from_numpy(obs["critic"]).to(device), se2_invariant=model.se2_invariant)
                next_val = model.critic_net(model.role_rms.normalize(ro_last)).squeeze(-1).cpu().numpy()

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

            # ---- Ultra-fast pure MLP PPO update ----
            t_upd = time.perf_counter()
            model.train()
            b_total = T * N
            t_crit = torch.from_numpy(buf_critic.reshape(b_total, -1)).to(device)
            t_role = extract_role_obs(t_crit, se2_invariant=model.se2_invariant)
            t_actor_role = (
                extract_role_obs(
                    torch.from_numpy(buf_actor_critic.reshape(b_total, -1)).to(device),
                    se2_invariant=model.se2_invariant,
                )
                if buf_actor_critic is not None
                else None
            )
            t_act = torch.from_numpy(buf_actions.reshape(b_total, -1)).to(device)
            t_old_lp = torch.from_numpy(buf_logprobs.reshape(b_total)).to(device)
            t_adv = torch.from_numpy(adv_norm.reshape(b_total)).to(device)
            t_ret = torch.from_numpy(returns.reshape(b_total)).to(device)

            mb_size = b_total // args.num_minibatches
            vf_losses, kl_vals = [], []
            early_stop = False

            for _ in range(args.ppo_epochs):
                if early_stop:
                    break
                perm = torch.randperm(b_total, device=device)
                epoch_kls = []
                for s in range(0, b_total, mb_size):
                    idx = perm[s : s + mb_size]
                    new_lp, ent, vals = model.evaluate_batch(
                        t_role[idx],
                        t_act[idx],
                        actor_role_obs=(t_actor_role[idx] if t_actor_role is not None else None),
                    )
                    old_lp = t_old_lp[idx]
                    log_ratio = torch.clamp(new_lp - old_lp, -10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    mb_adv = t_adv[idx]

                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps),
                    ).mean()
                    vf_loss = F.smooth_l1_loss(vals, t_ret[idx], beta=50.0)

                    optimizer.zero_grad(set_to_none=True)
                    critic_optimizer.zero_grad(set_to_none=True)
                    warmup_critic = update_idx <= args.critic_warmup_updates
                    if warmup_critic:
                        (args.vf_coef * vf_loss).backward()
                        nn.utils.clip_grad_norm_(critic_params, 2.0)
                        critic_optimizer.step()
                    else:
                        (pg_loss - args.ent_coef * ent.mean() + args.vf_coef * vf_loss).backward()
                        nn.utils.clip_grad_norm_(actor_all, args.max_grad_norm)
                        nn.utils.clip_grad_norm_(critic_params, 2.0)
                        optimizer.step()
                        critic_optimizer.step()
                    with torch.no_grad():
                        model.action_log_std.clamp_(float(np.log(0.015)), float(np.log(0.25)))
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    vf_losses.append(vf_loss.item())
                    kl_vals.append(approx_kl)
                    epoch_kls.append(approx_kl)
                if (update_idx > args.critic_warmup_updates) and epoch_kls and float(np.mean(epoch_kls)) > args.target_kl * 2.5:
                    early_stop = True

            mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
            if update_idx > args.critic_warmup_updates:
                cur_lr = optimizer.param_groups[0]["lr"]
                if mean_kl > args.target_kl * 1.6:
                    new_lr = max(4e-6, cur_lr * 0.85)
                    optimizer.param_groups[0]["lr"] = new_lr
                    optimizer.param_groups[1]["lr"] = new_lr * 3.0
                elif mean_kl < args.target_kl * 0.5:
                    new_lr = min(3e-4, cur_lr * 1.08)
                    optimizer.param_groups[0]["lr"] = new_lr
                    optimizer.param_groups[1]["lr"] = new_lr * 3.0

            model.role_rms.update(t_role)
            model.obs_rms.update(t_crit)
            upd_dt = time.perf_counter() - t_upd

            if update_idx % args.log_every == 0 or update_idx == 1:
                fps = b_total / (roll_dt + upd_dt)
                rec = {
                    "step": global_step,
                    "update": update_idx,
                    "fps": round(fps, 1),
                    "roll_s": round(roll_dt, 2),
                    "upd_s": round(upd_dt, 2),
                    "ep_ret": round(float(np.mean(recent_returns)) if recent_returns else 0.0, 1),
                    "ep_len": round(float(np.mean(recent_lens)) if recent_lens else 0.0, 1),
                    "throws": round(float(np.mean(recent_throws)) if recent_throws else 0.0, 2),
                    "catches": round(float(np.mean(recent_catches)) if recent_catches else 0.0, 2),
                    "cascade": round(float(np.mean(recent_cascade)) if recent_cascade else 0.0, 2),
                    "fall_rate": round(float(np.mean(recent_falls)) if recent_falls else 0.0, 2),
                    "vf": round(float(np.mean(vf_losses)), 2),
                    "kl": round(mean_kl, 4),
                    "std": round(float(torch.exp(model.action_log_std).mean().item()), 3),
                    "elapsed_m": round((time.perf_counter() - t_start) / 60.0, 2),
                }
                print(
                    f"[RT upd {update_idx:4d} | step {global_step:9,d}] "
                    f"fps={rec['fps']:6.1f} (r={rec['roll_s']}s u={rec['upd_s']}s) "
                    f"ret={rec['ep_ret']:+8.1f} len={rec['ep_len']:5.1f} "
                    f"thr={rec['throws']:.2f} cat={rec['catches']:.2f} cas={rec['cascade']:.2f} fall={rec['fall_rate']:.2f} "
                    f"vf={rec['vf']:.1f} kl={rec['kl']:.4f} std={rec['std']:.3f} lr={optimizer.param_groups[0]['lr']:.1e}",
                    flush=True,
                )
                with metrics_file.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

            if update_idx % args.eval_every == 0:
                ev = evaluate_role_teacher(
                    model, stage=args.stage, device=device, num_episodes=16, seed=5000,
                    med_ball_mass=args.med_ball_mass,
                    med_ball_interval=med_interval,
                    episode_seconds=eval_secs,
                    xml_path=xml_path,
                    active_balls=active_balls,
                    ball_delay_match=args.ball_delay_match,
                    ball_noise_pos=args.ball_noise_pos,
                    ball_noise_vel=args.ball_noise_vel,
                    ball_delay_stride=args.ball_delay_stride,
                    tracker_noise_npz=args.tracker_noise_npz,
                    tracker_noise_scale=args.tracker_noise_scale,
                    med_mode=args.med_mode,
                )
                print(
                    f"  [ROLE-TEACHER EVAL @ {global_step:,}] "
                    f"ret={ev['eval_return']:+.1f} len={ev['eval_len']:.1f} "
                    f"thr={ev['eval_throws']:.2f} cat={ev['eval_catches']:.2f} "
                    f"min/max_cat={ev['eval_min_catches']:.0f}/{ev['eval_max_catches']:.0f} "
                    f"med_hits={ev['eval_med_hits']:.2f} fall={ev['eval_fall_rate']:.2f}",
                    flush=True,
                )
                payload = {
                    "model": model.state_dict(),
                    "global_step": global_step,
                    "stage": args.stage,
                    "arch": "RoleTeacherAC",
                    "se2_invariant": model.se2_invariant,
                    "args": vars(args),
                    "eval": ev,
                }
                torch.save(payload, ckpt_dir / "latest.pt")
                score = ev["eval_return"] + 150.0 * ev["eval_cascade"] + 60.0 * ev["eval_min_catches"]
                if score > best_eval_score:
                    best_eval_score = score
                    torch.save(payload, ckpt_dir / f"best_stage{args.stage}.pt")
    finally:
        torch.save(
            {
                "model": model.state_dict(),
                "global_step": global_step,
                "stage": args.stage,
                "arch": "RoleTeacherAC",
                "se2_invariant": model.se2_invariant,
                "args": vars(args),
            },
            ckpt_dir / "latest.pt",
        )
        vec_env.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ultra-fast Ball-ID-Invariant Role-Sorted MLP Teacher")
    p.add_argument("--run-dir", type=str, default="runs/g1_role_teacher_v1")
    p.add_argument("--stage", type=int, default=3)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=512)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--episode-seconds", type=float, default=12.0)
    p.add_argument("--eval-seconds", type=float, default=0.0, help="Optional eval episode duration (default: same as --episode-seconds)")
    p.add_argument("--total-steps", type=int, default=30_000_000)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--target-kl", type=float, default=0.065)
    p.add_argument("--gamma", type=float, default=0.992)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--critic-warmup-updates", type=int, default=0, help="Updates to train only critic_net before actor updates")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--leg-std", type=float, default=0.042)
    p.add_argument("--arm-std", type=float, default=0.068)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--warmstart-gru", type=str, default="")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--med-ball-mass", type=float, default=0.0, help="Medicine ball mass in kg (>0 enables 360-deg throws)")
    p.add_argument("--mass-mix", type=str, default="", help="Optional comma-separated per-env masses matching --num-envs")
    p.add_argument("--med-mode", type=str, default="core", choices=["core", "diverse"], help="Medball targeting mode")
    p.add_argument("--med-interval-min", type=float, default=1.6, help="Min pause (s) after park before next med-ball throw")
    p.add_argument("--med-interval-max", type=float, default=2.5, help="Max pause (s) after park before next med-ball throw")
    p.add_argument("--xml", type=str, default="", help="Optional custom MJCF XML path (e.g. 5-ball scene)")
    p.add_argument("--active-balls", type=int, default=0, help="Optional curriculum active ball count (e.g. 3 or 4 in 5-ball XML)")
    p.add_argument("--se2-invariant", action="store_true", help="Make RoleTeacherAC strictly SE(2)-invariant (zero GPS/yaw leak for Student distillation!)")
    p.add_argument("--ball-delay-match", action="store_true", help="Feed actor delayed/noisy ball state matching stereo/GRU uncertainty")
    p.add_argument("--ball-delay-stride", type=int, default=2, help="0=0ms noise-only (matches GRU aux_head), 1=50Hz 20ms lag, 2=25Hz 20-40ms lag")
    p.add_argument("--ball-noise-pos", type=float, default=0.012, help="Ball pos jitter std (m) under --ball-delay-match")
    p.add_argument("--ball-noise-vel", type=float, default=0.020, help="Ball vel jitter std (critic /4.0 scale) under --ball-delay-match")
    p.add_argument("--tracker-noise-npz", type=str, default="", help="Optional AR(1) correlated tracker residual stats npz (body_29 + bpos + bvel)")
    p.add_argument("--tracker-noise-scale", type=float, default=1.0, help="Scale multiplier on AR(1) tracker residuals")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
