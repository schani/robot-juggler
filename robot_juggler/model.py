"""Asymmetric Actor-Critic neural network for Unitree G1 stereo-vision juggling.

Actor (100% strictly onboard sensors):
  - Stereo RGB eyes (6, H, W) + retinal CoordConv (x, y) -> StereoCNN with SpatialSoftmax
  - Proprioception + IMU + Tactile (145,) -> MLP
  - Fused through GRU(256) temporal memory -> Gaussian policy over 35 G1 controls
  - Optional training-only auxiliary visual perception head (predicts 3D ball kinematics
    and gravity vector from the sensor latent to bootstrap stereo depth learning; never
    used at deployment and never feeds privileged data into the Actor).

Critic (training-only privileged value estimator):
  - Separate MLP over privileged simulator state (238,) -> scalar value V(s).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class RunningMeanStd(nn.Module):
    """Differentiable-free running normalizer saved cleanly in PyTorch state_dict."""

    def __init__(self, shape: int, clip: float = 10.0) -> None:
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1]).float()
        if flat.shape[0] < 2:
            return
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)
        batch_count = float(flat.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
        self.mean.copy_(new_mean)
        self.var.copy_(torch.clamp(m2 / tot_count, min=1e-4))
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) / torch.sqrt(self.var + 1e-6)
        return torch.clamp(out, -self.clip, self.clip)


class SpatialSoftmax(nn.Module):
    """Differentiable 2D Spatial Softmax preserving exact sub-pixel ball locations."""

    def __init__(self, height: int, width: int, init_temp: float = 0.25) -> None:
        super().__init__()
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(1, 1, height * width))
        self.register_buffer("pos_y", pos_y.reshape(1, 1, height * width))
        self.log_temp = nn.Parameter(torch.tensor(math.log(init_temp), dtype=torch.float32))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = torch.exp(torch.clamp(self.log_temp, -3.0, 1.5))
        probs = F.softmax(feat.reshape(b, c, h * w) / temp, dim=-1)
        exp_x = (probs * self.pos_x).sum(dim=-1)
        exp_y = (probs * self.pos_y).sum(dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)  # (B, 2*C)


class StereoVisionEncoder(nn.Module):
    """High-resolution CoordConv + SpatialSoftmax encoder over stereo RGB eyes (6, H, W)."""

    def __init__(self, img_size: int = 48, out_dim: int = 128, vis_arch: str = "legacy") -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.out_dim = int(out_dim)
        self.vis_arch = str(vis_arch)
        # Fixed retinal (x, y) coordinate grid (biologically equivalent to retinotopy)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.img_size),
            torch.linspace(-1.0, 1.0, self.img_size),
            indexing="ij",
        )
        coords = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0)  # (1, 2, H, W)
        self.register_buffer("coords", coords)

        if self.vis_arch == "binoc":
            # Full-res smooth color-opponent stereo + stride-4 context stream (assets/g1_juggling_5ball_binoc192_p12_fov148.xml)
            self.ipd = 0.156
            self.f_norm = 1.0 / math.tan(math.radians(148.0 * 0.5))
            self.register_buffer("pos_x_full", grid_x.reshape(1, 1, self.img_size * self.img_size))
            self.register_buffer("pos_y_full", grid_y.reshape(1, 1, self.img_size * self.img_size))
            ctx_ch = 64
            self.conv = nn.Sequential(
                nn.Conv2d(8, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, ctx_ch, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(ctx_ch, ctx_ch, kernel_size=3, stride=1, padding=1),
                nn.SiLU(),
            )
            feat_hw = self.img_size // 4
            self.spatial_softmax = SpatialSoftmax(feat_hw, feat_hw, init_temp=0.20)
            self.proj = nn.Sequential(
                nn.Linear(6 * 12 + ctx_ch * 3, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, self.out_dim),
                nn.LayerNorm(self.out_dim),
                nn.SiLU(),
            )
            return

        # Keep stride-4 spatial map (12x12 for 48px, 24x24 for 96px) so small juggling balls
        # and binocular stereo disparity remain razor-sharp!
        if self.vis_arch == "hd":
            ch = 96
            self.conv = nn.Sequential(
                nn.Conv2d(8, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(64, ch, kernel_size=3, stride=1, padding=1),
                nn.SiLU(),
            )
        else:
            ch = 64
            self.conv = nn.Sequential(
                nn.Conv2d(8, 32, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(32, ch, kernel_size=3, stride=2, padding=1),
                nn.SiLU(),
                nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1),
                nn.SiLU(),
            )
        feat_hw = self.img_size // 4
        self.spatial_softmax = SpatialSoftmax(feat_hw, feat_hw, init_temp=0.25)
        self.proj = nn.Sequential(
            nn.Linear(ch * 3, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.SiLU(),
        )

    @torch.no_grad()
    def _binoc_pinhole_stereo(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        """Pure RGB smooth onboard stereo features across 6 color opponent bands (no hard zero-teleports!)."""
        b = left.shape[0]
        feats_lr = []
        for img in (left, right):
            r, g, b_ch = img[:, 0], img[:, 1], img[:, 2]
            m0 = (r - torch.maximum(g, b_ch) - 0.14).clamp(0.0, 1.0)
            m1 = (torch.minimum(r, g) - b_ch - 0.14).clamp(0.0, 1.0)
            m2 = (b_ch - torch.maximum(r, g) - 0.14).clamp(0.0, 1.0)
            m3 = (g - torch.maximum(r, b_ch) - 0.14).clamp(0.0, 1.0)
            m4 = (torch.minimum(r, b_ch) - g - 0.14).clamp(0.0, 1.0)
            m5 = (torch.minimum(r * 1.1, b_ch) - g - 0.08).clamp(0.0, 1.0)
            masks = torch.stack([m0, m1, m2, m3, m4, m5], dim=1).reshape(b, 6, -1)
            # Smooth saturating weight (zero on background, ~1.0 on ball silhouette)
            wt = torch.clamp(masks * 10.0, 0.0, 1.0)
            area = wt.sum(dim=-1)
            vis_eye = torch.clamp(area / 4.0, 0.0, 1.0)
            probs = wt / (area.unsqueeze(-1) + 1e-6)
            ux = (probs * self.pos_x_full).sum(dim=-1) * vis_eye
            uy = (probs * self.pos_y_full).sum(dim=-1) * vis_eye
            log_a = torch.log1p(area) * 0.15
            feats_lr.append((ux, uy, vis_eye, log_a))
        (ul, vl, visl, logl), (ur, vr, visr, logr) = feats_lr
        both = visl * visr
        disp = (ul - ur) * both
        dy = (vl - vr) * both
        # Smooth bounded stereo depth proxy (C^inf, never spikes or hard-teleports!)
        disp_pos = F.softplus((disp - 0.01) * 16.0) / 16.0 + 0.025
        fwd = torch.clamp(self.ipd * self.f_norm / disp_pos, 0.15, 2.2) * both
        right_c = torch.clamp(0.5 * (ul + ur) / self.f_norm * fwd, -1.5, 1.5)
        up_c = torch.clamp(-0.5 * (vl + vr) / self.f_norm * fwd, -1.5, 1.5)
        return torch.cat([ul, vl, visl, logl, ur, vr, visr, logr, disp, fwd, right_c, up_c], dim=-1)

    def forward(self, vision: torch.Tensor) -> torch.Tensor:
        # vision: (B, 6, H, W) uint8 or float32 in [0, 255]
        x = vision.float() * (1.0 / 255.0)
        b = x.shape[0]
        coords = self.coords.expand(b, -1, -1, -1)
        if self.vis_arch == "binoc":
            geo_all = self._binoc_pinhole_stereo(x[:, 0:3], x[:, 3:6])
            fmap = self.conv(torch.cat([x, coords], dim=1))
            kp = self.spatial_softmax(fmap)
            peak = fmap.amax(dim=(2, 3))
            return self.proj(torch.cat([geo_all, kp, peak], dim=-1))
        x = torch.cat([x, coords], dim=1)  # (B, 8, H, W)
        fmap = self.conv(x)
        kp = self.spatial_softmax(fmap)         # (B, 128) exact spatial keypoints
        peak = fmap.amax(dim=(2, 3))            # (B, 64) crisp max-pooled ball/color presence
        return self.proj(torch.cat([kp, peak], dim=-1))


class SoftRoleArmEncoder(nn.Module):
    """Smooth C^inf permutation-invariant ball-role attention encoder (zero >0.5 topk cliffs)."""

    def __init__(self, body_dim: int, extra_dim: int, ball_dim: int = 26, emb_dim: int = 128) -> None:
        super().__init__()
        self.ball_dim = ball_dim
        self.emb_dim = emb_dim
        self.body_rms = RunningMeanStd(body_dim)
        self.ball_rms = RunningMeanStd(ball_dim)
        self.extra_rms = RunningMeanStd(extra_dim)
        self.ball_enc = nn.Sequential(
            nn.Linear(ball_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
        )
        self.q_proj = nn.Linear(body_dim, emb_dim * 4)
        self.k_proj = nn.Linear(emb_dim, emb_dim)
        self.out_dim = body_dim + extra_dim + emb_dim * 5 + 4 * ball_dim

    def forward(
        self,
        body: torch.Tensor,
        balls: torch.Tensor,
        extra: torch.Tensor,
        update_rms: bool = False,
    ) -> torch.Tensor:
        orig_shape = body.shape[:-1]
        num_balls = balls.shape[-2]
        b_flat = body.reshape(-1, body.shape[-1])
        x_flat = extra.reshape(-1, extra.shape[-1])
        balls_flat = balls.reshape(-1, num_balls, self.ball_dim)
        if update_rms:
            self.body_rms.update(b_flat.detach())
            self.extra_rms.update(x_flat.detach())
            self.ball_rms.update(balls_flat.detach().reshape(-1, self.ball_dim))
        b_n = self.body_rms.normalize(b_flat)
        x_n = self.extra_rms.normalize(x_flat)
        bl_n = self.ball_rms.normalize(balls_flat.reshape(-1, self.ball_dim)).reshape(-1, num_balls, self.ball_dim)

        b_emb = self.ball_enc(bl_n)  # (N, K, E)
        k = self.k_proj(b_emb)       # (N, K, E)
        q = self.q_proj(b_n).view(b_n.shape[0], 4, self.emb_dim)
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(float(self.emb_dim)), dim=-1)
        ctx_emb = torch.bmm(attn, b_emb).reshape(b_n.shape[0], -1)
        ctx_raw = torch.bmm(attn, bl_n).reshape(b_n.shape[0], -1)
        role_emb = b_emb.max(dim=1).values
        out = torch.cat([b_n, x_n, ctx_emb, ctx_raw, role_emb], dim=-1)
        return out.reshape(*orig_shape, out.shape[-1])


class AsymmetricJugglingAC(nn.Module):
    """Recurrent Stereo-Vision Actor + Privileged-State Critic."""

    def __init__(
        self,
        img_size: int = 48,
        proprio_dim: int = 145,
        critic_dim: int = 238,
        action_dim: int = 35,
        hidden_dim: int = 256,
        split_ballistic_head: bool = False,
        predict_body_vel: bool = False,
        role_sorted_arms: bool = False,
        upright_role_slots: bool = False,
        pure_arm_slots: bool = False,
        soft_role_attn: bool = False,
        vis_arch: str = "legacy",
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.vis_arch = str(vis_arch)
        self.vis_dim = 128
        fused_dim = self.vis_dim + 128
        self.split_ballistic_head = bool(split_ballistic_head)
        self.predict_body_vel = bool(predict_body_vel)
        self.role_sorted_arms = bool(role_sorted_arms)
        self.pure_arm_slots = bool(pure_arm_slots)
        self.soft_role_attn = bool(soft_role_attn)
        self.upright_role_slots = bool(upright_role_slots or self.pure_arm_slots)
        self.num_balls = max(3, (int(critic_dim) - int(proprio_dim) - 39) // 18)
        aux_dim = 3 + self.num_balls * 7
        vis_aux_dim = self.num_balls * 3
        ballistic_dim = self.num_balls * 4
        body_vel_dim = 6 if self.predict_body_vel else 0
        if self.upright_role_slots:
            upright_dim = 21 + (6 if self.num_balls >= 5 else 4) * 24
            role_arm_dim = upright_dim
        else:
            role_arm_dim = ((6 if self.num_balls >= 5 else 4) * 12) if self.role_sorted_arms else 0

        # Observation normalizers
        self.proprio_rms = RunningMeanStd(proprio_dim)
        self.critic_rms = RunningMeanStd(critic_dim)

        # ---- ACTOR (100% strictly onboard sensors) ----
        self.vision_encoder = StereoVisionEncoder(img_size=img_size, out_dim=self.vis_dim, vis_arch=self.vis_arch)
        self.proprio_encoder = nn.Sequential(
            nn.Linear(proprio_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.gru = nn.GRU(input_size=fused_dim, hidden_size=hidden_dim, batch_first=False)
        if self.split_ballistic_head:
            # High-capacity split leg/arm decoders fed [gru_out, vis_f, prop_f, aux_pred, ballistic_pred(, body_vel_pred)]
            # 100% strictly onboard sensors (aux_pred, ballistic_pred & body_vel_pred come purely from gru_out!)
            head_in = hidden_dim + fused_dim + aux_dim + ballistic_dim + body_vel_dim
            arm_in = (proprio_dim + role_arm_dim) if self.pure_arm_slots else (head_in + role_arm_dim)
            self.leg_head = nn.Sequential(
                nn.Linear(head_in, 384),
                nn.LayerNorm(384),
                nn.SiLU(),
                nn.Linear(384, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, 15),
            )
            if self.soft_role_attn:
                self.palm_head = nn.Sequential(
                    nn.Linear(proprio_dim, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(),
                    nn.Linear(256, 128),
                    nn.LayerNorm(128),
                    nn.SiLU(),
                    nn.Linear(128, 12),
                )
                self.role_flag_head = nn.Sequential(
                    nn.Linear(hidden_dim + fused_dim, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(),
                    nn.Linear(256, 2 * self.num_balls),
                )
                self.arm_soft_enc = SoftRoleArmEncoder(
                    body_dim=proprio_dim + 21,
                    extra_dim=hidden_dim + fused_dim,
                    ball_dim=26,
                    emb_dim=128,
                )
                self.arm_in_rms = None
                self.arm_head = nn.Sequential(
                    nn.Linear(self.arm_soft_enc.out_dim, 512),
                    nn.LayerNorm(512),
                    nn.SiLU(),
                    nn.Linear(512, 512),
                    nn.LayerNorm(512),
                    nn.SiLU(),
                    nn.Linear(512, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(),
                    nn.Linear(256, action_dim - 15),
                )
            elif self.upright_role_slots:
                self.palm_head = nn.Sequential(
                    nn.Linear(proprio_dim, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(),
                    nn.Linear(256, 128),
                    nn.LayerNorm(128),
                    nn.SiLU(),
                    nn.Linear(128, 12),
                )
                self.role_flag_head = nn.Sequential(
                    nn.Linear(hidden_dim + fused_dim, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(),
                    nn.Linear(256, 2 * self.num_balls),
                )
                self.arm_soft_enc = None
                self.arm_in_rms = RunningMeanStd(arm_in)
                self.arm_head = nn.Sequential(
                    nn.Linear(arm_in, 512),
                    nn.LayerNorm(512),
                    nn.SiLU(),
                    nn.Linear(512, 512),
                    nn.LayerNorm(512),
                    nn.SiLU(),
                    nn.Linear(512, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(),
                    nn.Linear(256, action_dim - 15),
                )
            else:
                self.palm_head = None
                self.role_flag_head = None
                self.arm_soft_enc = None
                self.arm_in_rms = None
                self.arm_head = nn.Sequential(
                    nn.Linear(arm_in, 384),
                    nn.LayerNorm(384),
                    nn.SiLU(),
                    nn.Linear(384, 256),
                    nn.LayerNorm(256),
                    nn.SiLU(),
                    nn.Linear(256, action_dim - 15),
                )
            nn.init.orthogonal_(self.leg_head[-1].weight, gain=0.02)
            nn.init.zeros_(self.leg_head[-1].bias)
            nn.init.orthogonal_(self.arm_head[-1].weight, gain=0.02)
            nn.init.zeros_(self.arm_head[-1].bias)
            self.actor_head = None
        else:
            # Legacy skip-connected actor head over [gru_out(256), vis_f, prop_f]
            self.actor_head = nn.Sequential(
                nn.Linear(hidden_dim + fused_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, 128),
                nn.SiLU(),
                nn.Linear(128, action_dim),
            )
            # Initialize final actor layer small so initial posture is balanced `juggle_ready`
            nn.init.orthogonal_(self.actor_head[-1].weight, gain=0.02)
            nn.init.zeros_(self.actor_head[-1].bias)
        self.action_log_std = nn.Parameter(torch.full((action_dim,), -1.75))

        # Training-only auxiliary perception head (never used at deployment!)
        # Predicts: gravity_tilt(3) + num_balls * [active(1), rel_pos(3), rel_vel(3)]
        self.aux_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.SiLU(),
            nn.Linear(128, aux_dim),
        )
        # Training-only PURE VISION auxiliary head (never used at deployment!):
        # Predicts num_balls * rel_pos(3) ONLY from [vision_encoder(vision), waist/neck kinematics]
        # (zero arm/leg proprio, zero GRU step counter!) -> prevents vision modality collapse!
        vis_q_dim = 5 if self.vis_arch == "binoc" else 2
        vis_aux_hid = 256 if self.vis_arch == "binoc" else (192 if self.vis_arch == "hd" else 128)
        self.vis_aux_head = nn.Sequential(
            nn.Linear(self.vis_dim + vis_q_dim, vis_aux_hid),
            nn.SiLU(),
            nn.Linear(vis_aux_hid, vis_aux_dim),
        )
        # Optional onboard IMU+proprio+optic-flow estimator for body-local [pelvis_vel(3), com_vel(3)]
        # Supervised from critic_obs ONLY during training; at deployment runs purely from GRU hidden state!
        if self.predict_body_vel:
            self.body_vel_head = nn.Sequential(
                nn.Linear(hidden_dim, 96),
                nn.SiLU(),
                nn.Linear(96, 6),
            )
        else:
            self.body_vel_head = None

        # ---- CRITIC (training-only privileged state) ----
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

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)

    def _actor_features_step(
        self,
        vision: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step actor forward pass. vision: (B, 6, H, W), proprio: (B, P), hidden: (1, B, H)."""
        vis_f = self.vision_encoder(vision)
        prop_f = self.proprio_encoder(self.proprio_rms.normalize(proprio))
        fused_step = torch.cat([vis_f, prop_f], dim=-1)  # (B, 256)
        out, new_hidden = self.gru(fused_step.unsqueeze(0), hidden)
        gru_out = out.squeeze(0)
        actor_in = torch.cat([gru_out, fused_step], dim=-1)  # (B, hidden_dim + 256)
        return actor_in, gru_out, new_hidden

    def _actor_features_seq(
        self,
        vision: torch.Tensor,
        proprio: torch.Tensor,
        dones: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sequence actor forward pass with exact episode-boundary hidden state resets.
        Returns: (actor_in (T,B,H+256), gru_out (T,B,H), vis_seq (T,B,128)).
        """
        t_len, b_size = vision.shape[0], vision.shape[1]
        if vision.ndim == 3:
            vis_flat = vision.reshape(t_len * b_size, self.vis_dim)
        else:
            vis_flat = self.vision_encoder(vision.reshape(t_len * b_size, *vision.shape[2:]))
        prop_flat = self.proprio_encoder(
            self.proprio_rms.normalize(proprio.reshape(t_len * b_size, -1))
        )
        fused = torch.cat([vis_flat, prop_flat], dim=-1).reshape(t_len, b_size, self.vis_dim + 128)
        vis_seq = vis_flat.reshape(t_len, b_size, self.vis_dim)

        # Mask initial hidden state when the first step of this chunk starts a fresh episode!
        h = init_hidden * (1.0 - dones[0].float()).view(1, b_size, 1)

        # Fast path: if no episode resets occur mid-chunk (t > 0), run fused GRU in one kernel
        if t_len <= 1 or not bool(torch.any(dones[1:] > 0.5).item()):
            gru_out, _ = self.gru(fused, h)
            return torch.cat([gru_out, fused], dim=-1), gru_out, vis_seq

        outputs = []
        for t in range(t_len):
            if t > 0:
                mask = (1.0 - dones[t].float()).view(1, b_size, 1)
                h = h * mask
            out_t, h = self.gru(fused[t : t + 1], h)
            outputs.append(out_t)
        gru_out = torch.cat(outputs, dim=0)
        return torch.cat([gru_out, fused], dim=-1), gru_out, vis_seq

    @staticmethod
    def _predicted_ballistic_feats(aux_pred: torch.Tensor) -> torch.Tensor:
        """Compute differentiable gravity-compensated ballistic landing features from onboard GRU aux predictions."""
        num_balls = (aux_pred.shape[-1] - 3) // 7
        # Recover unit world-down gravity vector in pelvis-local frame from g_tilt (= g_body + [0, 0, 1])
        g_raw = torch.cat([aux_pred[..., :2], aux_pred[..., 2:3] - 1.0], dim=-1)
        g_body = g_raw / torch.clamp(g_raw.norm(dim=-1, keepdim=True), min=1e-4)
        u_up = -g_body
        feats = []
        for i in range(num_balls):
            b = aux_pred[..., 3 + 7 * i : 3 + 7 * (i + 1)]
            rel_pos = b[..., 1:4]
            rel_vel = b[..., 4:7] * 4.0  # m/s in body frame
            # True world-vertical height & velocity above palm catching plane (~0.10m below pelvis)
            dz = torch.clamp((rel_pos * u_up).sum(dim=-1, keepdim=True) + 0.10, min=0.0, max=2.0)
            vz = torch.clamp((rel_vel * u_up).sum(dim=-1, keepdim=True), -6.5, 6.5)
            disc = torch.clamp(vz * vz + 2.0 * 9.81 * dz, min=0.0)
            t_land = torch.clamp((vz + torch.sqrt(disc + 1e-4)) / 9.81, 0.0, 1.5)
            # True world-gravity projectile landing spot in pelvis frame (compensates pelvis roll/pitch tilt!)
            land_xy = torch.clamp(
                rel_pos[..., :2] + rel_vel[..., :2] * t_land + 0.5 * 9.81 * g_body[..., :2] * (t_land * t_land),
                -1.2,
                1.2,
            )
            urgency = torch.exp(-3.0 * t_land)
            feats.extend([t_land, land_xy, urgency])
        return torch.cat(feats, dim=-1)  # (..., 4 * num_balls)

    @staticmethod
    def _predicted_role_feats(aux_pred: torch.Tensor) -> torch.Tensor:
        """Sort onboard GRU ball predictions into permutation-invariant [air_L, air_R, held_L, held_R] slots."""
        orig_shape = aux_pred.shape[:-1]
        x = aux_pred.reshape(-1, aux_pred.shape[-1])
        n_flat = x.shape[0]
        num_balls = (x.shape[-1] - 3) // 7
        per_ball = []
        t_lands = []
        air_l_m, air_r_m, held_l_m, held_r_m = [], [], [], []
        for i in range(num_balls):
            b = x[:, 3 + 7 * i : 3 + 7 * (i + 1)]
            active = torch.clamp(b[:, 0:1], 0.0, 1.0)
            rel_pos = b[:, 1:4]
            rel_vel = b[:, 4:7] * 4.0
            dz = torch.clamp(rel_pos[:, 2:3] + 0.10, min=0.0, max=2.0)
            vz = torch.clamp(rel_vel[:, 2:3], -6.5, 6.5)
            disc = torch.clamp(vz * vz + 2.0 * 9.81 * dz, min=0.0)
            t_land = torch.clamp((vz + torch.sqrt(disc + 1e-4)) / 9.81, 0.0, 1.5)
            land_xy = torch.clamp(rel_pos[:, :2] + rel_vel[:, :2] * t_land, -1.2, 1.2)
            urgency = torch.exp(-3.0 * t_land)
            is_desc = (vz < 0.25).float()
            per_ball.append(torch.cat([active, rel_pos, b[:, 4:7], t_land, land_xy, urgency, is_desc], dim=-1))
            t_lands.append(t_land[:, 0])

            is_act = (active[:, 0] > 0.3).float()
            is_air = ((rel_pos[:, 2] > 0.03) | (rel_vel.norm(dim=-1) > 1.25)).float() * is_act
            is_held = (1.0 - is_air) * is_act
            air_l_m.append(is_air * (land_xy[:, 1] >= 0.0).float())
            air_r_m.append(is_air * (land_xy[:, 1] < 0.0).float())
            held_l_m.append(is_held * (rel_pos[:, 1] >= 0.0).float())
            held_r_m.append(is_held * (rel_pos[:, 1] < 0.0).float())

        balls = torch.stack(per_ball, dim=1)    # (N, num_balls, 12)
        tl_stack = torch.stack(t_lands, dim=1)  # (N, num_balls)

        def pick_k(mask_list: list[torch.Tensor], prefer_soonest: bool, k: int) -> torch.Tensor:
            m = torch.stack(mask_list, dim=1)
            score = m * (2.5 - tl_stack if prefer_soonest else 1.0) - (1.0 - m) * 10.0
            top_vals, top_idx = torch.topk(score, k=k, dim=1)
            chosen = torch.gather(balls, 1, top_idx.unsqueeze(-1).expand(-1, -1, 12))
            valid = (top_vals > -5.0).float().unsqueeze(-1)
            return (chosen * valid).reshape(n_flat, k * 12)

        k_air = 2 if num_balls >= 5 else 1
        out = torch.cat([
            pick_k(air_l_m, True, k_air),
            pick_k(air_r_m, True, k_air),
            pick_k(held_l_m, False, 1),
            pick_k(held_r_m, False, 1),
        ], dim=-1)
        return out.reshape(*orig_shape, out.shape[-1])

    @staticmethod
    def _rot_to_upright(vec: torch.Tensor, u_up: torch.Tensor) -> torch.Tensor:
        """Rotate vector(s) from tilted pelvis frame into gravity-vertical horizontal frame (u_up -> +z)."""
        ux, uy, uz = u_up[..., 0:1], u_up[..., 1:2], u_up[..., 2:3]
        kx, ky = uy, -ux
        denom = torch.clamp(1.0 + uz, min=1e-4)
        vx, vy, vz = vec[..., 0:1], vec[..., 1:2], vec[..., 2:3]
        cx = -ky * vz
        cy = kx * vz
        cz = kx * vy - ky * vx
        ccx = -ky * cz
        ccy = kx * cz
        ccz = kx * cy - ky * cx
        return torch.cat([vx + cx + ccx / denom, vy + cy + ccy / denom, vz + cz + ccz / denom], dim=-1)

    @staticmethod
    def _predicted_upright_slots(
        aux_pred: torch.Tensor,
        bvel_pred: torch.Tensor,
        palms_body: torch.Tensor,
        air_prob: torch.Tensor,
        tgt_r_prob: torch.Tensor,
    ) -> torch.Tensor:
        """Build strictly onboard gravity-aligned role-sorted ball + palm + velocity slots."""
        orig_shape = aux_pred.shape[:-1]
        ap = aux_pred.reshape(-1, aux_pred.shape[-1])
        bv = bvel_pred.reshape(-1, bvel_pred.shape[-1])
        pb = palms_body.reshape(-1, palms_body.shape[-1])
        air_p = air_prob.reshape(-1, air_prob.shape[-1])
        tgt_p = tgt_r_prob.reshape(-1, tgt_r_prob.shape[-1])
        n_flat = ap.shape[0]
        num_balls = (ap.shape[-1] - 3) // 7

        g_raw = torch.cat([ap[:, :2], ap[:, 2:3] - 1.0], dim=-1)
        g_body = g_raw / torch.clamp(g_raw.norm(dim=-1, keepdim=True), min=1e-4)
        u_up = -g_body

        pl = AsymmetricJugglingAC._rot_to_upright(pb[:, 0:3], u_up)
        pr = AsymmetricJugglingAC._rot_to_upright(pb[:, 3:6], u_up)
        plv = AsymmetricJugglingAC._rot_to_upright(pb[:, 6:9], u_up)
        prv = AsymmetricJugglingAC._rot_to_upright(pb[:, 9:12], u_up)
        bv_lin = AsymmetricJugglingAC._rot_to_upright(bv[:, 0:3], u_up)
        bv_ang = AsymmetricJugglingAC._rot_to_upright(bv[:, 3:6], u_up)

        per_ball, t_lands, m_al, m_ar, m_hl, m_hr = [], [], [], [], [], []
        for i in range(num_balls):
            b = ap[:, 3 + 7 * i : 3 + 7 * (i + 1)]
            active = torch.clamp(b[:, 0:1], 0.0, 1.0)
            rel_t = AsymmetricJugglingAC._rot_to_upright(b[:, 1:4], u_up)
            bvel_s = AsymmetricJugglingAC._rot_to_upright(b[:, 4:7], u_up)
            bvel = bvel_s * 4.0
            rel_l = rel_t - pl
            rel_r = rel_t - pr
            air = air_p[:, i : i + 1] * active
            tgt_r = torch.clamp(tgt_p[:, i : i + 1], 0.0, 1.0)
            rel_tgt = (1.0 - tgt_r) * rel_l + tgt_r * rel_r
            dz = torch.clamp(rel_tgt[:, 2:3], min=0.0, max=2.0)
            vz = torch.clamp(bvel[:, 2:3], -6.5, 6.5)
            disc = torch.clamp(vz * vz + 2.0 * 9.81 * dz, min=0.0)
            t_land = torch.clamp((vz + torch.sqrt(disc + 1e-4)) / 9.81, 0.0, 1.5) * air
            err_l_xy = torch.clamp(rel_l[:, :2] + bvel[:, :2] * t_land, -0.8, 0.8) * air * 3.0
            err_r_xy = torch.clamp(rel_r[:, :2] + bvel[:, :2] * t_land, -0.8, 0.8) * air * 3.0
            err_tgt_xy = (1.0 - tgt_r) * err_l_xy + tgt_r * err_r_xy
            urgency = torch.exp(-3.0 * t_land) * air
            is_desc = (vz < 0.25).float() * air
            ball_24 = torch.cat(
                [active, rel_t, bvel_s, rel_l, rel_r, air, tgt_r, err_l_xy, err_r_xy, err_tgt_xy, t_land, urgency, is_desc],
                dim=-1,
            )
            per_ball.append(ball_24)
            t_lands.append(t_land[:, 0])

            is_act = (active[:, 0] > 0.3).float()
            is_a = (air_p[:, i] > 0.5).float() * is_act
            held = is_act * (1.0 - is_a)
            dl = torch.norm(rel_l, dim=-1)
            dr = torch.norm(rel_r, dim=-1)
            m_al.append(is_a * (tgt_r[:, 0] < 0.5).float())
            m_ar.append(is_a * (tgt_r[:, 0] >= 0.5).float())
            m_hl.append(held * (dl <= dr).float())
            m_hr.append(held * (dr < dl).float())

        balls = torch.stack(per_ball, dim=1)    # (N, num_balls, 24)
        tl_stack = torch.stack(t_lands, dim=1)  # (N, num_balls)

        def pick_k(mask_list: list[torch.Tensor], prefer_soonest: bool, k: int) -> torch.Tensor:
            m = torch.stack(mask_list, dim=1)
            score = m * (2.5 - tl_stack if prefer_soonest else 1.0) - (1.0 - m) * 10.0
            top_vals, top_idx = torch.topk(score, k=k, dim=1)
            chosen = torch.gather(balls, 1, top_idx.unsqueeze(-1).expand(-1, -1, 24))
            valid = (top_vals > -5.0).float().unsqueeze(-1)
            return (chosen * valid).reshape(n_flat, k * 24)

        if num_balls >= 5:
            al = pick_k(m_al, True, 2)
            ar_slots = pick_k(m_ar, True, 2)
            hl = pick_k(m_hl, False, 1)
            hr = pick_k(m_hr, False, 1)
            slots = torch.cat([al[:, :24], ar_slots[:, :24], hl, hr, al[:, 24:], ar_slots[:, 24:]], dim=-1)
        else:
            slots = torch.cat([
                pick_k(m_al, True, 1),
                pick_k(m_ar, True, 1),
                pick_k(m_hl, False, 1),
                pick_k(m_hr, False, 1),
            ], dim=-1)
        out = torch.cat([g_body, bv_lin, bv_ang, pl, plv, pr, prv, slots], dim=-1)
        return out.reshape(*orig_shape, out.shape[-1])

    @staticmethod
    def _predicted_smooth_ball_feats(
        aux_pred: torch.Tensor,
        bvel_pred: torch.Tensor,
        palms_body: torch.Tensor,
        air_prob: torch.Tensor,
        tgt_r_prob: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build 100% smooth gravity-aligned per-ball (..., num_balls, 26) and body (..., 21) features."""
        orig_shape = aux_pred.shape[:-1]
        ap = aux_pred.reshape(-1, aux_pred.shape[-1])
        bv = bvel_pred.reshape(-1, bvel_pred.shape[-1])
        pb = palms_body.reshape(-1, palms_body.shape[-1])
        air_p = air_prob.reshape(-1, air_prob.shape[-1])
        tgt_p = tgt_r_prob.reshape(-1, tgt_r_prob.shape[-1])
        num_balls = (ap.shape[-1] - 3) // 7

        g_raw = torch.cat([ap[:, :2], ap[:, 2:3] - 1.0], dim=-1)
        g_body = g_raw / torch.clamp(g_raw.norm(dim=-1, keepdim=True), min=1e-4)
        u_up = -g_body

        pl = AsymmetricJugglingAC._rot_to_upright(pb[:, 0:3], u_up)
        pr = AsymmetricJugglingAC._rot_to_upright(pb[:, 3:6], u_up)
        plv = AsymmetricJugglingAC._rot_to_upright(pb[:, 6:9], u_up)
        prv = AsymmetricJugglingAC._rot_to_upright(pb[:, 9:12], u_up)
        bv_lin = AsymmetricJugglingAC._rot_to_upright(bv[:, 0:3], u_up)
        bv_ang = AsymmetricJugglingAC._rot_to_upright(bv[:, 3:6], u_up)

        per_ball = []
        for i in range(num_balls):
            b = ap[:, 3 + 7 * i : 3 + 7 * (i + 1)]
            active = torch.clamp(b[:, 0:1], 0.0, 1.0)
            rel_t = AsymmetricJugglingAC._rot_to_upright(b[:, 1:4], u_up)
            bvel_s = AsymmetricJugglingAC._rot_to_upright(b[:, 4:7], u_up)
            bvel = bvel_s * 4.0
            rel_l = rel_t - pl
            rel_r = rel_t - pr
            air = air_p[:, i : i + 1] * active
            tgt_r = torch.clamp(tgt_p[:, i : i + 1], 0.0, 1.0)
            rel_tgt = (1.0 - tgt_r) * rel_l + tgt_r * rel_r
            dz = torch.clamp(rel_tgt[:, 2:3], min=0.0, max=2.0)
            vz = torch.clamp(bvel[:, 2:3], -6.5, 6.5)
            disc = torch.clamp(vz * vz + 2.0 * 9.81 * dz, min=0.0)
            t_land = torch.clamp((vz + torch.sqrt(disc + 1e-4)) / 9.81, 0.0, 1.5) * air
            err_l_xy = torch.clamp(rel_l[:, :2] + bvel[:, :2] * t_land, -0.8, 0.8) * air * 3.0
            err_r_xy = torch.clamp(rel_r[:, :2] + bvel[:, :2] * t_land, -0.8, 0.8) * air * 3.0
            err_tgt_xy = (1.0 - tgt_r) * err_l_xy + tgt_r * err_r_xy
            urgency = torch.exp(-3.0 * t_land) * air
            desc_prob = torch.sigmoid(-(vz - 0.25) * 4.0) * air
            dl = torch.norm(rel_l, dim=-1, keepdim=True)
            dr = torch.norm(rel_r, dim=-1, keepdim=True)
            b26 = torch.cat(
                [active, rel_t, bvel_s, rel_l, rel_r, air, tgt_r, err_l_xy, err_r_xy, err_tgt_xy, t_land, urgency, desc_prob, dl, dr],
                dim=-1,
            )
            per_ball.append(b26)
        balls = torch.stack(per_ball, dim=1).reshape(*orig_shape, num_balls, 26)
        body21 = torch.cat([g_body, bv_lin, bv_ang, pl, plv, pr, prv], dim=-1).reshape(*orig_shape, 21)
        return balls, body21

    def decode_action(
        self,
        actor_in: torch.Tensor,
        gru_out: torch.Tensor,
        proprio: torch.Tensor | None = None,
        update_arm_rms: bool = False,
    ) -> torch.Tensor:
        """Decode bounded [-1, 1] joint actions strictly from onboard actor features."""
        if self.split_ballistic_head:
            aux_pred = self.aux_head(gru_out)
            ballistic = self._predicted_ballistic_feats(aux_pred)
            if self.predict_body_vel and self.body_vel_head is not None:
                bvel_pred = torch.clamp(self.body_vel_head(gru_out), -3.0, 3.0)
                full_in = torch.cat([actor_in, aux_pred, ballistic, bvel_pred], dim=-1)
            else:
                bvel_pred = torch.zeros((*actor_in.shape[:-1], 6), device=actor_in.device, dtype=actor_in.dtype)
                full_in = torch.cat([actor_in, aux_pred, ballistic], dim=-1)
            leg_out = torch.tanh(self.leg_head(full_in))
            if self.soft_role_attn and self.arm_soft_enc is not None and self.palm_head is not None and self.role_flag_head is not None:
                if proprio is None:
                    raise ValueError("proprio is required for soft_role_attn=True")
                p_norm = self.proprio_rms.normalize(proprio)
                palms_body = self.palm_head(p_norm)
                flag_logits = self.role_flag_head(actor_in)
                air_prob = torch.sigmoid(flag_logits[..., : self.num_balls])
                tgt_r_prob = torch.sigmoid(flag_logits[..., self.num_balls :])
                balls_26, body_21 = self._predicted_smooth_ball_feats(aux_pred, bvel_pred, palms_body, air_prob, tgt_r_prob)
                body_in = torch.cat([p_norm, body_21], dim=-1)
                arm_feat = self.arm_soft_enc(body_in, balls_26, actor_in, update_rms=update_arm_rms)
                arm_out = 1.25 * torch.tanh(self.arm_head(arm_feat) / 1.25)
            elif self.upright_role_slots and self.palm_head is not None and self.role_flag_head is not None:
                if proprio is None:
                    raise ValueError("proprio is required for upright_role_slots=True")
                p_norm = self.proprio_rms.normalize(proprio)
                palms_body = self.palm_head(p_norm)
                flag_logits = self.role_flag_head(actor_in)
                air_prob = torch.sigmoid(flag_logits[..., : self.num_balls])
                tgt_r_prob = torch.sigmoid(flag_logits[..., self.num_balls :])
                upright_slots = self._predicted_upright_slots(aux_pred, bvel_pred, palms_body, air_prob, tgt_r_prob)
                arm_raw_in = torch.cat([p_norm, upright_slots], dim=-1) if self.pure_arm_slots else torch.cat([full_in, upright_slots], dim=-1)
                if update_arm_rms and self.arm_in_rms is not None:
                    self.arm_in_rms.update(arm_raw_in.detach())
                arm_in_norm = self.arm_in_rms.normalize(arm_raw_in) if self.arm_in_rms is not None else arm_raw_in
                arm_out = 1.25 * torch.tanh(self.arm_head(arm_in_norm) / 1.25)
            else:
                arm_in = torch.cat([full_in, self._predicted_role_feats(aux_pred)], dim=-1) if self.role_sorted_arms else full_in
                arm_out = torch.tanh(self.arm_head(arm_in))
            return torch.cat([leg_out, arm_out], dim=-1)
        return torch.tanh(self.actor_head(actor_in))

    @torch.no_grad()
    def act(
        self,
        vision: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Sensor-only action selection (+ optional critic value during training)."""
        actor_in, gru_out, new_hidden = self._actor_features_step(vision, proprio, hidden)
        mean = self.decode_action(actor_in, gru_out, proprio=proprio)
        std = torch.exp(torch.clamp(self.action_log_std, -4.5, 0.2)).expand_as(mean)
        dist = Normal(mean, std)
        if deterministic:
            action = mean
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = None
        if critic_obs is not None:
            value = self.critic_net(self.critic_rms.normalize(critic_obs)).squeeze(-1)
        return action, log_prob, value, new_hidden

    def evaluate_sequence(
        self,
        vision: torch.Tensor,
        proprio: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        dones: torch.Tensor,
        init_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate PPO log_probs, entropy, privileged critic values, and aux perception predictions."""
        t_len, b_size = vision.shape[0], vision.shape[1]
        actor_in, gru_out, vis_seq = self._actor_features_seq(vision, proprio, dones, init_hidden)
        mean = self.decode_action(actor_in, gru_out, proprio=proprio)
        std = torch.exp(torch.clamp(self.action_log_std, -4.5, 0.2)).expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)  # (T, B)
        entropy = dist.entropy().sum(dim=-1)           # (T, B)

        # Privileged critic (strictly decoupled from actor weights)
        c_norm = self.critic_rms.normalize(critic_obs.reshape(t_len * b_size, -1))
        values = self.critic_net(c_norm).reshape(t_len, b_size)

        # Auxiliary perception prediction from GRU sensor latent
        aux_pred = self.aux_head(gru_out)  # (T, B, 24)
        # Pure vision-only 3D ball position prediction (vision_encoder + head kinematics ONLY!)
        vis_aux_pred = self.vis_aux_head(torch.cat([vis_seq, self._vis_aux_cond(proprio)], dim=-1))
        return log_prob, entropy, values, aux_pred, vis_aux_pred

    def _vis_aux_cond(self, proprio: torch.Tensor) -> torch.Tensor:
        """Select onboard head-chain joint angles (waist+neck for binoc, neck-only for legacy/hd)."""
        if self.vis_arch == "binoc":
            return proprio[..., [12, 13, 14, 43, 44]]
        return proprio[..., 43:45]

    @staticmethod
    def _quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Rotate world-frame vector `v` into body-local frame using MuJoCo unit quat `q=(w,x,y,z)`."""
        w = q[..., 0:1]
        u = -q[..., 1:4]
        t = 2.0 * torch.cross(u, v, dim=-1)
        return v + w * t + torch.cross(u, t, dim=-1)

    @staticmethod
    def extract_aux_targets(critic_obs: torch.Tensor, proprio_dim: int = 145) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract yaw-invariant body-local ground-truth auxiliary targets from critic_obs (training ONLY).

        Rotating ball positions/velocities into pelvis-local frame keeps pure stereo vision
        100% geometrically observable even after heavy impacts rotate/spin the robot!

        Returns:
          targets: (..., 24) -> [gravity_tilt_body (3), 3 * (active(1), rel_pos_body(3), rel_vel_body(3))]
          mask: (..., 24) -> 1.0 for active entries, 0.0 for inactive balls' pos/vel
        """
        # Layout of critic_obs after proprio (145):
        # [0:3] pelvis_pos, [3:7] pelvis_quat (w,x,y,z), [7:13] pelvis_vel
        # [13:19] com_state, [19:31] palm_state
        # [31:85] 3 * 18 ball_feats: each ball = [active(1), rel_torso(3), bvel*0.25(3), rel_l(3), rel_r(3), flags(5)]
        base = proprio_dim
        pelvis_quat = critic_obs[..., base + 3 : base + 7]
        pelvis_quat = pelvis_quat / (pelvis_quat.norm(dim=-1, keepdim=True) + 1e-8)

        # Yaw-invariant body-frame gravity tilt ([0,0,0] when upright at ANY yaw!)
        g_world = torch.zeros_like(critic_obs[..., base : base + 3])
        g_world[..., 2] = -1.0
        g_body = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, g_world)
        g_tilt = g_body.clone()
        g_tilt[..., 2] = g_tilt[..., 2] + 1.0

        parts = [g_tilt]
        masks = [torch.ones_like(g_tilt)]
        ball_base = base + 31
        num_balls = max(3, (critic_obs.shape[-1] - proprio_dim - 39) // 18)
        for i in range(num_balls):
            b = critic_obs[..., ball_base + i * 18 : ball_base + (i + 1) * 18]
            active = b[..., 0:1]
            rel_pos = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, b[..., 1:4])
            rel_vel = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, b[..., 4:7])
            parts.extend([active, rel_pos, rel_vel])
            masks.extend([torch.ones_like(active), active.expand_as(rel_pos), active.expand_as(rel_vel)])
        return torch.cat(parts, dim=-1), torch.cat(masks, dim=-1)

    @staticmethod
    def extract_body_vel_targets(critic_obs: torch.Tensor, proprio_dim: int = 145) -> torch.Tensor:
        """Extract yaw-invariant body-local [pelvis_vel(3), com_vel(3)] targets from critic_obs (training ONLY)."""
        base = proprio_dim
        pelvis_quat = critic_obs[..., base + 3 : base + 7]
        pelvis_quat = pelvis_quat / (pelvis_quat.norm(dim=-1, keepdim=True) + 1e-8)
        pel_v_body = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, critic_obs[..., base + 7 : base + 10])
        com_v_body = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, critic_obs[..., base + 16 : base + 19])
        return torch.cat([pel_v_body, com_v_body], dim=-1)

    @staticmethod
    def extract_palm_targets(critic_obs: torch.Tensor, proprio_dim: int = 145) -> torch.Tensor:
        """Extract pelvis-local [palm_l_pos(3), palm_r_pos(3), palm_l_vel(3), palm_r_vel(3)] targets (training ONLY)."""
        base = proprio_dim
        pelvis_quat = critic_obs[..., base + 3 : base + 7]
        pelvis_quat = pelvis_quat / (pelvis_quat.norm(dim=-1, keepdim=True) + 1e-8)
        palms_w = critic_obs[..., base + 19 : base + 31]  # [pl_pos(3), pl_vel(3), pr_pos(3), pr_vel(3)]
        pl_p = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, palms_w[..., 0:3])
        pr_p = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, palms_w[..., 6:9])
        pl_v = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, palms_w[..., 3:6])
        pr_v = AsymmetricJugglingAC._quat_rotate_inv(pelvis_quat, palms_w[..., 9:12])
        return torch.cat([pl_p, pr_p, pl_v, pr_v], dim=-1)

    @staticmethod
    def extract_role_flag_targets(critic_obs: torch.Tensor, proprio_dim: int = 145) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract per-ball (is_air, tgt_r, active_mask) targets from critic_obs (training ONLY)."""
        ball_base = proprio_dim + 31
        num_balls = max(3, (critic_obs.shape[-1] - proprio_dim - 39) // 18)
        acts, airs, tgts = [], [], []
        for i in range(num_balls):
            b = critic_obs[..., ball_base + i * 18 : ball_base + (i + 1) * 18]
            acts.append(b[..., 0])
            airs.append(torch.clamp(b[..., 15], 0.0, 1.0))
            tgts.append(torch.clamp(b[..., 17], 0.0, 1.0))
        return torch.stack(airs, dim=-1), torch.stack(tgts, dim=-1), torch.stack(acts, dim=-1)
