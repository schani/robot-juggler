"""100% Strictly Onboard-Sensor Stereo Perception Tracker + Role-Invariant Student (`RoleStudentAC`).

Architecture:
  1. `OnboardStereoFrontend`: Pure onboard 192x192 stereo RGB triangulation + noisy waist/neck
     encoder forward kinematics (`q_rel[[12,13,14,43,44]]`). Zero `critic_obs` access.
  2. `OnboardPerceptionTracker`: Dedicated 2-layer GRU(384) recurrent state estimator with
     gated heading-frame stereo-residual ball tracking (`p_pred = g * (p_stereo_h + delta) + (1-g) * p_gru`),
     direct prediction of all 5 ball flags (`in_l, in_r, air, apex, tgt_r`), and heading-aligned
     body/palm state estimation -> exact 340-dim canonical 6-slot `role_obs`.
  3. `RoleStudentAC`: Strictly onboard inference controller (`act(vision, proprio, hidden)`) pairing
     `OnboardPerceptionTracker` with a canonical 6-slot Markovian `RoleActor` MLP (+ privileged
     training-only `critic_net` for Asymmetric PPO fine-tuning directly on live stereo rollouts).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch.distributions import Normal

from robot_juggler.model import RunningMeanStd
from robot_juggler.train_role_teacher import _rot_yaw_inv, extract_role_obs


DEFAULT_BINOC_XML = "assets/g1_juggling_5ball_binoc192_p12_fov148.xml"
DEFAULT_IMG_SIZE = 256
DEFAULT_FOVY_DEG = 148.0
DEFAULT_IPD_M = 0.156

# Camera orientation in XML: xyaxes="0 -1 0 0.2079 0 0.9781" (-12 deg pitch)
_R_HC = torch.tensor(
    [[0.0, 0.2079, -0.9781], [-1.0, 0.0, 0.0], [0.0, 0.9781, 0.2079]],
    dtype=torch.float32,
)
_CAM_POS_HEAD = torch.tensor([0.068, 0.078, 0.140], dtype=torch.float32)
_Q_READY_5 = torch.tensor([0.0, 0.0, -0.04, 0.0, 0.06], dtype=torch.float32)
_TORSO_REL_PELVIS = torch.tensor([-0.00396, 0.0, 0.04400], dtype=torch.float32)


def _rot_z(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack(
        [
            torch.stack([c, -s, z], dim=-1),
            torch.stack([s, c, z], dim=-1),
            torch.stack([z, z, o], dim=-1),
        ],
        dim=-2,
    )


def _rot_x(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack(
        [
            torch.stack([o, z, z], dim=-1),
            torch.stack([z, c, -s], dim=-1),
            torch.stack([z, s, c], dim=-1),
        ],
        dim=-2,
    )


def _rot_y(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack(
        [
            torch.stack([c, z, s], dim=-1),
            torch.stack([z, o, z], dim=-1),
            torch.stack([-s, z, c], dim=-1),
        ],
        dim=-2,
    )


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector(s) `v` (..., 3) by unit quaternion `q` [w,x,y,z] broadcastable to `v`."""
    qw = q[..., 0:1]
    qv = q[..., 1:4]
    t = 2.0 * torch.cross(qv.expand_as(v), v, dim=-1)
    return v + qw * t + torch.cross(qv.expand_as(v), t, dim=-1)


class OnboardStereoFrontend(nn.Module):
    """100% onboard RGB stereo triangulation + noisy waist/neck encoder FK (ZERO critic_obs)."""

    def __init__(
        self,
        img_size: int = DEFAULT_IMG_SIZE,
        fovy: float = DEFAULT_FOVY_DEG,
        ipd: float = DEFAULT_IPD_M,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        self.ipd = float(ipd)
        self.f_norm = 1.0 / math.tan(math.radians(fovy * 0.5))
        coords = torch.linspace(-1.0, 1.0, self.img_size)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("pos_x", gx.reshape(1, 1, self.img_size * self.img_size))
        self.register_buffer("pos_y", gy.reshape(1, 1, self.img_size * self.img_size))
        self.register_buffer("r_hc", _R_HC.clone())
        self.register_buffer("cam_pos_h", _CAM_POS_HEAD.clone())
        self.register_buffer("q_ready_5", _Q_READY_5.clone())
        self.register_buffer("off_neck", torch.tensor([0.0039635, 0.0, 0.29], dtype=torch.float32))
        self.register_buffer("off_head", torch.tensor([0.0, 0.0, 0.02], dtype=torch.float32))

    @torch.no_grad()
    def forward(self, vision: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Return (B, 60): 6 color bands x [p_torso(3), valid(1), uL, vL, uR, vR, log_aL, log_aR]."""
        x = vision.float() * (1.0 / 255.0)
        b = x.shape[0]
        left, right = x[:, 0:3], x[:, 3:6]

        # Onboard FK from torso_link to left_eye using ONLY noisy proprio waist+neck encoders
        q5 = proprio[:, [12, 13, 14, 43, 44]] + self.q_ready_5
        r_wp = _rot_z(q5[:, 0]) @ _rot_x(q5[:, 1]) @ _rot_y(q5[:, 2])
        r_ny = r_wp @ _rot_z(q5[:, 3])
        r_head = r_ny @ _rot_y(q5[:, 4])
        p_tc = (
            (r_wp @ self.off_neck.view(1, 3, 1)).squeeze(-1)
            + (r_ny @ self.off_head.view(1, 3, 1)).squeeze(-1)
            + (r_head @ self.cam_pos_h.view(1, 3, 1)).squeeze(-1)
        )  # (B, 3)
        r_tc = r_head @ self.r_hc.unsqueeze(0)  # (B, 3, 3)

        feats_lr = []
        for img in (left, right):
            r, g, b_ch = img[:, 0], img[:, 1], img[:, 2]
            # Strictly disjoint chromaticity masks so purple medball [0.62,0.10,0.85] NEVER bleeds into blue/magenta balls!
            m0 = ((r - torch.maximum(g, b_ch)) > 0.19).float()
            m1 = ((torch.minimum(r, g) - b_ch) > 0.19).float()
            m2 = (((b_ch - torch.maximum(r, g)) > 0.14) & ((g - r) > 0.08)).float()
            m3 = ((g - torch.maximum(r, b_ch)) > 0.19).float()
            m4 = (((torch.minimum(r, b_ch) - g) > 0.16) & ((r - b_ch) > 0.02)).float()
            m5 = (((torch.minimum(r, b_ch) - g) > 0.14) & ((b_ch - r) > 0.04)).float()
            wt = torch.stack([m0, m1, m2, m3, m4, m5], dim=1).reshape(b, 6, -1)
            area = wt.sum(dim=-1)
            vis_eye = (area >= 4.0).float()
            probs = wt / (area.unsqueeze(-1) + 1e-6)
            ux = (probs * self.pos_x).sum(dim=-1) * vis_eye
            uy = (probs * self.pos_y).sum(dim=-1) * vis_eye
            feats_lr.append((ux, uy, area, vis_eye))

        (ul, vl, al, _), (ur, vr, ar, _) = feats_lr
        disp = ul - ur
        dy = vl - vr
        a_min = torch.minimum(al, ar)
        a_max = torch.maximum(al, ar) + 1e-6
        min_disp = 1.5 / (0.5 * self.img_size)
        valid = (
            (al >= 4.0)
            & (ar >= 4.0)
            & (disp > min_disp)
            & (dy.abs() < 0.045)
            & (a_min > 0.48 * a_max)
            & (ul.abs() < 0.980)
            & (ur.abs() < 0.980)
        ).float()

        # min_fwd=0.02 avoids clamping high-apex balls (which reach 0.06..0.14m in front of -12deg camera plane!),
        # and +0.004m corrects the systematic sphere front-hemisphere stereo depth bias.
        fwd = torch.clamp(self.ipd * self.f_norm / torch.clamp(disp, min=min_disp), 0.02, 2.8) + 0.004
        right_c = (ul / self.f_norm) * fwd
        up_c = (-vl / self.f_norm) * fwd
        p_cam = torch.stack([right_c, up_c, -fwd], dim=-1)  # (B, 6, 3)
        p_torso = p_tc.unsqueeze(1) + torch.einsum("bij,bkj->bki", r_tc, p_cam)
        p_torso = p_torso * valid.unsqueeze(-1)

        per_band = torch.cat(
            [
                p_torso,
                valid.unsqueeze(-1),
                ul.unsqueeze(-1),
                vl.unsqueeze(-1),
                ur.unsqueeze(-1),
                vr.unsqueeze(-1),
                (torch.log1p(al) * 0.15).unsqueeze(-1),
                (torch.log1p(ar) * 0.15).unsqueeze(-1),
            ],
            dim=-1,
        )  # (B, 6, 10)
        return per_band.reshape(b, 60)


class OnboardPerceptionTracker(nn.Module):
    """Dedicated 100%-onboard recurrent state estimator predicting SE(2)-invariant role state.

    v2 upgrades:
      - Gated heading-frame stereo-residual ball position (`p = g * (p_stereo_h + delta) + (1-g) * p_gru`)
        so off-nominal / post-medball-hit trajectories NEVER suffer training-manifold pull!
      - Direct prediction of all 5 ball flags (`in_l, in_r, air, apex, tgt_r`) -> 55D ball output.
      - Exact rotated torso-pelvis offset (`[-0.00396, 0, 0.04400]`) in `assemble_role_obs`.
      - Higher-capacity `body_head` for crisp pelvis angular velocity & root/CoM estimation.
    """

    def __init__(
        self,
        proprio_dim: int = 145,
        stereo_dim: int = 60,
        hidden_dim: int = 384,
        img_size: int = DEFAULT_IMG_SIZE,
    ) -> None:
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.stereo_dim = int(stereo_dim)
        self.hidden_dim = int(hidden_dim)
        self.img_size = int(img_size)
        self.frontend = OnboardStereoFrontend(img_size=self.img_size)
        self.in_rms = RunningMeanStd(self.proprio_dim + self.stereo_dim)

        self.enc = nn.Sequential(
            nn.Linear(self.proprio_dim + self.stereo_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            num_layers=2,
            batch_first=False,
        )

        # Body state in heading-aligned frame (31 dims):
        # p_z(1), q_local(4), pelv_v(3), pelv_w(3), com_p(3), com_v(3),
        # pl_p(3), pl_v(3), pr_p(3), pr_v(3), exp_hand_logit(1), t_event(1)
        self.body_head = nn.Sequential(
            nn.Linear(self.hidden_dim + self.proprio_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 31),
        )

        # Ball head predicts 5 balls x 15 raw values:
        # [p_gru(3), delta_stereo(3), gate_logit(1), vel_h_scaled(3), in_l, in_r, air, apex, tgt_r]
        # -> structured into 5 balls x 11 = 55 dims: [rel_t(3), vel_s(3), in_l, in_r, air, apex, tgt_r]
        self.ball_head = nn.Sequential(
            nn.Linear(self.hidden_dim + self.stereo_dim + 15 + 4, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, 75),
        )
        self.register_buffer("torso_rel_pelvis", _TORSO_REL_PELVIS.clone())

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(2, batch_size, self.hidden_dim, device=device)

    @staticmethod
    def _clean_q_local(q_raw: torch.Tensor) -> torch.Tensor:
        q = q_raw / (q_raw.norm(dim=-1, keepdim=True) + 1e-6)
        q = torch.cat([q[..., :3], torch.zeros_like(q[..., :1])], dim=-1)
        return q / (q.norm(dim=-1, keepdim=True) + 1e-6)

    def forward_seq(
        self,
        stereo_seq: torch.Tensor,
        proprio_seq: torch.Tensor,
        dones_seq: torch.Tensor,
        init_h: torch.Tensor,
        return_pgru: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Run tracker over sequence (T, B, D) -> body_out (T, B, 31), ball_out (T, B, 55), h_out."""
        t_len, b_size = stereo_seq.shape[0], stereo_seq.shape[1]
        x_in = torch.cat([proprio_seq, stereo_seq], dim=-1)
        x_norm = self.in_rms.normalize(x_in.reshape(t_len * b_size, -1))
        feat = self.enc(x_norm).reshape(t_len, b_size, self.hidden_dim)

        h = init_h * (1.0 - dones_seq[0].float()).view(1, b_size, 1)
        if t_len <= 1 or not bool(torch.any(dones_seq[1:] > 0.5).item()):
            go, h_out = self.gru(feat, h)
        else:
            outs = []
            for t in range(t_len):
                if t > 0:
                    h = h * (1.0 - dones_seq[t].float()).view(1, b_size, 1)
                o_t, h = self.gru(feat[t : t + 1], h)
                outs.append(o_t)
            go = torch.cat(outs, dim=0)
            h_out = h

        body_out = self.body_head(torch.cat([go, proprio_seq], dim=-1))  # (T, B, 31)
        q_loc = self._clean_q_local(body_out[..., 1:5])  # (T, B, 4)

        # Rotate direct onboard stereo p_torso (5 balls) into heading-aligned frame
        st_5 = stereo_seq.reshape(t_len, b_size, 6, 10)[..., :5, :]
        p_torso_5 = st_5[..., :3]  # (T, B, 5, 3)
        valid_5 = st_5[..., 3:4]   # (T, B, 5, 1)
        p_stereo_h = quat_rotate(q_loc.unsqueeze(-2), p_torso_5) * valid_5  # (T, B, 5, 3)

        ball_raw = self.ball_head(
            torch.cat([go, stereo_seq, p_stereo_h.reshape(t_len, b_size, 15), q_loc], dim=-1)
        ).reshape(t_len, b_size, 5, 15)

        p_gru = ball_raw[..., 0:3]
        delta_st = 0.12 * torch.tanh(ball_raw[..., 3:6])
        gate = torch.sigmoid(ball_raw[..., 6:7]) * valid_5
        rel_t = gate * (p_stereo_h + delta_st) + (1.0 - gate) * p_gru
        rest_8 = ball_raw[..., 7:15]  # vel_s(3), in_l, in_r, air, apex, tgt_r
        ball_out = torch.cat([rel_t, rest_8], dim=-1).reshape(t_len, b_size, 55)
        if return_pgru:
            return body_out, ball_out, h_out, p_gru.reshape(t_len, b_size, 15)
        return body_out, ball_out, h_out

    def step_to_role_obs(
        self,
        vision: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly onboard step -> exact 340-dim SE(2)-invariant role_obs."""
        stereo = self.frontend(vision, proprio)
        return self.step_stereo_to_role_obs(stereo, proprio, hidden, dones=dones)

    def step_stereo_to_role_obs(
        self,
        stereo: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b_size = proprio.shape[0]
        if dones is None:
            dones_t = torch.zeros((1, b_size), device=proprio.device)
        else:
            dones_t = dones.reshape(1, b_size)
        body_out, ball_out, new_h = self.forward_seq(
            stereo.unsqueeze(0), proprio.unsqueeze(0), dones_t, hidden
        )
        body_p = body_out.squeeze(0)
        ball_p = ball_out.squeeze(0)
        role_obs = self.assemble_role_obs(proprio, body_p, ball_p)
        return role_obs, new_h, body_p, ball_p

    def assemble_role_obs(
        self,
        proprio: torch.Tensor,
        body_p: torch.Tensor,
        ball_p: torch.Tensor,
    ) -> torch.Tensor:
        """Assemble exact 340-dim vector matching extract_role_obs(..., se2_invariant=True)."""
        b_size = proprio.shape[0]
        device = proprio.device
        p_z = body_p[:, 0:1]
        q_loc = self._clean_q_local(body_p[:, 1:5])
        p_local = torch.cat([torch.zeros_like(p_z), torch.zeros_like(p_z), p_z], dim=-1)
        body_176 = torch.cat([proprio, p_local, q_loc, body_p[:, 5:29]], dim=-1)
        exp_hand = (torch.sigmoid(body_p[:, 29:30]) > 0.5).float()
        t_event = torch.clamp(body_p[:, 30:31], 0.0, 3.0)

        # Rotate torso_rel_pelvis by waist_yaw (pelvis -> waist_yaw_link) then q_local (pelvis -> heading)
        wy = proprio[:, 12]
        cw, sw = torch.cos(wy), torch.sin(wy)
        tp0 = self.torso_rel_pelvis.to(device=device)
        tp_p = torch.stack(
            [cw * tp0[0] - sw * tp0[1], sw * tp0[0] + cw * tp0[1], torch.full_like(wy, float(tp0[2]))],
            dim=-1,
        )
        tp_rot = quat_rotate(q_loc, tp_p)

        pl_pos = body_p[:, 17:20]
        pr_pos = body_p[:, 23:26]

        per_ball, is_air_l, is_air_r, is_held_l, is_held_r, t_lands = [], [], [], [], [], []
        for i in range(5):
            bp = ball_p[:, 11 * i : 11 * (i + 1)]
            rel_t = bp[:, 0:3]
            bvel_s = bp[:, 3:6]
            bvel = bvel_s * 4.0
            rel_l = rel_t + tp_rot - pl_pos
            rel_r = rel_t + tp_rot - pr_pos

            in_l = (torch.sigmoid(bp[:, 6:7]) > 0.5).float()
            in_r = (torch.sigmoid(bp[:, 7:8]) > 0.5).float()
            air_p = (torch.sigmoid(bp[:, 8:9]) > 0.5).float()
            apex_p = (torch.sigmoid(bp[:, 9:10]) > 0.5).float()
            tgt_r = (torch.sigmoid(bp[:, 10:11]) > 0.5).float()

            active = torch.ones_like(in_l)
            flags_5 = torch.cat([in_l, in_r, air_p, apex_p, tgt_r], dim=-1)
            bf_raw = torch.cat([active, rel_t, bvel_s, rel_l, rel_r, flags_5], dim=-1)

            air = air_p[:, 0]
            tr_bin = tgt_r[:, 0]
            rel_tgt = (1.0 - tr_bin).unsqueeze(-1) * rel_l + tr_bin.unsqueeze(-1) * rel_r
            dz = rel_tgt[:, 2]
            vz = bvel[:, 2]
            disc = torch.clamp(vz * vz + 2.0 * 9.81 * torch.clamp(dz, min=0.0), min=0.0)
            t_land = torch.clamp((vz + torch.sqrt(disc + 1e-6)) / 9.81, 0.0, 1.5) * air
            err_l_xy = (
                torch.clamp(rel_l[:, :2] + bvel[:, :2] * t_land.unsqueeze(-1), -0.8, 0.8)
                * air.unsqueeze(-1)
                * 3.0
            )
            err_r_xy = (
                torch.clamp(rel_r[:, :2] + bvel[:, :2] * t_land.unsqueeze(-1), -0.8, 0.8)
                * air.unsqueeze(-1)
                * 3.0
            )
            err_tgt_xy = (1.0 - tr_bin).unsqueeze(-1) * err_l_xy + tr_bin.unsqueeze(-1) * err_r_xy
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

            held = 1.0 - air
            dl = torch.norm(rel_l, dim=-1)
            dr = torch.norm(rel_r, dim=-1)
            is_air_l.append(air * (1.0 - tr_bin))
            is_air_r.append(air * tr_bin)
            is_held_l.append(held * (dl <= dr).float())
            is_held_r.append(held * (dr < dl).float())

        balls = torch.stack(per_ball, dim=1)
        tl_stack = torch.stack(t_lands, dim=1)
        arange_b = torch.arange(b_size, device=device)

        def pick_topk(mask_list: list[torch.Tensor], prefer_soonest: bool, k: int) -> list[torch.Tensor]:
            m = torch.stack(mask_list, dim=1)
            score = m * (2.5 - tl_stack if prefer_soonest else 1.0) - (1.0 - m) * 10.0
            top_vals, top_idx = torch.topk(score, k=k, dim=1)
            return [balls[arange_b, top_idx[:, j]] * (top_vals[:, j : j + 1] > -5.0).float() for j in range(k)]

        s_al1, s_al2 = pick_topk(is_air_l, True, 2)
        s_ar1, s_ar2 = pick_topk(is_air_r, True, 2)
        s_hl = pick_topk(is_held_l, False, 1)[0]
        s_hr = pick_topk(is_held_r, False, 1)[0]
        return torch.cat([body_176, exp_hand, t_event, s_al1, s_ar1, s_hl, s_hr, s_al2, s_ar2], dim=-1)

    @staticmethod
    def extract_targets(c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract exact heading-aligned training targets from critic_obs (training ONLY)."""
        orig_shape = c.shape[:-1]
        c_flat = c.reshape(-1, c.shape[-1])
        q = c_flat[:, 148:152]
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
        qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        yaw = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        ch, sh = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        ql_w = ch * qw + sh * qz
        ql_x = ch * qx + sh * qy
        ql_y = ch * qy - sh * qx
        ql_z = torch.zeros_like(ql_w)
        q_local = torch.stack([ql_w, ql_x, ql_y, ql_z], dim=-1)

        body_tgt = torch.cat(
            [
                c_flat[:, 147:148],
                q_local,
                _rot_yaw_inv(c_flat[:, 152:155], cy, sy),
                _rot_yaw_inv(c_flat[:, 155:158], cy, sy),
                _rot_yaw_inv(c_flat[:, 158:161], cy, sy),
                _rot_yaw_inv(c_flat[:, 161:164], cy, sy),
                _rot_yaw_inv(c_flat[:, 164:167], cy, sy),
                _rot_yaw_inv(c_flat[:, 167:170], cy, sy),
                _rot_yaw_inv(c_flat[:, 170:173], cy, sy),
                _rot_yaw_inv(c_flat[:, 173:176], cy, sy),
                c_flat[:, -4:-3],
                c_flat[:, -1:],
            ],
            dim=-1,
        )

        b_parts = []
        for i in range(5):
            off = 176 + 18 * i
            rel_t = _rot_yaw_inv(c_flat[:, off + 1 : off + 4], cy, sy)
            bvel_s = _rot_yaw_inv(c_flat[:, off + 4 : off + 7], cy, sy)
            in_l = c_flat[:, off + 13 : off + 14]
            in_r = c_flat[:, off + 14 : off + 15]
            air = c_flat[:, off + 15 : off + 16]
            apex = c_flat[:, off + 16 : off + 17]
            tgt_r = torch.clamp(c_flat[:, off + 17 : off + 18], 0.0, 1.0)
            b_parts.append(torch.cat([rel_t, bvel_s, in_l, in_r, air, apex, tgt_r], dim=-1))
        ball_tgt = torch.cat(b_parts, dim=-1)
        return body_tgt.reshape(*orig_shape, 31), ball_tgt.reshape(*orig_shape, 55)


class RoleStudentAC(nn.Module):
    """100% Strictly Onboard-Sensor Student pairing `OnboardPerceptionTracker` + `RoleActor`.

    - At inference (`act`): consumes ONLY `(vision, proprio, hidden)`. Zero `critic_obs` access.
    - During Asymmetric PPO (`act_train` / `evaluate_role_batch`): trains `actor_net` on predicted
      onboard `role_obs` while training `critic_net` on privileged `extract_role_obs(critic_obs)`.
    """

    def __init__(
        self,
        proprio_dim: int = 145,
        action_dim: int = 35,
        role_dim: int = 340,
        tracker_hidden: int = 384,
        img_size: int = DEFAULT_IMG_SIZE,
    ) -> None:
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.role_dim = int(role_dim)
        self.img_size = int(img_size)
        self.tracker = OnboardPerceptionTracker(
            proprio_dim=self.proprio_dim,
            stereo_dim=60,
            hidden_dim=tracker_hidden,
            img_size=self.img_size,
        )
        self.role_rms = RunningMeanStd(self.role_dim)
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
            nn.Linear(256, self.action_dim),
        )
        self.action_log_std = nn.Parameter(torch.full((self.action_dim,), -2.9))
        # Privileged training-only critic (never invoked at inference!)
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

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.tracker.init_hidden(batch_size, device)

    def load_from_role_teacher(self, teacher_state_dict: dict[str, torch.Tensor]) -> None:
        """Warm-start `role_rms`, `actor_net`, `action_log_std`, and `critic_net` from RoleTeacherAC."""
        for prefix, submod in (
            ("role_rms.", self.role_rms),
            ("actor_net.", self.actor_net),
            ("critic_net.", self.critic_net),
        ):
            sub_sd = {k[len(prefix) :]: v for k, v in teacher_state_dict.items() if k.startswith(prefix)}
            submod.load_state_dict(sub_sd, strict=True)
        if "action_log_std" in teacher_state_dict:
            self.action_log_std.data.copy_(teacher_state_dict["action_log_std"])

    @torch.no_grad()
    def act(
        self,
        vision: torch.Tensor,
        proprio: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = True,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly onboard inference: (vision, proprio, hidden) -> (action, new_hidden, role_obs_pred)."""
        role_obs, new_h, _, _ = self.tracker.step_to_role_obs(vision, proprio, hidden, dones=dones)
        x_act = self.role_rms.normalize(role_obs)
        mean = self.actor_net(x_act)
        if deterministic:
            return mean, new_h, role_obs
        std = torch.exp(torch.clamp(self.action_log_std, -3.5, -1.2)).expand_as(mean)
        return Normal(mean, std).sample(), new_h, role_obs

    @torch.no_grad()
    def act_train(
        self,
        vision: torch.Tensor,
        proprio: torch.Tensor,
        critic_obs: torch.Tensor,
        hidden: torch.Tensor,
        deterministic: bool = False,
        dones: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Asymmetric PPO rollout step: actor sees ONLY onboard role_obs; critic sees privileged role_obs."""
        role_act, new_h, _, _ = self.tracker.step_to_role_obs(vision, proprio, hidden, dones=dones)
        role_val = extract_role_obs(critic_obs, se2_invariant=True)
        x_act = self.role_rms.normalize(role_act)
        x_val = self.role_rms.normalize(role_val)
        mean = self.actor_net(x_act)
        std = torch.exp(torch.clamp(self.action_log_std, -3.5, -1.2)).expand_as(mean)
        dist = Normal(mean, std)
        action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic_net(x_val).squeeze(-1)
        return action, log_prob, value, new_h, role_act, role_val

    def evaluate_role_batch(
        self,
        role_act: torch.Tensor,
        role_val: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fast pure-MLP PPO update step (tracker frozen -> zero vision/GRU backprop!)."""
        x_act = self.role_rms.normalize(role_act)
        x_val = self.role_rms.normalize(role_val)
        mean = self.actor_net(x_act)
        std = torch.exp(torch.clamp(self.action_log_std, -3.5, -1.2)).expand_as(mean)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        values = self.critic_net(x_val).squeeze(-1)
        return log_prob, entropy, values
