"""Evaluate a trained strictly sensor-only Unitree G1 juggling policy (no critic inputs)."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
import torch

from robot_juggler.env import G1JugglingEnv
from robot_juggler.model import AsymmetricJugglingAC
from robot_juggler.train import select_device


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate strictly sensor-only Unitree G1 juggler")
    p.add_argument("checkpoint", type=str, help="Path to .pt checkpoint")
    p.add_argument("--stage", type=int, default=-1, help="Curriculum stage (0..3, -1 uses checkpoint stage)")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seconds", type=float, default=15.0)
    p.add_argument("--video", type=str, default="", help="Optional output MP4 path")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--stochastic", action="store_true")
    args = p.parse_args()

    device = select_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    stage = args.stage if args.stage >= 0 else int(ckpt.get("stage", 0))
    img_size = int(ckpt_args.get("img_size", 48))
    camera_stride = int(ckpt_args.get("camera_stride", 2))
    vision_delay_steps = int(ckpt_args.get("vision_delay_steps", 1))
    vis_arch = str(ckpt_args.get("vis_arch", "legacy"))
    hidden_dim = int(ckpt_args.get("hidden_dim", 256))

    env = G1JugglingEnv(
        stage=stage,
        img_size=img_size,
        episode_seconds=args.seconds,
        render_vision=True,
        camera_stride=camera_stride,
        vision_delay_steps=vision_delay_steps,
        sensor_noise=True,
        respawn_on_drop=False,
        seed=args.seed,
    )
    model = AsymmetricJugglingAC(
        img_size=img_size,
        proprio_dim=env.proprio_dim,
        critic_dim=env.critic_dim,
        action_dim=env.action_dim,
        hidden_dim=hidden_dim,
        split_ballistic_head=bool(ckpt_args.get("split_ballistic_head", False)),
        predict_body_vel=bool(ckpt_args.get("predict_body_vel", False)),
        role_sorted_arms=bool(ckpt_args.get("role_sorted_arms", False)),
        upright_role_slots=bool(ckpt_args.get("upright_role_slots", False)),
        pure_arm_slots=bool(ckpt_args.get("pure_arm_slots", False)),
        soft_role_attn=bool(ckpt_args.get("soft_role_attn", False)),
        vis_arch=vis_arch,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    frames: list[np.ndarray] = []
    returns, lengths, throws, catches, cascades = [], [], [], [], []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        hidden = model.init_hidden(1, device)
        ret = 0.0
        steps = 0
        info = {"catches": 0, "throws": 0, "cascade_catches": 0, "term_reason": "alive"}
        while True:
            vis_t = torch.from_numpy(obs["vision"]).unsqueeze(0).to(device)
            prop_t = torch.from_numpy(obs["proprio"]).unsqueeze(0).to(device)
            # Strictly sensor-only: critic_obs is NEVER passed!
            act, _, _, hidden = model.act(
                vis_t, prop_t, hidden, critic_obs=None, deterministic=not args.stochastic
            )
            obs, r, term, trunc, info = env.step(np.clip(act.squeeze(0).cpu().numpy(), -1.0, 1.0))
            ret += r
            steps += 1
            if args.video and ep == 0 and steps % 2 == 0:
                frames.append(env.render_eval_frame(width=360, height=360))
            if term or trunc:
                break
        returns.append(ret)
        lengths.append(steps)
        throws.append(info["throws"])
        catches.append(info["catches"])
        cascades.append(info["cascade_catches"])
        print(
            f"Ep {ep+1}/{args.episodes} [Stage {stage}]: "
            f"steps={steps:3d} ({steps*env.dt:4.1f}s) ret={ret:+6.1f} "
            f"throws={info['throws']} catches={info['catches']} cascade={info['cascade_catches']} "
            f"reason={info.get('term_reason')}"
        )

    env.close()
    if args.video and frames:
        out = Path(args.video)
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(out), frames, fps=25)
        print(f"Saved evaluation video to {out}")

    print(
        f"\nSUMMARY [Stage {stage}, {args.episodes} eps]: "
        f"mean_ret={np.mean(returns):+.1f}, mean_len={np.mean(lengths):.1f} ({np.mean(lengths)*0.02:.1f}s), "
        f"mean_throws={np.mean(throws):.2f}, mean_catches={np.mean(catches):.2f}, "
        f"mean_cascade={np.mean(cascades):.2f}, max_catches={np.max(catches)}"
    )


if __name__ == "__main__":
    main()
