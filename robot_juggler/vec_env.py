"""Multiprocessing vectorized environment for parallel stereo-vision MuJoCo rollouts on macOS."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from robot_juggler.env import G1JugglingEnv


def _worker_loop(
    conn: Connection,
    stage: int,
    img_size: int,
    episode_seconds: float,
    render_vision: bool,
    sensor_noise: bool,
    seed: int,
    xml_path: str | None = None,
    med_ball_mass: float = 0.0,
    med_ball_interval: tuple[float, float] = (1.6, 2.5),
    active_balls: int | None = None,
    camera_stride: int = 2,
    vision_delay_steps: int = 1,
    med_mode: str = "core",
) -> None:
    env = G1JugglingEnv(
        stage=stage,
        img_size=img_size,
        episode_seconds=episode_seconds,
        render_vision=render_vision,
        camera_stride=camera_stride,
        vision_delay_steps=vision_delay_steps,
        sensor_noise=sensor_noise,
        xml_path=xml_path,
        med_ball_mass=med_ball_mass,
        med_ball_interval=med_ball_interval,
        med_mode=med_mode,
        active_balls=active_balls,
        seed=seed,
    )
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, info = env.reset(options=payload)
                conn.send((obs, info))
            elif cmd == "step":
                obs, reward, terminated, truncated, info = env.step(payload)
                done = terminated or truncated
                if done:
                    info["terminal_obs_stage"] = env.stage
                    obs, _ = env.reset()
                conn.send((obs, reward, terminated, truncated, info))
            elif cmd == "set_stage":
                env.set_stage(int(payload))
                conn.send(True)
            elif cmd == "close":
                env.close()
                conn.send(True)
                break
    except EOFError:
        env.close()


class SubprocJugglingVecEnv:
    """Parallel vectorized wrapper using macOS-safe `spawn` workers."""

    def __init__(
        self,
        num_envs: int = 8,
        stage: int = 0,
        img_size: int = 48,
        episode_seconds: float = 12.0,
        render_vision: bool = True,
        sensor_noise: bool = True,
        base_seed: int = 0,
        xml_path: str | None = None,
        med_ball_mass: float | list[float] | tuple[float, ...] = 0.0,
        med_ball_interval: tuple[float, float] = (1.6, 2.5),
        active_balls: int | None = None,
        camera_stride: int = 2,
        vision_delay_steps: int = 1,
        med_mode: str = "core",
    ) -> None:
        self.num_envs = int(num_envs)
        self.img_size = int(img_size)
        interval = (float(med_ball_interval[0]), float(med_ball_interval[1]))
        if isinstance(med_ball_mass, (list, tuple)):
            assert len(med_ball_mass) == self.num_envs, "med_ball_mass list must match num_envs"
            env_masses = [float(m) for m in med_ball_mass]
        else:
            env_masses = [float(med_ball_mass)] * self.num_envs

        ctx = mp.get_context("spawn")
        self._parents: list[Connection] = []
        self._procs: list[mp.Process] = []

        # Query spaces from a lightweight probe (no renderer needed)
        probe = G1JugglingEnv(
            stage=stage, img_size=img_size, render_vision=False, xml_path=xml_path,
            med_ball_mass=env_masses[0], med_ball_interval=interval, med_mode=med_mode, active_balls=active_balls, seed=base_seed,
        )
        self.action_dim = probe.action_dim
        self.proprio_dim = probe.proprio_dim
        self.critic_dim = probe.critic_dim
        probe.close()

        for i in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker_loop,
                args=(
                    child_conn,
                    stage,
                    img_size,
                    episode_seconds,
                    render_vision,
                    sensor_noise,
                    base_seed + i * 1009,
                    xml_path,
                    env_masses[i],
                    interval,
                    active_balls,
                    camera_stride,
                    vision_delay_steps,
                    med_mode,
                ),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self._parents.append(parent_conn)
            self._procs.append(p)

    def reset(self) -> dict[str, np.ndarray]:
        for conn in self._parents:
            conn.send(("reset", None))
        results = [conn.recv() for conn in self._parents]
        obs_list = [r[0] for r in results]
        return self._stack_obs(obs_list)

    def step(
        self, actions: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for conn, a in zip(self._parents, actions):
            conn.send(("step", a))
        results = [conn.recv() for conn in self._parents]
        obs_list = [r[0] for r in results]
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        terms = np.array([r[2] for r in results], dtype=np.bool_)
        truncs = np.array([r[3] for r in results], dtype=np.bool_)
        infos = [r[4] for r in results]
        return self._stack_obs(obs_list), rewards, terms, truncs, infos

    def set_stage(self, stage: int) -> None:
        for conn in self._parents:
            conn.send(("set_stage", int(stage)))
        for conn in self._parents:
            conn.recv()

    @staticmethod
    def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        return {
            "vision": np.stack([o["vision"] for o in obs_list], axis=0),
            "proprio": np.stack([o["proprio"] for o in obs_list], axis=0),
            "critic": np.stack([o["critic"] for o in obs_list], axis=0),
        }

    def close(self) -> None:
        for conn in self._parents:
            try:
                conn.send(("close", None))
                conn.recv()
            except Exception:
                pass
            conn.close()
        for p in self._procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
