"""Strictly non-cheating Unitree G1 stereo-vision juggling environment for Asymmetric Actor-Critic RL.

Key anti-cheating guarantees:
  - Actor observations (`obs["vision"]`, `obs["proprio"]`) contain ONLY onboard sensors:
      * Stereo RGB cameras (`left_eye`, `right_eye`) mounted on the articulated 2-DoF head
      * Own joint positions & velocities (with realistic encoder noise)
      * Built-in noisy torso & pelvis IMUs (gyro + accelerometer)
      * 8 palmar & fingertip tactile <touch> sensors
      * Previous motor command
  - Actor NEVER sees ground-truth ball positions, ball velocities, world root pose,
    hand-to-ball vectors, or simulator contact flags.
  - Critic observations (`obs["critic"]`) contain privileged simulation state for
    Asymmetric Actor-Critic training ONLY (discarded at deployment/evaluation).
  - Physics: Earth gravity (9.81 m/s^2), real Unitree G1 torque limits (`forcerange`),
    20 ms sensorimotor latency + first-order motor lag, pure MuJoCo contact friction
    (no sticky grasps, welds, or altered ball physics).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from robot_juggler.model_builder import (
    BALL_RADIUS,
    GENERATED_SCENE_PATH,
    MED_BALL_RADIUS,
    build_g1_juggling_xml,
    get_juggle_ready_joint_targets,
)


@dataclass
class BallTrackState:
    """Internal simulator state for reward/cascade tracking (Critic & Reward ONLY)."""

    active: bool = False
    in_hand: int = -1          # -1 = airborne/none, 0 = left, 1 = right
    last_hand: int = -1        # hand that last held/threw this ball
    airborne_time: float = 0.0
    dwell_time: float = 0.0
    flight_max_z: float = 0.0
    best_airborne_z: float = 0.92
    best_cross_prog: float = 0.0
    crossed_midline: bool = False
    throw_rewarded: bool = False
    valid_cascade_throw: bool = False
    pending_catch_credit: bool = False
    apex_rewarded: bool = False
    target_hand: int = -1      # expected catching hand (0=left, 1=right)


class G1JugglingEnv(gym.Env):
    """Full standing Unitree G1 humanoid juggling environment with stereo eyes."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    # Joint groups
    LEG_JOINTS = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    ]
    WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    ARM_JOINTS = [
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ]
    NECK_JOINTS = ["neck_yaw_joint", "neck_pitch_joint"]
    LEFT_HAND_JOINTS = [
        "left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
        "left_hand_middle_0_joint", "left_hand_middle_1_joint",
        "left_hand_index_0_joint", "left_hand_index_1_joint",
    ]
    RIGHT_HAND_JOINTS = [
        "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
        "right_hand_middle_0_joint", "right_hand_middle_1_joint",
        "right_hand_index_0_joint", "right_hand_index_1_joint",
    ]

    def __init__(
        self,
        stage: int = 0,
        img_size: int = 48,
        episode_seconds: float = 12.0,
        render_vision: bool = True,
        camera_stride: int = 2,  # 25 Hz stereo eyes (50 Hz proprio/control, 500 Hz physics)
        vision_delay_steps: int = 1,  # 1 = 20ms pipeline latency; 0 = synced end-of-step shutter
        sensor_noise: bool = True,
        respawn_on_drop: bool = True,  # In Stages 0-1, respawn dropped ball so robot learns full-horizon balance + many reps
        xml_path: Path | str | None = None,
        med_ball_mass: float = 0.0,    # >0 enables throwing medicine balls from 360 deg (e.g. 1.0 kg light)
        med_ball_interval: tuple[float, float] = (1.6, 2.5),
        med_mode: str = "core",        # "core" (legacy) or "diverse" (legs + core + upper + fast hurls)
        active_balls: int | None = None,  # Optional curriculum: e.g. 3 high-arc balls in 5-ball XML!
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.stage = int(stage)
        self.img_size = int(img_size)
        self.render_vision = bool(render_vision)
        self.camera_stride = max(1, int(camera_stride))
        self.vision_delay_steps = max(0, int(vision_delay_steps))
        self.sensor_noise = bool(sensor_noise)
        self.respawn_on_drop = bool(respawn_on_drop)
        self.med_ball_mass = float(med_ball_mass)
        self.med_ball_interval = (float(med_ball_interval[0]), float(med_ball_interval[1]))
        self.med_mode = str(med_mode)
        self._active_balls_arg = int(active_balls) if active_balls is not None else None
        self.frame_skip = 10  # 500 Hz physics / 10 = 50 Hz control
        self.dt = 0.002 * self.frame_skip  # 0.02 s
        self.max_steps = int(episode_seconds / self.dt)

        scene_path = Path(xml_path) if xml_path is not None else GENERATED_SCENE_PATH
        if not scene_path.exists():
            scene_path = build_g1_juggling_xml(scene_path)

        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)

        # Offscreen renderer for stereo eyes (only created if render_vision=True)
        self._eye_renderer: mujoco.Renderer | None = None
        if self.render_vision:
            self._eye_renderer = mujoco.Renderer(self.model, self.img_size, self.img_size)
        self._eval_renderer: mujoco.Renderer | None = None

        # Index robot joints, actuators, sensors, bodies, sites, geoms
        self._index_model()
        self.active_balls = self._active_balls_arg if self._active_balls_arg is not None else self.num_balls

        # Dynamically configure medicine ball mass & solid-sphere inertia when enabled
        if self._med_ball_bid != -1 and self.med_ball_mass > 0.0:
            self.model.body_mass[self._med_ball_bid] = self.med_ball_mass
            inertia_val = 0.4 * self.med_ball_mass * (MED_BALL_RADIUS ** 2)
            self.model.body_inertia[self._med_ball_bid][:] = inertia_val
            mujoco.mj_setConst(self.model, self.data)

        # Ready posture & equilibrium pelvis height
        self._ready_targets = get_juggle_ready_joint_targets()
        if self.num_balls >= 5:
            # Positive neck_pitch rotates downward in MuJoCo (+y left axis): +0.06 rad keeps hands (-72deg) & apex (+60deg) in FoV!
            self._ready_targets["neck_pitch_joint"] = 0.06
        self._ready_qpos_robot = np.array(
            [self._ready_targets[name] for name in self._robot_joint_names], dtype=np.float64
        )
        self._ready_ctrl = np.array(
            [self._ready_targets[name] for name in self._actuator_names], dtype=np.float64
        )
        self._init_pelvis_z = self._compute_flush_pelvis_z()

        # Action space: 12 leg + 3 waist + 14 arm + 2 neck + 4 hand synergies (2 per hand) = 35
        self.n_direct = len(self.LEG_JOINTS) + len(self.WAIST_JOINTS) + len(self.ARM_JOINTS) + len(self.NECK_JOINTS)
        self.action_dim = self.n_direct + 4
        self._direct_joint_names = self.LEG_JOINTS + self.WAIST_JOINTS + self.ARM_JOINTS + self.NECK_JOINTS
        self._direct_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self._direct_joint_names],
            dtype=np.int32,
        )
        self._direct_scales = np.array(
            [0.45] * len(self.LEG_JOINTS)
            + [0.35] * len(self.WAIST_JOINTS)
            + [0.95, 0.70, 0.70, 0.90, 0.70, 0.65, 0.65] * 2
            + [0.35, 0.45],
            dtype=np.float64,
        )
        self._direct_ready = np.array(
            [self._ready_targets[n] for n in self._direct_joint_names], dtype=np.float64
        )

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )

        # Proprioception dim: 45 qpos + 45 qvel + 12 IMU + 8 touch + 35 prev_action = 145
        self.proprio_dim = (
            len(self._robot_joint_names) * 2
            + 12
            + 8
            + self.action_dim
        )
        # Critic dim: 145 proprio + 13 root + 6 com + 12 palms + num_balls * 18 + 8 stage/cascade
        self.critic_dim = self.proprio_dim + 13 + 6 + 12 + self.num_balls * 18 + 8

        self.observation_space = spaces.Dict(
            {
                "vision": spaces.Box(
                    low=0, high=255, shape=(6, self.img_size, self.img_size), dtype=np.uint8
                ),
                "proprio": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(self.proprio_dim,), dtype=np.float32
                ),
                "critic": spaces.Box(
                    low=-np.inf, high=np.inf, shape=(self.critic_dim,), dtype=np.float32
                ),
            }
        )

        # Episode state
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self._delayed_ctrl = self._ready_ctrl.copy()
        self._filtered_ctrl = self._ready_ctrl.copy()
        self._prev_vision = np.zeros((6, self.img_size, self.img_size), dtype=np.uint8)
        self._ball_tracks = [BallTrackState() for _ in range(self.num_balls)]
        self._catches = 0
        self._throws = 0
        self._cascade_catches = 0
        self._expected_throw_hand = 1  # start with right hand (1), then left (0)
        self._time_since_last_event = 0.0
        self._time_since_last_throw = 1.0  # enforces >= 0.20s cascade beat stagger between alternating throws!
        self._prev_ball_hand_dist = np.zeros((self.num_balls, 2), dtype=np.float64)
        # Medicine ball perturbation state
        self._med_active = False
        self._med_flight_t = 0.0
        self._med_next_launch_t = 1.0
        self._med_hits = 0
        self._med_launches = 0
        self._med_hit_this_throw = False
        self._med_throw_impulse = 0.0
        self._med_hit_impulses: list[float] = []
        self._med_hit_dirs: list[str] = []
        self._med_curr_dir = "FRONT"
        self._med_quad_queue: list[int] = list(self._rng.permutation([0, 1, 2, 3]))
        self._med_last_hit_step = -1
        self._post_hit_timer = 0.0

    def _index_model(self) -> None:
        m = self.model
        # Robot joints (exclude freejoints: floating_base_joint and ball_*_joint)
        self._robot_joint_names: list[str] = []
        self._robot_qpos_ids: list[int] = []
        self._robot_qvel_ids: list[int] = []
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                self._robot_joint_names.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j))
                self._robot_qpos_ids.append(int(m.jnt_qposadr[j]))
                self._robot_qvel_ids.append(int(m.jnt_dofadr[j]))
        self._robot_qpos_ids_arr = np.array(self._robot_qpos_ids, dtype=np.int32)
        self._robot_qvel_ids_arr = np.array(self._robot_qvel_ids, dtype=np.int32)

        self._actuator_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(m.nu)
        ]
        self._ctrl_low = m.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = m.actuator_ctrlrange[:, 1].copy()

        # Hand actuator indices
        self._left_hand_act = {
            n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.LEFT_HAND_JOINTS
        }
        self._right_hand_act = {
            n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.RIGHT_HAND_JOINTS
        }

        # Key bodies, sites, cameras
        self._pelvis_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._torso_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self._head_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "head_link")
        self._left_palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_palm_center")
        self._right_palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_palm_center")
        self._left_foot_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._right_foot_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self._left_eye_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "left_eye")
        self._right_eye_cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "right_eye")
        self._left_leg_chain = [
            bid for bid in (
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
                for n in ("left_hip_roll_link", "left_hip_yaw_link", "left_knee_link", "left_ankle_pitch_link")
            )
            if bid != -1
        ]
        self._right_leg_chain = [
            bid for bid in (
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
                for n in ("right_hip_roll_link", "right_hip_yaw_link", "right_knee_link", "right_ankle_pitch_link")
            )
            if bid != -1
        ]

        # Balls (auto-detect 3-ball or 5-ball XML!)
        self._ball_qpos_adr = []
        self._ball_qvel_adr = []
        self._ball_geom_ids = []
        i = 0
        while True:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"ball_{i}_joint")
            if jid == -1:
                break
            self._ball_qpos_adr.append(int(m.jnt_qposadr[jid]))
            self._ball_qvel_adr.append(int(m.jnt_dofadr[jid]))
            self._ball_geom_ids.append(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"ball_{i}_geom"))
            i += 1
        self.num_balls = len(self._ball_geom_ids)

        # Optional medicine ball (backward compatible if XML predates med_ball)
        self._med_ball_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "med_ball")
        self._med_ball_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "med_ball_geom")
        med_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "med_ball_joint")
        self._med_qpos_adr = int(m.jnt_qposadr[med_jid]) if med_jid != -1 else -1
        self._med_qvel_adr = int(m.jnt_dofadr[med_jid]) if med_jid != -1 else -1
        self._cforce_buf = np.zeros(6, dtype=np.float64)
        self._const_data = mujoco.MjData(m)
        self._curr_med_mass = float(self.med_ball_mass)

        # Hand geom sets for accurate contact detection (used ONLY for reward & critic)
        self._left_hand_geoms: set[int] = set()
        self._right_hand_geoms: set[int] = set()
        self._floor_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        for g in range(m.ngeom):
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            if bname.startswith("left_hand") or bname == "left_wrist_yaw_link":
                self._left_hand_geoms.add(g)
            elif bname.startswith("right_hand") or bname == "right_wrist_yaw_link":
                self._right_hand_geoms.add(g)

        # Sensor addresses
        def _sadr(name: str) -> tuple[int, int]:
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
            return int(m.sensor_adr[sid]), int(m.sensor_dim[sid])

        self._imu_slices = [
            _sadr("imu-torso-angular-velocity"),
            _sadr("imu-torso-linear-acceleration"),
            _sadr("imu-pelvis-angular-velocity"),
            _sadr("imu-pelvis-linear-acceleration"),
        ]
        self._touch_slices = [
            _sadr(f"touch_{side}_{part}")
            for side in ("left", "right")
            for part in ("palm", "thumb", "index", "middle")
        ]

    def _compute_flush_pelvis_z(self) -> float:
        d = mujoco.MjData(self.model)
        d.qpos[2] = 0.78
        d.qpos[3] = 1.0
        d.qpos[self._robot_qpos_ids_arr] = self._ready_qpos_robot
        mujoco.mj_forward(self.model, d)
        fzs = []
        for g in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[g])
            if "ankle_roll" in bname and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                fzs.append(float(d.geom_xpos[g][2] - self.model.geom_size[g][0]))
        return float(0.78 - min(fzs) + 0.001)

    def set_stage(self, stage: int) -> None:
        self.stage = int(stage)

    def _action_to_ctrl(self, action: np.ndarray) -> np.ndarray:
        """Map 35-dim normalized policy action to 45 real G1 actuator targets."""
        a = np.clip(action, -1.0, 1.0).astype(np.float64)
        ctrl = self._ready_ctrl.copy()

        # Direct joints (legs, waist, arms, neck)
        ctrl[self._direct_act_ids] = self._direct_ready + a[: self.n_direct] * self._direct_scales

        # Hand synergies (2 per hand: grasp_curl in [-1, 1], thumb_oppose in [-1, 1])
        # curl = -1 -> wide-open thumb-back catching pocket; curl = +1 -> firm closed cradle/grasp
        l_curl, l_thumb, r_curl, r_thumb = a[self.n_direct : self.n_direct + 4]

        # Left hand: a=-1 wide flat open, a=0 open catching pocket (thumb back), a=+1 closed grip
        l_c = 0.5 * (l_curl + 1.0)  # [0, 1]
        ctrl[self._left_hand_act["left_hand_thumb_0_joint"]] = l_thumb * 0.45
        ctrl[self._left_hand_act["left_hand_thumb_1_joint"]] = -0.72 + 1.10 * (l_c ** 2)
        ctrl[self._left_hand_act["left_hand_thumb_2_joint"]] = 0.05 + 0.75 * (l_c ** 2)
        ctrl[self._left_hand_act["left_hand_middle_0_joint"]] = -(0.25 + 0.75 * l_c)
        ctrl[self._left_hand_act["left_hand_middle_1_joint"]] = -(0.35 + 0.65 * l_c)
        ctrl[self._left_hand_act["left_hand_index_0_joint"]] = -(0.25 + 0.75 * l_c)
        ctrl[self._left_hand_act["left_hand_index_1_joint"]] = -(0.35 + 0.65 * l_c)

        # Right hand: symmetric
        r_c = 0.5 * (r_curl + 1.0)  # [0, 1]
        ctrl[self._right_hand_act["right_hand_thumb_0_joint"]] = r_thumb * 0.45
        ctrl[self._right_hand_act["right_hand_thumb_1_joint"]] = 0.72 - 1.10 * (r_c ** 2)
        ctrl[self._right_hand_act["right_hand_thumb_2_joint"]] = -(0.05 + 0.75 * (r_c ** 2))
        ctrl[self._right_hand_act["right_hand_middle_0_joint"]] = 0.25 + 0.75 * r_c
        ctrl[self._right_hand_act["right_hand_middle_1_joint"]] = 0.35 + 0.65 * r_c
        ctrl[self._right_hand_act["right_hand_index_0_joint"]] = 0.25 + 0.75 * r_c
        ctrl[self._right_hand_act["right_hand_index_1_joint"]] = 0.35 + 0.65 * r_c

        return np.clip(ctrl, self._ctrl_low, self._ctrl_high)

    def _place_ball(self, idx: int, pos: np.ndarray, vel: np.ndarray | None = None) -> None:
        qa = self._ball_qpos_adr[idx]
        va = self._ball_qvel_adr[idx]
        self.data.qpos[qa : qa + 3] = pos
        self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        if vel is None:
            self.data.qvel[va : va + 6] = 0.0
        else:
            self.data.qvel[va : va + 3] = vel
            self.data.qvel[va + 3 : va + 6] = 0.0

    def _ball_pos_vel(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        qa = self._ball_qpos_adr[idx]
        va = self._ball_qvel_adr[idx]
        return self.data.qpos[qa : qa + 3].copy(), self.data.qvel[va : va + 3].copy()

    def _park_inactive_ball(self, idx: int) -> None:
        # Park behind robot well outside stereo eye FOV
        self._place_ball(idx, np.array([-3.0, -0.3 + 0.3 * idx, BALL_RADIUS]), np.zeros(3))

    def _park_med_ball(self) -> None:
        if self._med_qpos_adr == -1:
            return
        qa, va = self._med_qpos_adr, self._med_qvel_adr
        # Park far behind the third-person camera (invisible to both robot eyes and showcase camera!)
        self.data.qpos[qa : qa + 3] = [30.0, -30.0, MED_BALL_RADIUS]
        self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[va : va + 6] = 0.0
        self._med_active = False
        self._med_flight_t = 0.0

    def _launch_med_ball(self) -> None:
        """Throw a physical medicine ball from 360-deg directions (core-only or diverse legs/core/upper/fast)."""
        if self._med_qpos_adr == -1 or self.med_ball_mass <= 0.0:
            return
        pelvis = self.data.qpos[:3].copy()
        torso = self.data.xpos[self._torso_bid].copy()
        core = 0.5 * (pelvis + torso)  # Pelvis-to-chest center of mass (z ~ 0.86m)
        pelvis_vel_xy = np.clip(self.data.qvel[:2].copy(), -1.2, 1.2)

        # Stratified 4-quadrant 360-deg azimuth queue (guarantees Front + Back + Left + Right hits!)
        if not getattr(self, "_med_quad_queue", None):
            self._med_quad_queue = list(self._rng.permutation([0, 1, 2, 3]))
        quad = int(self._med_quad_queue.pop(0))
        q_names = ("FRONT", "LEFT", "BACK", "RIGHT")
        self._med_curr_dir = q_names[quad]
        # Robot facing yaw from pelvis quaternion (w, x, y, z)
        qw, qx, qy, qz = self.data.qpos[3:7]
        robot_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        if self.med_mode == "diverse" and len(self._left_leg_chain) >= 4 and len(self._right_leg_chain) >= 4:
            # Per-throw mass randomization (0.45x..1.45x base mass) -> identical i.i.d. V(s) spanning 1.26kg..4.06kg!
            if self._med_ball_bid != -1:
                throw_mass = float(np.clip(self.med_ball_mass * self._rng.uniform(0.45, 1.45), 0.8, 4.2))
                self.model.body_mass[self._med_ball_bid] = throw_mass
                self.model.body_inertia[self._med_ball_bid] = 0.4 * throw_mass * (0.11 ** 2)
                mujoco.mj_setConst(self.model, self._const_data)
                self._curr_med_mass = throw_mass
            # Pure robot-body heavy endurance distribution (zero unsolvable mid-air juggling-ball snipes!):
            # - 65% BACK, 25% LEFT/RIGHT, 10% FRONT (legs/lower hips)
            # - 72% legs, 20% core/hips, 8% upper back/shoulders
            # - 20% fast flat camera-hurl speed (0.21..0.29s), 80% Auto-Fire speed (0.32..0.42s)
            qr = float(self._rng.random())
            if qr < 0.10:
                quad = 0
            elif qr < 0.225:
                quad = 1
            elif qr < 0.35:
                quad = 3
            else:
                quad = 2
            self._med_curr_dir = q_names[quad]
            aim_leg = (quad == 0) or (float(self._rng.random()) < 0.72)
            fast_hurl = float(self._rng.random()) < 0.20
            if aim_leg:
                t_hit = float(self._rng.uniform(0.21, 0.29) if fast_hurl else self._rng.uniform(0.32, 0.40))
                use_left = (quad == 1) or (quad != 3 and float(self._rng.random()) < 0.5)
                chain = self._left_leg_chain if use_left else self._right_leg_chain
                u = float(self._rng.uniform(0.50, 2.45))
                i0 = min(len(chain) - 2, int(u))
                frac = u - i0
                leg_p = self.data.xpos[chain[i0]] * (1.0 - frac) + self.data.xpos[chain[i0 + 1]] * frac
                tgt = np.array([
                    leg_p[0] + 0.22 * pelvis_vel_xy[0] * t_hit,
                    leg_p[1] + 0.22 * pelvis_vel_xy[1] * t_hit,
                    float(np.clip(leg_p[2] + self._rng.uniform(-0.03, 0.03), 0.22, 0.62)),
                ])
                az_spread = 0.36
                dist = float(self._rng.uniform(0.95, 1.25))
                z0 = max(0.22, float(tgt[2] + self._rng.uniform(-0.03, 0.11)))
            else:
                t_hit = float(self._rng.uniform(0.21, 0.29) if fast_hurl else self._rng.uniform(0.34, 0.42))
                upper = (quad == 2) and (float(self._rng.random()) < 0.50)
                dz = float(self._rng.uniform(0.12, 0.26)) if upper else float(self._rng.uniform(-0.06, 0.08))
                aft = -0.05 if quad in (1, 3) else 0.0
                tgt = np.array([
                    core[0] + aft * math.cos(robot_yaw) + 0.28 * pelvis_vel_xy[0] * t_hit,
                    core[1] + aft * math.sin(robot_yaw) + 0.28 * pelvis_vel_xy[1] * t_hit,
                    core[2] + dz,
                ])
                az_spread = 0.42
                dist = float(self._rng.uniform(0.95, 1.25))
                z0 = max(0.25, float(tgt[2] + self._rng.uniform(-0.06, 0.14)))
            azim = robot_yaw + quad * (0.5 * math.pi) + float(self._rng.uniform(-az_spread, az_spread))
            start_pos = np.array([tgt[0] + dist * math.cos(azim), tgt[1] + dist * math.sin(azim), z0])
        else:
            t_hit = float(self._rng.uniform(0.36, 0.44))
            # Damped velocity lead (0.30x) prevents over-leading sinusoidal stepping sway off centerline!
            pred_core = core.copy()
            pred_core[0] += 0.30 * pelvis_vel_xy[0] * t_hit
            pred_core[1] += 0.30 * pelvis_vel_xy[1] * t_hit
            azim = robot_yaw + quad * (0.5 * math.pi) + float(self._rng.uniform(-0.55, 0.55))
            dist = float(self._rng.uniform(1.00, 1.25))
            z0 = float(pred_core[2] + self._rng.uniform(-0.08, 0.18))
            start_pos = np.array([pred_core[0] + dist * math.cos(azim), pred_core[1] + dist * math.sin(azim), z0])
            tgt = pred_core + np.array([0.0, 0.0, float(self._rng.uniform(-0.06, 0.08))])

        vx = (tgt[0] - start_pos[0]) / t_hit
        vy = (tgt[1] - start_pos[1]) / t_hit
        vz = (tgt[2] - start_pos[2] + 0.5 * 9.81 * t_hit * t_hit) / t_hit

        qa, va = self._med_qpos_adr, self._med_qvel_adr
        self.data.qpos[qa : qa + 3] = start_pos
        self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[va : va + 3] = [vx, vy, vz]
        self.data.qvel[va + 3 : va + 6] = self._rng.uniform(-3.0, 3.0, size=3)
        self._med_active = True
        self._med_flight_t = 0.0
        self._med_hit_this_throw = False
        self._med_throw_impulse = 0.0
        self._med_launches += 1

    def _med_ball_contact_force_norm(self) -> float:
        """Total linear contact force magnitude (N) between med_ball and robot body on this substep."""
        if self._med_ball_gid == -1 or not self._med_active:
            return 0.0
        total_f = 0.0
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == self._med_ball_gid:
                other = g2
            elif g2 == self._med_ball_gid:
                other = g1
            else:
                continue
            if other != self._floor_gid and other not in self._ball_geom_ids:
                mujoco.mj_contactForce(self.model, self.data, ci, self._cforce_buf)
                total_f += float(np.linalg.norm(self._cforce_buf[:3]))
        return total_f

    def _get_hand_contacts(self) -> list[tuple[bool, bool, bool]]:
        """Return [(touch_left, touch_right, touch_floor)] for each ball."""
        res = [[False, False, False] for _ in range(self.num_balls)]
        b_map = {gid: idx for idx, gid in enumerate(self._ball_geom_ids)}
        for ci in range(self.data.ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in b_map:
                bi, other = b_map[g1], g2
            elif g2 in b_map:
                bi, other = b_map[g2], g1
            else:
                continue
            if other in self._left_hand_geoms:
                res[bi][0] = True
            elif other in self._right_hand_geoms:
                res[bi][1] = True
            elif other == self._floor_gid:
                res[bi][2] = True
        return [(r[0], r[1], r[2]) for r in res]

    def _render_stereo_eyes(self) -> np.ndarray:
        """Render 6-channel (left RGB + right RGB) egocentric stereo view from head cameras."""
        if not self.render_vision or self._eye_renderer is None:
            return np.zeros((6, self.img_size, self.img_size), dtype=np.uint8)
        self._eye_renderer.update_scene(self.data, camera=self._left_eye_cid)
        self._eye_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self._eye_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self._eye_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
        left_rgb = self._eye_renderer.render().copy()  # (H, W, 3) uint8

        self._eye_renderer.update_scene(self.data, camera=self._right_eye_cid)
        self._eye_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self._eye_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self._eye_renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
        right_rgb = self._eye_renderer.render().copy()

        stereo = np.concatenate(
            [np.transpose(left_rgb, (2, 0, 1)), np.transpose(right_rgb, (2, 0, 1))],
            axis=0,
        )  # (6, H, W) uint8
        if self.sensor_noise:
            # Mild realistic camera sensor shot noise (+/- 3 intensity levels)
            noise = self._rng.integers(-3, 4, size=stereo.shape, dtype=np.int16)
            stereo = np.clip(stereo.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return stereo

    def _get_proprio(self) -> np.ndarray:
        """100% strictly onboard robot proprioception, IMU, and tactile sensors."""
        q_rel = self.data.qpos[self._robot_qpos_ids_arr] - self._ready_qpos_robot
        qd = self.data.qvel[self._robot_qvel_ids_arr] * 0.1

        if self.sensor_noise:
            q_rel = q_rel + self._rng.normal(0.0, 0.003, size=q_rel.shape)
            qd = qd + self._rng.normal(0.0, 0.004, size=qd.shape)

        imu_parts = [self.data.sensordata[adr : adr + dim] for adr, dim in self._imu_slices]
        imu = np.concatenate(imu_parts)
        # Scale accelerometer by 0.1 so gyro (~rad/s) and accel (~g) are O(1)
        imu[3:6] *= 0.1
        imu[9:12] *= 0.1

        touch = np.array(
            [math.log1p(max(0.0, float(self.data.sensordata[adr]))) for adr, _ in self._touch_slices],
            dtype=np.float64,
        )

        return np.concatenate([q_rel, qd, imu, touch, self._prev_action]).astype(np.float32)

    def _get_critic_obs(self, proprio: np.ndarray, contacts: list[tuple[bool, bool, bool]]) -> np.ndarray:
        """Privileged simulator state for the training Critic ONLY."""
        pelvis_pos = self.data.qpos[:3].copy()
        pelvis_quat = self.data.qpos[3:7].copy()
        pelvis_vel = self.data.qvel[:6].copy()
        root_state = np.concatenate([pelvis_pos, pelvis_quat, pelvis_vel])  # 13

        lfoot = self.data.site_xpos[self._left_foot_sid]
        rfoot = self.data.site_xpos[self._right_foot_sid]
        foot_mid = 0.5 * (lfoot + rfoot)
        com_rel = self.data.subtree_com[self._pelvis_bid] - foot_mid
        com_vel = self.data.cvel[self._pelvis_bid][3:6]
        com_state = np.concatenate([com_rel, com_vel])  # 6

        lpalm = self.data.site_xpos[self._left_palm_sid]
        rpalm = self.data.site_xpos[self._right_palm_sid]
        # Palm velocities via body cvel
        l_bid = self.model.site_bodyid[self._left_palm_sid]
        r_bid = self.model.site_bodyid[self._right_palm_sid]
        lpalm_vel = self.data.cvel[l_bid][3:6]
        rpalm_vel = self.data.cvel[r_bid][3:6]
        palm_state = np.concatenate([lpalm - pelvis_pos, lpalm_vel, rpalm - pelvis_pos, rpalm_vel])  # 12

        torso_pos = self.data.xpos[self._torso_bid]
        ball_feats = []
        for i in range(self.num_balls):
            tr = self._ball_tracks[i]
            if tr.active:
                bpos, bvel = self._ball_pos_vel(i)
                rel_torso = bpos - torso_pos
                rel_l = bpos - lpalm
                rel_r = bpos - rpalm
                tl, tr_c, _ = contacts[i]
                feat = np.concatenate([
                    [1.0],
                    rel_torso,
                    bvel * 0.25,
                    rel_l,
                    rel_r,
                    [
                        float(tl),
                        float(tr_c),
                        float(tr.in_hand == -1),
                        float(tr.apex_rewarded),
                        float(tr.target_hand),
                    ],
                ])
            else:
                feat = np.zeros(18, dtype=np.float64)
            ball_feats.append(feat)

        stage_oh = np.zeros(4, dtype=np.float64)
        stage_oh[min(self.stage, 3)] = 1.0
        cascade_info = np.array(
            [
                float(self._expected_throw_hand),
                min(self._catches / 10.0, 2.0),
                min(self._cascade_catches / 10.0, 2.0),
                min(self._time_since_last_event, 3.0),
            ],
            dtype=np.float64,
        )

        return np.concatenate(
            [proprio.astype(np.float64), root_state, com_state, palm_state, *ball_feats, stage_oh, cascade_info]
        ).astype(np.float32)

    def _init_stage_balls(self) -> None:
        """Spawn realistic balls according to the current curriculum stage."""
        lpalm = self.data.site_xpos[self._left_palm_sid].copy()
        rpalm = self.data.site_xpos[self._right_palm_sid].copy()
        self._ball_tracks = [BallTrackState() for _ in range(self.num_balls)]

        for i in range(self.num_balls):
            self._park_inactive_ball(i)

        if self.stage == 0:
            # Stage 0: Stand upright + track & catch a gently tossed incoming ball in stereo vision
            target_hand = int(self._rng.integers(0, 2))  # 0=left, 1=right
            target_palm = lpalm if target_hand == 0 else rpalm
            dx = float(self._rng.uniform(-0.02, 0.04))
            dy = float(self._rng.uniform(-0.035, 0.035))
            dz = float(self._rng.uniform(0.28, 0.42))
            start_pos = target_palm + np.array([0.02 + dx, dy, dz])
            vz = float(self._rng.uniform(0.1, 0.6))
            self._place_ball(0, start_pos, np.array([0.0, 0.0, vz]))
            self._ball_tracks[0] = BallTrackState(
                active=True,
                in_hand=-1,
                last_hand=1 - target_hand,
                airborne_time=0.05,
                flight_max_z=float(start_pos[2]),
                crossed_midline=True,
                throw_rewarded=True,
                apex_rewarded=True,
                target_hand=target_hand,
            )
            self._expected_throw_hand = target_hand

        elif self.stage == 1:
            # Stage 1: 1-ball crossing toss & catch (starts resting in L or R palm)
            start_hand = int(self._rng.integers(0, 2))
            palm = lpalm if start_hand == 0 else rpalm
            self._place_ball(0, palm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
            self._ball_tracks[0] = BallTrackState(
                active=True,
                in_hand=start_hand,
                last_hand=start_hand,
                target_hand=1 - start_hand,
            )
            self._expected_throw_hand = start_hand

        elif self.stage == 2:
            # Stage 2: 2-ball STAGGERED cascade exchange (1 in right palm, 1 in left palm)
            # Always start with right hand throwing FIRST so sensor-only policy has a consistent
            # opening beat (R throws -> ~0.25s stagger -> L throws underneath -> catch R -> catch L!)
            self._place_ball(0, rpalm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
            self._place_ball(1, lpalm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
            self._ball_tracks[0] = BallTrackState(active=True, in_hand=1, last_hand=1, target_hand=0)
            self._ball_tracks[1] = BallTrackState(active=True, in_hand=0, last_hand=0, target_hand=1)
            self._expected_throw_hand = 1
            self._time_since_last_throw = 1.0

        elif self.num_balls >= 5 and self.active_balls < 5:
            # Stage 3 (5-ball high-arc warmup: active_balls=3 or 4 in exact 5-ball 1.74m figure-8 geometry!)
            # Teaches the exact 340-dim RoleTeacherAC to whip every throw cleanly to 1.74m (vz=3.85 m/s)
            # inside-to-outside (r_in=0.085 -> r_out=0.215) with ZERO pre-spawned freebie local minimum!
            pelvis_y = float(self.data.qpos[1])
            pelvis_x = float(self.data.qpos[0])
            t_flight = float(self._rng.uniform(0.80, 0.84)) if self.respawn_on_drop else 0.82
            jit = 0.025 if self.respawn_on_drop else 0.015
            if self.active_balls == 3:
                # 3 high-arc balls ("55500" warmup): b1 in L palm, b2 in R palm, b0 airborne R->L
                # Matches active_balls=4/5 opening hand (L throws first -> expected_throw_hand = 0)!
                self._place_ball(1, lpalm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
                self._place_ball(2, rpalm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
                self._ball_tracks[1] = BallTrackState(active=True, in_hand=0, last_hand=0, target_hand=1)
                self._ball_tracks[2] = BallTrackState(active=True, in_hand=1, last_hand=1, target_hand=0)
                air_specs = [(0, 1, 0, 0.62)]  # b0 airborne R->L, 0.62s left (lands in L)
                self._expected_throw_hand = 0  # L throws b1 first!
                self._time_since_last_throw = 0.18
            else:
                # 4 high-arc balls ("55550" bridge): b3 in L, b4 in R, b0 (R->L, 0.325s), b1 (L->R, 0.510s)
                self._place_ball(4, rpalm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
                self._place_ball(3, lpalm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
                self._ball_tracks[4] = BallTrackState(active=True, in_hand=1, last_hand=1, target_hand=0)
                self._ball_tracks[3] = BallTrackState(active=True, in_hand=0, last_hand=0, target_hand=1)
                air_specs = [(0, 1, 0, 0.325), (1, 0, 1, 0.510)]
                self._expected_throw_hand = 0  # L throws b3 first!
                self._time_since_last_throw = 0.20

            for bi, f_h, t_h, t_rem in air_specs:
                p_from = lpalm if f_h == 0 else rpalm
                p_to = lpalm if t_h == 0 else rpalm
                y_start = pelvis_y + (0.085 if f_h == 0 else -0.085)
                y_end = float(p_to[1]) + (-0.01 if f_h == 0 else 0.01)
                s_p = np.array([pelvis_x + 0.30, y_start, float(p_from[2]) + 0.10], dtype=np.float64)
                e_p = np.array([float(p_to[0]), y_end, float(p_to[2]) + 0.02], dtype=np.float64)
                vx0 = (e_p[0] - s_p[0]) / t_flight + float(self._rng.uniform(-jit, jit))
                vy0 = (e_p[1] - s_p[1]) / t_flight + float(self._rng.uniform(-jit, jit))
                vz0 = (e_p[2] - s_p[2] + 0.5 * 9.81 * t_flight * t_flight) / t_flight
                t_el = t_flight - t_rem
                cur_p = s_p + np.array([vx0 * t_el, vy0 * t_el, vz0 * t_el - 0.5 * 9.81 * t_el * t_el])
                cur_v = np.array([vx0, vy0, vz0 - 9.81 * t_el])
                apex_z = float(s_p[2] + (vz0 * vz0) / (2.0 * 9.81))
                self._place_ball(bi, cur_p, cur_v)
                self._ball_tracks[bi] = BallTrackState(
                    active=True,
                    in_hand=-1,
                    last_hand=f_h,
                    airborne_time=float(t_el),
                    flight_max_z=max(float(cur_p[2]), apex_z if t_el > 0.38 else float(cur_p[2])),
                    best_airborne_z=1.78,
                    best_cross_prog=0.38,
                    crossed_midline=bool(t_el >= 0.35),
                    throw_rewarded=True,
                    valid_cascade_throw=True,
                    apex_rewarded=True,
                    target_hand=t_h,
                )

        elif self.num_balls >= 5:
            # Stage 3 (5-ball): Collision-free inside-to-outside figure-8 Siteswap-5 cascade!
            # Beat=0.185s, dwell=0.105s, T_flight=0.82s (apex ~1.74m, vz ~3.85 m/s — inside G1 25Nm arm envelope!):
            # Inside release (r_in=0.085m) -> outside catch (r_out=0.215m) guarantees horizontal separation
            # |y1 - y2| = r_out - r_in = 0.13m (~2x ball diameter) at equal height -> ZERO mid-air collisions!
            # Left-hand-first (matches Stage A high-arc 3-ball warmup for zero-shot transfer!):
            #   ball_3 in L palm (throws first at t~0.06s -> lands R at 0.880s)
            #   ball_4 in R palm (throws second at t~0.245s -> lands L at 1.065s)
            #   ball_0 airborne R->L (lands in L at t=0.325s)
            #   ball_1 airborne L->R (lands in R at t=0.510s)
            #   ball_2 airborne R->L (lands in L at t=0.695s)
            self._place_ball(4, rpalm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
            self._place_ball(3, lpalm + np.array([0.0, 0.0, 0.008]), np.zeros(3))
            self._ball_tracks[4] = BallTrackState(active=True, in_hand=1, last_hand=1, target_hand=0)
            self._ball_tracks[3] = BallTrackState(active=True, in_hand=0, last_hand=0, target_hand=1)

            pelvis_y = float(self.data.qpos[1])
            pelvis_x = float(self.data.qpos[0])
            t_flight = float(self._rng.uniform(0.76, 0.80)) if self.respawn_on_drop else 0.78
            jit = 0.025 if self.respawn_on_drop else 0.015
            air_specs = [
                (0, 1, 0, 0.300),  # ball_0: R->L, 0.300s left (lands in L)
                (1, 0, 1, 0.475),  # ball_1: L->R, 0.475s left (lands in R)
                (2, 1, 0, 0.650),  # ball_2: R->L, 0.650s left (lands in L)
            ]
            for bi, f_h, t_h, t_rem in air_specs:
                p_from = lpalm if f_h == 0 else rpalm
                p_to = lpalm if t_h == 0 else rpalm
                # Release inside (|y|=0.085m) at real G1 release height (~1.08m), catch outside (|y|~0.215m)
                y_start = pelvis_y + (0.085 if f_h == 0 else -0.085)
                y_end = float(p_to[1]) + (-0.01 if f_h == 0 else 0.01)
                s_p = np.array([pelvis_x + 0.30, y_start, float(p_from[2]) + 0.22], dtype=np.float64)
                e_p = np.array([float(p_to[0]), y_end, float(p_to[2]) + 0.02], dtype=np.float64)
                vx0 = (e_p[0] - s_p[0]) / t_flight + float(self._rng.uniform(-jit, jit))
                vy0 = (e_p[1] - s_p[1]) / t_flight + float(self._rng.uniform(-jit, jit))
                vz0 = (e_p[2] - s_p[2] + 0.5 * 9.81 * t_flight * t_flight) / t_flight
                t_el = t_flight - t_rem
                cur_p = s_p + np.array([vx0 * t_el, vy0 * t_el, vz0 * t_el - 0.5 * 9.81 * t_el * t_el])
                cur_v = np.array([vx0, vy0, vz0 - 9.81 * t_el])
                apex_z = float(s_p[2] + (vz0 * vz0) / (2.0 * 9.81))
                self._place_ball(bi, cur_p, cur_v)
                self._ball_tracks[bi] = BallTrackState(
                    active=True,
                    in_hand=-1,
                    last_hand=f_h,
                    airborne_time=float(t_el),
                    flight_max_z=max(float(cur_p[2]), apex_z if t_el > 0.35 else float(cur_p[2])),
                    best_airborne_z=1.74,
                    best_cross_prog=0.38,
                    crossed_midline=bool(t_el >= 0.32),
                    throw_rewarded=True,
                    valid_cascade_throw=True,
                    apex_rewarded=True,
                    target_hand=t_h,
                )
            self._expected_throw_hand = 0  # L throws ball_3 FIRST!
            self._time_since_last_throw = 0.20

        else:
            # Stage 3: Full 3-ball alternating cascade (canonical R->L opening matching strict eval,
            # with mild realistic opening-toss randomization for generalization across seeds).
            first_from, first_to = 1, 0
            p_from, p_to = rpalm, lpalm
            in_to_idx, in_from_idx = 1, 2

            self._place_ball(in_to_idx, p_to + np.array([0.0, 0.0, 0.008]), np.zeros(3))
            self._place_ball(in_from_idx, p_from + np.array([0.0, 0.0, 0.008]), np.zeros(3))

            y_in = 0.04
            flight_t = float(self._rng.uniform(0.54, 0.62)) if self.respawn_on_drop else 0.58
            start_p = p_from + np.array([0.0, y_in, 0.08])
            end_p = p_to + np.array([0.0, -0.25 * y_in, 0.02])
            jit = 0.055 if self.respawn_on_drop else 0.03
            vx = (end_p[0] - start_p[0]) / flight_t + float(self._rng.uniform(-jit, jit))
            vy = (end_p[1] - start_p[1]) / flight_t + float(self._rng.uniform(-jit, jit))
            vz = (end_p[2] - start_p[2] + 0.5 * 9.81 * flight_t * flight_t) / flight_t

            self._place_ball(0, start_p, np.array([vx, vy, vz]))
            self._ball_tracks[0] = BallTrackState(
                active=True, in_hand=-1, last_hand=first_from, airborne_time=0.05,
                flight_max_z=float(start_p[2]), best_airborne_z=1.34, best_cross_prog=0.38,
                throw_rewarded=True, valid_cascade_throw=True, apex_rewarded=True, target_hand=first_to,
            )
            self._ball_tracks[in_to_idx] = BallTrackState(
                active=True, in_hand=first_to, last_hand=first_to, target_hand=first_from,
            )
            self._ball_tracks[in_from_idx] = BallTrackState(
                active=True, in_hand=first_from, last_hand=first_from, target_hand=first_to,
            )
            self._expected_throw_hand = first_to
            self._time_since_last_throw = 0.05

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options and "stage" in options:
            self.stage = int(options["stage"])

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0] = 0.0
        self.data.qpos[1] = 0.0
        self.data.qpos[2] = self._init_pelvis_z
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        # Small realistic pose randomization so standing balance generalizes
        noise = self._rng.normal(0.0, 0.015, size=self._ready_qpos_robot.shape)
        self.data.qpos[self._robot_qpos_ids_arr] = self._ready_qpos_robot + noise
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self._ready_ctrl
        mujoco.mj_forward(self.model, self.data)

        self._init_stage_balls()
        self._park_med_ball()
        self._med_hits = 0
        self._med_launches = 0
        self._med_hit_this_throw = False
        self._med_throw_impulse = 0.0
        self._med_hit_impulses: list[float] = []
        self._med_hit_dirs: list[str] = []
        self._med_curr_dir = "FRONT"
        self._med_quad_queue: list[int] = list(self._rng.permutation([0, 1, 2, 3]))
        self._med_last_hit_step = -1
        self._post_hit_timer = 0.0
        self._med_next_launch_t = float(self._rng.uniform(0.75, 1.15)) if self.med_ball_mass > 0.0 else 1e9
        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._prev_action = np.zeros(self.action_dim, dtype=np.float32)
        self._delayed_ctrl = self._ready_ctrl.copy()
        self._filtered_ctrl = self._ready_ctrl.copy()
        self._catches = 0
        self._throws = 0
        self._cascade_catches = 0
        self._time_since_last_event = 0.0
        if self.stage < 3:
            self._time_since_last_throw = 1.0

        # Render initial stereo vision (held in 1-step latency buffer)
        self._prev_vision = self._render_stereo_eyes()

        contacts = self._get_hand_contacts()
        self._update_prev_distances()
        proprio = self._get_proprio()
        critic = self._get_critic_obs(proprio, contacts)
        obs = {
            "vision": self._prev_vision.copy(),
            "proprio": proprio,
            "critic": critic,
        }
        return obs, {"stage": self.stage}

    def _update_prev_distances(self) -> None:
        lpalm = self.data.site_xpos[self._left_palm_sid]
        rpalm = self.data.site_xpos[self._right_palm_sid]
        for i in range(self.num_balls):
            if self._ball_tracks[i].active:
                bpos, _ = self._ball_pos_vel(i)
                self._prev_ball_hand_dist[i, 0] = float(np.linalg.norm(bpos - lpalm))
                self._prev_ball_hand_dist[i, 1] = float(np.linalg.norm(bpos - rpalm))

    def _gaze_alignment_reward(self) -> float:
        """Small shaping bonus for aiming stereo eyes toward the active/highest airborne ball."""
        cam_pos = 0.5 * (
            self.data.cam_xpos[self._left_eye_cid] + self.data.cam_xpos[self._right_eye_cid]
        )
        # MuJoCo camera looks along local -Z (column 2 of cam_xmat negated)
        cam_mat = self.data.cam_xmat[self._left_eye_cid].reshape(3, 3)
        look_dir = -cam_mat[:, 2]

        # Focus on highest airborne ball (like human apex gaze!), or any active ball
        best_pos = None
        best_z = -1.0
        for i, tr in enumerate(self._ball_tracks):
            if not tr.active:
                continue
            bpos, _ = self._ball_pos_vel(i)
            score_z = bpos[2] + (0.5 if tr.in_hand == -1 else 0.0)
            if score_z > best_z:
                best_z = score_z
                best_pos = bpos
        if best_pos is None:
            return 0.0
        v = best_pos - cam_pos
        norm = float(np.linalg.norm(v))
        if norm < 1e-4:
            return 0.0
        cos_ang = float(np.clip(np.dot(look_dir, v / norm), -1.0, 1.0))
        return 0.40 * max(0.0, (cos_ang - 0.5) * 2.0)

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # 20 ms latency + first-order actuator low-pass filter (realistic motor dynamics)
        new_ctrl = self._action_to_ctrl(action)
        applied_target = self._delayed_ctrl
        self._delayed_ctrl = new_ctrl
        self._filtered_ctrl = 0.35 * self._filtered_ctrl + 0.65 * applied_target
        self.data.ctrl[:] = self._filtered_ctrl

        # Observe vision from BEFORE current step when vision_delay_steps >= 1
        delayed_vision = self._prev_vision.copy() if self.vision_delay_steps >= 1 else None

        # Medicine ball launcher & post-impact cleanup (only active when med_ball_mass > 0)
        if self.med_ball_mass > 0.0 and self._med_qpos_adr != -1:
            sim_t = self._step_count * self.dt
            if (not self._med_active) and sim_t >= self._med_next_launch_t:
                self._launch_med_ball()
            elif self._med_active:
                self._med_flight_t += self.dt
                park_t = min(1.05, max(0.80, self.med_ball_interval[1]))
                if self._med_flight_t >= park_t:
                    was_solid = self._med_hit_this_throw
                    self._park_med_ball()
                    # Rapid re-throw if a ball missed or only grazed (< solid impulse threshold)
                    if was_solid:
                        self._med_next_launch_t = sim_t + float(self._rng.uniform(*self.med_ball_interval))
                    else:
                        self._med_next_launch_t = sim_t + 0.40

        # Step physics 10 substeps (0.02 s) and accumulate contact events + true physical impulse (N*s)
        ever_contact = [[False, False, False] for _ in range(self.num_balls)]
        dt_sub = float(self.model.opt.timestep)
        solid_thresh = max(1.8, 2.2 * self._curr_med_mass)  # Matches web sim_env.js so 1.0kg hits trigger post-hit reward!
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            sub_c = self._get_hand_contacts()
            for i in range(self.num_balls):
                ever_contact[i][0] = ever_contact[i][0] or sub_c[i][0]
                ever_contact[i][1] = ever_contact[i][1] or sub_c[i][1]
                ever_contact[i][2] = ever_contact[i][2] or sub_c[i][2]
            if self._med_active:
                f_med = self._med_ball_contact_force_norm()
                if f_med > 0.0:
                    self._med_throw_impulse += f_med * dt_sub

        if self._med_active and self._med_throw_impulse >= solid_thresh:
            if not self._med_hit_this_throw:
                self._med_hit_this_throw = True
                self._med_hits += 1
                self._med_last_hit_step = self._step_count + 1
                self._med_hit_impulses.append(round(self._med_throw_impulse, 2))
                self._med_hit_dirs.append(self._med_curr_dir)
                self._post_hit_timer = 1.50
            elif self._med_hit_impulses:
                self._med_hit_impulses[-1] = round(self._med_throw_impulse, 2)
        elif self._post_hit_timer > 0.0:
            self._post_hit_timer = max(0.0, self._post_hit_timer - self.dt)

        contacts = [(c[0], c[1], c[2]) for c in ever_contact]
        self._step_count += 1
        self._time_since_last_event += self.dt
        self._time_since_last_throw += self.dt

        # Capture new stereo frame at camera frame rate
        if self._step_count % self.camera_stride == 0:
            self._prev_vision = self._render_stereo_eyes()

        # Compute standing balance & juggling rewards
        reward, terminated, info = self._compute_reward_and_done(action, contacts)
        truncated = self._step_count >= self.max_steps

        self._prev_action = action.copy()
        self._update_prev_distances()

        proprio = self._get_proprio()
        critic = self._get_critic_obs(proprio, contacts)
        obs = {
            "vision": delayed_vision if delayed_vision is not None else self._prev_vision.copy(),
            "proprio": proprio,
            "critic": critic,
        }
        info["catches"] = self._catches
        info["throws"] = self._throws
        info["cascade_catches"] = self._cascade_catches
        info["med_hits"] = self._med_hits
        info["med_launches"] = self._med_launches
        info["med_impulses"] = list(self._med_hit_impulses)
        info["med_dirs"] = list(self._med_hit_dirs)
        info["med_last_hit_step"] = self._med_last_hit_step
        info["stage"] = self.stage
        return obs, float(reward), terminated, truncated, info

    def _compute_reward_and_done(
        self, action: np.ndarray, contacts: list[tuple[bool, bool, bool]]
    ) -> tuple[float, bool, dict[str, Any]]:
        reward = 0.0
        terminated = False
        reason = "alive"

        # 1. Full standing balance reward (ALWAYS required — no cheating!)
        pelvis_pos = self.data.qpos[:3]
        torso_mat = self.data.xmat[self._torso_bid].reshape(3, 3)
        up_z = float(torso_mat[2, 2])
        pelvis_mat = self.data.xmat[self._pelvis_bid].reshape(3, 3)
        pelvis_up_z = float(pelvis_mat[2, 2])
        pelvis_z = float(pelvis_pos[2])
        xy_drift = float(np.linalg.norm(pelvis_pos[:2]))

        upright_rew = 0.45 * math.exp(-8.0 * (1.0 - up_z) ** 2) * math.exp(-8.0 * (1.0 - pelvis_up_z) ** 2)
        height_rew = 0.35 * math.exp(-25.0 * (pelvis_z - self._init_pelvis_z) ** 2)
        stay_rew = 0.20 * math.exp(-2.5 * xy_drift * xy_drift)

        # Anti-stalling check in Stages 1-3: uses uncheatable `_time_since_last_event`
        # (only resets on a real upward throw or valid crossing catch — immune to micro-bounce exploits!)
        stall_warn_t = 0.70 if self.stage == 1 else 0.55
        stall_term_t = 1.40 if self.stage == 1 else 1.15
        is_stalling = self.stage >= 1 and (self._time_since_last_event > stall_warn_t)
        if not is_stalling:
            # In Stages 1-3, keep balance bonus small (0.10) so holding+dropping is NET NEGATIVE,
            # while keeping strong stereo gaze reward so the eyes actively track the rising/falling balls!
            bal_scale = 1.0 if self.stage == 0 else 0.10
            reward += bal_scale * (upright_rew + height_rew + stay_rew)
            if self.med_ball_mass > 0.0 and self._post_hit_timer > 0.0:
                # Strong tall-standing, upright, linear + angular recoil-arrest shaping right after a medball impact!
                # Prevents both inverted-pendulum tipping and upper-body pitch/roll whip so all 5 balls stay in reach!
                pvel_xy2 = float(self.data.qvel[0] ** 2 + self.data.qvel[1] ** 2)
                pang_xy2 = float(self.data.qvel[3] ** 2 + self.data.qvel[4] ** 2)
                reward += 1.35 * (upright_rew + height_rew) + 1.50 * math.exp(-4.0 * pvel_xy2) + 0.65 * math.exp(-0.6 * pang_xy2)
            if self.med_ball_mass > 0.0 and pelvis_z < 0.73:
                # Smooth knee-sag warning well above the 0.54m fall threshold -> prevents gradual crouch-collapse over 100+ hits!
                reward -= 4.5 * (0.73 - pelvis_z) / 0.19
            if self.med_ball_mass > 0.0:
                # Prevent wide sumo-split accumulation (>0.45m) which causes sudden knee buckling on repeated leg sweeps!
                lf_xy = self.data.site_xpos[self._left_foot_sid][:2]
                rf_xy = self.data.site_xpos[self._right_foot_sid][:2]
                foot_sep = float(np.linalg.norm(lf_xy - rf_xy))
                if foot_sep > 0.45:
                    reward -= 1.6 * (foot_sep - 0.45)
            if self.med_ball_mass > 0.0 and up_z < 0.88:
                # Smooth torso-tilt warning well above the 0.65 fall threshold -> stops dive-for-catch tip-overs!
                reward -= 4.0 * (0.88 - up_z) / 0.23
            if self.med_ball_mass > 0.0 and self._post_hit_timer <= 0.0:
                # Calm waist + zero-drift planted stance between impacts keeps stereo eyes rock-steady!
                waist_q = self.data.qpos[self._robot_qpos_ids_arr[12:15]]
                pvel_calm2 = float(self.data.qvel[0] ** 2 + self.data.qvel[1] ** 2)
                reward += 0.18 * math.exp(-3.5 * pvel_calm2) - 0.12 * float(np.dot(waist_q, waist_q))
            reward += (1.0 if self.stage == 0 else 1.0) * self._gaze_alignment_reward()
        else:
            reward -= 0.90 * min(self._time_since_last_event - stall_warn_t, 1.5)
            if self._time_since_last_event >= stall_term_t:
                reward -= 8.0
                return reward, True, {"term_reason": "stalled", "pelvis_z": pelvis_z, "up_z": up_z}

        # Keep stereo gaze calm and centered on the front juggling plane + hand zone
        ny_q = float(self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "neck_yaw_joint")]])
        np_q = float(self.data.qpos[self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "neck_pitch_joint")]])
        np_tgt = 0.06 if self.num_balls >= 5 else 0.12
        reward -= 0.08 * (ny_q ** 2) + 0.14 * ((np_q - np_tgt) ** 2)

        # Smoothness / energy regularization (exclude neck pitch/yaw from magnitude penalty so eyes tilt freely!)
        act_rate = float(np.mean((action - self._prev_action) ** 2))
        body_act = np.concatenate([action[:29], action[31:]])
        act_mag = float(np.mean(body_act ** 2))
        reward -= 0.08 * act_rate + 0.015 * act_mag

        # Check fall termination (open infinite floor matches browser sim_env.js for 1000-catch heavy endurance!)
        max_drift = 50.0 if self.med_ball_mass > 0.0 else 0.9
        if pelvis_z < 0.54 or up_z < 0.65 or pelvis_up_z < 0.65 or xy_drift > max_drift:
            reward -= 380.0 if self.med_ball_mass > 0.0 else 10.0
            return reward, True, {"term_reason": "fell", "pelvis_z": pelvis_z, "up_z": up_z}

        # Pelvis heading frame (yaw-invariant so 360-deg side/back med-ball rotations stay 100% SE(2)-consistent!)
        pel_yaw = math.atan2(float(pelvis_mat[1, 0]), float(pelvis_mat[0, 0]))
        pel_cy, pel_sy = math.cos(pel_yaw), math.sin(pel_yaw)

        # 2. Palm orientation & juggling kinematics tracking
        lpalm = self.data.site_xpos[self._left_palm_sid]
        rpalm = self.data.site_xpos[self._right_palm_sid]
        palms = (lpalm, rpalm)
        palm_up_bonus = 0.0
        for sid, y_sign in ((self._left_palm_sid, -1.0), (self._right_palm_sid, 1.0)):
            rmat = self.data.site_xmat[sid].reshape(3, 3)
            # Local palmar normal is (0, y_sign, 0); dot with world +Z
            palm_up = float(rmat[2, 1] * y_sign)
            palm_up_bonus += 0.05 * max(0.0, palm_up)
        reward += palm_up_bonus

        # Keep left and right hands on their own sides of the midline (prevents throwing hand smacking the other hand!)
        hand_sep = float(np.linalg.norm(lpalm - rpalm))
        if hand_sep < 0.18:
            reward -= 1.5 * (0.18 - hand_sep) / 0.18

        # 3. Per-ball physics, throw, apex, catch, drop tracking
        dropped = False
        airborne_count = 0
        for i, tr in enumerate(self._ball_tracks):
            if not tr.active:
                continue
            bpos, bvel = self._ball_pos_vel(i)
            dx_w = float(bpos[0] - pelvis_pos[0])
            dy_w = float(bpos[1] - pelvis_pos[1])
            rel_x_loc = pel_cy * dx_w + pel_sy * dy_w
            rel_y_loc = -pel_sy * dx_w + pel_cy * dy_w
            vx_loc = pel_cy * float(bvel[0]) + pel_sy * float(bvel[1])
            vy_loc = -pel_sy * float(bvel[0]) + pel_cy * float(bvel[1])
            tl, tr_c, tfloor = contacts[i]
            dist_l = float(np.linalg.norm(bpos - lpalm))
            dist_r = float(np.linalg.norm(bpos - rpalm))

            # Drop check (floor hit, flew far away, or un-thrown ball plummeting past knee height!)
            # Closing the un-thrown plummeting loophole prevents dumping a held ball to free a hand
            # and farming a catch on another ball while the dropped ball takes 0.4s to reach the floor.
            unthrown_drop = (
                self.stage == 3
                and tr.in_hand == -1
                and ((not tr.valid_cascade_throw) or (not tr.throw_rewarded))
                and tr.airborne_time >= 0.18
                and bvel[2] < -0.5
                and dist_l > 0.14
                and dist_r > 0.14
            )
            if tfloor or bpos[2] < 0.12 or unthrown_drop or float(np.linalg.norm(bpos[:2] - pelvis_pos[:2])) > 1.4:
                dropped = True
                reason = f"ball_{i}_dropped"
                break

            # Determine hand occupancy from real physical contact + proximity
            in_left = tl and dist_l < 0.14
            in_right = tr_c and dist_r < 0.14
            curr_hand = 0 if (in_left and (not in_right or dist_l <= dist_r)) else (1 if in_right else -1)

            if curr_hand != -1:
                # Ball is touching a hand!
                if tr.in_hand == -1:
                    # Transition: AIRBORNE -> HAND CONTACT (potential CATCH!)
                    min_air_t = 0.32 if (self.num_balls >= 5 and self.active_balls < 5) else (0.30 if self.num_balls >= 5 else 0.22)
                    min_max_z = 1.48 if (self.num_balls >= 5 and self.active_balls < 5) else (1.42 if self.num_balls >= 5 else 1.10)
                    valid_flight = (
                        (self.stage == 0 and tr.airborne_time >= 0.12)
                        or (
                            self.stage >= 1
                            and tr.valid_cascade_throw
                            and tr.airborne_time >= min_air_t
                            and tr.flight_max_z >= min_max_z
                            and curr_hand != tr.last_hand
                        )
                    )
                    if valid_flight:
                        if self.stage >= 1:
                            # Soft cushion bonus on initial impact; FULL +45 catch credit awarded ONLY
                            # after >= 0.12s controlled cradle (prevents fingertip slap/bounce-off exploits!)
                            soft_bonus = 8.0 * math.exp(-0.5 * float(np.linalg.norm(bvel)))
                            reward += soft_bonus
                            tr.pending_catch_credit = True
                            self._time_since_last_event = 0.0
                        else:
                            reward += 3.0 * math.exp(-0.4 * float(np.linalg.norm(bvel)))
                        tr.target_hand = 1 - curr_hand
                    else:
                        tr.pending_catch_credit = False

                    tr.in_hand = curr_hand
                    tr.last_hand = curr_hand
                    tr.airborne_time = 0.0
                    tr.dwell_time = 0.0
                    tr.flight_max_z = float(bpos[2])
                    tr.best_airborne_z = max(0.92, float(bpos[2]) + 0.02)
                    tr.best_cross_prog = 0.0
                    tr.crossed_midline = False
                    tr.throw_rewarded = False
                    tr.valid_cascade_throw = False
                    tr.apex_rewarded = False
                else:
                    # Continuing to hold ball in hand
                    prev_dwell = tr.dwell_time
                    tr.dwell_time += self.dt
                    if self.stage == 0:
                        # Stage 0: reward calmly holding the caught ball & staying balanced
                        reward += 1.20 * math.exp(-1.5 * float(np.linalg.norm(bvel)))
                        # Award full Stage-0 catch once ball is held steadily for 0.30s (prevents bounce-off exploit!)
                        if prev_dwell < 0.30 <= tr.dwell_time:
                            self._catches += 1
                            reward += 12.0
                        # After 0.9s of clean holding in Stage 0, launch a fresh ball to opposite hand!
                        if tr.dwell_time >= 0.90:
                            self._respawn_stage0_ball()
                    else:
                        # Reward absorbing & cradling a caught ball cleanly with a FLAT UPWARD palm until controlled catch!
                        catch_dwell = 0.05 if self.num_balls >= 5 else 0.12
                        sid_c, y_sgn_c = (self._left_palm_sid, -1.0) if curr_hand == 0 else (self._right_palm_sid, 1.0)
                        palm_bid_c = self.model.site_bodyid[sid_c]
                        palm_vel_c = self.data.cvel[palm_bid_c][3:6]
                        rel_slip_v = float(np.linalg.norm(bvel - palm_vel_c))
                        curr_palm_d = dist_l if curr_hand == 0 else dist_r
                        if tr.pending_catch_credit:
                            p_up_c = max(0.0, float(self.data.site_xmat[sid_c].reshape(3, 3)[2, 1] * y_sgn_c))
                            cradle_w = 7.5 if (self.med_ball_mass > 0.0 and self._post_hit_timer > 0.0) else 3.5
                            # Use relative ball-to-palm slip velocity + palm centering so balls stay locked in hand even during 0.6m/s recoil!
                            reward += cradle_w * (0.25 + 0.75 * p_up_c) * math.exp(-1.8 * rel_slip_v) * math.exp(-18.0 * curr_palm_d)
                            if prev_dwell < catch_dwell <= tr.dwell_time:
                                tr.pending_catch_credit = False
                                self._catches += 1
                                self._cascade_catches += 1
                                self._time_since_last_event = 0.0
                                # Progressive cascade streak bonus: makes sustained multi-catch juggling dominate returns!
                                streak_bonus = 60.0 + 25.0 * min(self._cascade_catches - 1, 12)
                                if self.med_ball_mass > 0.0 and self._post_hit_timer > 0.0:
                                    # Extra recovery bonus for catching cleanly right after absorbing a heavy med-ball slam!
                                    streak_bonus += 200.0
                                reward += streak_bonus
                        # Stages 1-3: ONLY reward throwing motion on the active hand AFTER stagger!
                        turn_stagger = 0.10 if self.active_balls >= 5 else 0.14
                        prompt_t = 0.17 if self.active_balls >= 5 else (0.32 if self.num_balls >= 5 else 0.24)
                        vz_cap = 4.3 if self.num_balls >= 5 else 3.0
                        is_my_turn = (curr_hand == self._expected_throw_hand) and (
                            self.stage == 1 or self._time_since_last_throw >= turn_stagger
                        )
                        if is_my_turn:
                            if bvel[2] > 0.35:
                                target_y_sign = -1.0 if curr_hand == 0 else 1.0  # L->R (-Y), R->L (+Y)
                                toward_other = float(bvel[1] * target_y_sign)
                                boost = 1.6 if (self.stage == 3 and not tr.pending_catch_credit) else 1.0
                                if self.med_ball_mass > 0.0 and self._post_hit_timer > 0.0:
                                    # Drive firmly through upward throw follow-through during recoil (prevents +0.66m/s weak duds!)
                                    boost *= 1.65
                                reward += boost * (0.50 * min(bvel[2], vz_cap) + 0.40 * max(0.0, min(toward_other, 1.5)))
                            elif self.stage == 3 and (not tr.pending_catch_credit) and self._time_since_last_throw > prompt_t:
                                # Prompt the active hand to release on-beat instead of holding until the other hand throws!
                                reward -= 1.50 * min(self._time_since_last_throw - prompt_t, 0.50)
                        else:
                            # Waiting hand: reward holding locked to the moving palm (anti-slip during impact recoil!)
                            hold_w = 1.20 if (self.med_ball_mass > 0.0 and self._post_hit_timer > 0.0) else 0.25
                            reward += hold_w * math.exp(-3.0 * rel_slip_v) * math.exp(-16.0 * curr_palm_d)
            else:
                # Tolerate 1-2 step tiny elastic impact micro-bounces inside the catching pocket
                # (dist < 0.11m, upward vel < 0.65m/s while still settling a catch) without wiping
                # pending_catch_credit or firing a false out_of_turn_throw! Still requires real 0.12s contact!
                if tr.in_hand != -1:
                    dist_from = dist_l if tr.in_hand == 0 else dist_r
                    if dist_from < 0.11 and bvel[2] < 0.65 and tr.dwell_time < 0.12:
                        continue

                # Ball is AIRBORNE!
                airborne_count += 1
                if tr.in_hand != -1:
                    # Transition: HAND -> AIRBORNE (potential THROW!)
                    from_hand = tr.in_hand
                    tr.in_hand = -1
                    tr.last_hand = from_hand
                    tr.target_hand = 1 - from_hand
                    tr.airborne_time = self.dt
                    tr.flight_max_z = float(bpos[2])
                    tr.best_airborne_z = max(0.92, float(bpos[2]))
                    tr.best_cross_prog = 0.0
                    tr.crossed_midline = False
                    tr.apex_rewarded = False

                    # STRICT CASCADE ALTERNATION & STAGGER CHECK (zero simultaneous throws!):
                    # Hard simultaneous/wrong-hand ban: wrong hand OR < 0.08s after last throw is NEVER allowed.
                    # If it is the correct alternating hand at 0.08..0.14s (e.g. after a soft lingering previous release),
                    # allow the turn to advance with reduced timing reward rather than killing a valid Beat 5+!
                    same_expected = (self.stage == 1) or (from_hand == self._expected_throw_hand)
                    min_stagger = 0.08 if self.stage == 3 else 0.14
                    in_turn = (self.stage == 1) or (same_expected and self._time_since_last_throw >= min_stagger)
                    tr.valid_cascade_throw = bool(in_turn)

                    target_y_sign = -1.0 if from_hand == 0 else 1.0
                    if self.stage >= 1 and bvel[2] > 0.7 and not tr.throw_rewarded:
                        if in_turn:
                            cross_vel = float(vy_loc * target_y_sign)
                            vz_tgt = 3.45 if self.num_balls >= 5 else 2.55
                            vy_tgt = 0.39 if self.num_balls >= 5 else 0.65
                            beat_tgt = 0.175 if self.active_balls >= 5 else (0.30 if self.num_balls >= 5 else 0.26)
                            min_beat_ok = 0.09 if self.active_balls >= 5 else 0.14
                            vz_score = math.exp(-(0.90 if self.num_balls >= 5 else 0.55) * (bvel[2] - vz_tgt) ** 2)
                            vy_score = math.exp(-2.5 * (cross_vel - vy_tgt) ** 2)
                            vx_score = math.exp(-3.0 * (vx_loc ** 2))
                            # Extra timing bonus peaking right at ideal cascade beat!
                            if self.stage == 1 or self._throws == 0:
                                beat_bonus = 1.0
                            elif self._time_since_last_throw < min_beat_ok:
                                beat_bonus = 0.20
                            else:
                                beat_bonus = 0.4 + 0.6 * math.exp(-18.0 * (self._time_since_last_throw - beat_tgt) ** 2)
                            # Ballistic landing-accuracy bonus in robot heading frame (SE(2)-consistent after side/back hits!)
                            t_flight = max(0.15, (bvel[2] + math.sqrt(max(0.0, bvel[2] ** 2 + 2.0 * 9.81 * max(0.0, bpos[2] - 0.86)))) / 9.81)
                            pred_x_loc = float(rel_x_loc + vx_loc * t_flight)
                            pred_y_loc = float(rel_y_loc + vy_loc * t_flight)
                            tgt_x_loc = 0.30
                            tgt_y_loc = 0.21 if tr.target_hand == 0 else -0.21
                            land_err2 = (pred_x_loc - tgt_x_loc) ** 2 + (pred_y_loc - tgt_y_loc) ** 2
                            aim_score = math.exp(-28.0 * land_err2)
                            # True infinity-loop cascade shaping: favor inside throws (|y|<0.11m for 5-ball, <0.14m for 3-ball)
                            # so every throw goes cleanly UNDERNEATH the incoming ball with ZERO mid-air collisions!
                            release_abs_y = abs(rel_y_loc)
                            if self.num_balls >= 5:
                                inside_score = math.exp(-25.0 * max(0.0, release_abs_y - 0.11) ** 2)
                            else:
                                inside_score = math.exp(-12.0 * max(0.0, release_abs_y - 0.14) ** 2)
                            throw_base = 22.0 if self._throws >= 3 else 18.0
                            reward += throw_base * vz_score * (0.20 + 0.80 * aim_score) * (0.4 + 0.6 * vy_score) * vx_score * beat_bonus * (0.7 + 0.3 * inside_score)
                            # Penalize throws aimed way outside the catching zone (e.g. Blue flying out to y=+0.55m!)
                            pred_abs_y = abs(pred_y_loc)
                            if pred_abs_y > 0.26:
                                reward -= 14.0 * min(pred_abs_y - 0.26, 0.50)
                            tr.throw_rewarded = True
                            self._throws += 1
                            self._time_since_last_event = 0.0
                            self._time_since_last_throw = 0.0
                            self._expected_throw_hand = 1 - from_hand
                        else:
                            # Penalize simultaneous or out-of-turn throws! Never reward throwing out of turn!
                            tr.throw_rewarded = True
                            if self.stage == 3 and (self._throws < 2 or self._time_since_last_throw < 0.06):
                                reward -= 18.0
                                return reward, True, {
                                    "term_reason": "out_of_turn_throw",
                                    "pelvis_z": pelvis_z,
                                    "up_z": up_z,
                                    "airborne": airborne_count,
                                }
                            else:
                                # Mid-cascade recovery (thr >= 2, not simultaneous): penalize without killing episode
                                # and resync expected hand so the juggler can recover into Catch 4, 5, 6+!
                                reward -= 10.0
                                self._time_since_last_throw = 0.0
                                self._expected_throw_hand = 1 - from_hand
                else:
                    tr.airborne_time += self.dt
                    tr.flight_max_z = max(tr.flight_max_z, float(bpos[2]))
                    # Catch slow-lift out-of-turn tosses during Stage 3 opening (thr < 2)
                    if self.stage == 3 and not tr.valid_cascade_throw and bpos[2] > 1.02:
                        if self._throws < 2:
                            reward -= 18.0
                            return reward, True, {
                                "term_reason": "out_of_turn_throw",
                                "pelvis_z": pelvis_z,
                                "up_z": up_z,
                                "airborne": airborne_count,
                            }
                        elif not tr.throw_rewarded:
                            reward -= 8.0
                            tr.throw_rewarded = True

                # Smooth airborne height & crossing shaping ONLY for valid staggered cascade throws!
                if self.stage >= 1 and tr.valid_cascade_throw and tr.airborne_time >= 0.04:
                    # Penalize lateral overshoot, frontal plane x-drift, and height overshoot.
                    # Under heavy medicine-ball impacts, allow higher arcs (extra hang-time to step & recover!)
                    # and pause lateral/frontal shaping during the immediate 1.0s post-hit recovery window.
                    in_recovery = (self.med_ball_mass > 0.0) and (self._post_hit_timer > 0.50)
                    rel_y_now = rel_y_loc
                    if (not in_recovery) and abs(rel_y_now) > 0.23:
                        reward -= 1.60 * (abs(rel_y_now) - 0.23)
                    elif in_recovery and abs(rel_y_now) > 0.30:
                        reward -= 0.80 * (abs(rel_y_now) - 0.30)
                    dx_plane = abs(rel_x_loc - 0.30)
                    if (not in_recovery) and dx_plane > 0.08:
                        reward -= 2.20 * (dx_plane - 0.08)
                    elif in_recovery and dx_plane > 0.16:
                        reward -= 1.10 * (dx_plane - 0.16)
                    max_pen_z = 2.05 if self.num_balls >= 5 else (1.60 if self.med_ball_mass > 0.0 else 1.38)
                    if bpos[2] > max_pen_z:
                        reward -= 3.50 * (float(bpos[2]) - max_pen_z)

                    # Cap symmetric cascade height reward (1.74m for 5-ball siteswap-5, 1.50m med-ball, 1.34m 3-ball)
                    cap_z_lim = 1.74 if self.num_balls >= 5 else (1.50 if self.med_ball_mass > 0.0 else 1.34)
                    capped_z = min(float(bpos[2]), cap_z_lim)
                    if capped_z > tr.best_airborne_z:
                        dz_gain = capped_z - tr.best_airborne_z
                        # Tight frontal-plane gate: keeps throws cleanly over palms (x ~ 0.30m in robot heading frame!)
                        aim_gate = math.exp(-35.0 * (rel_x_loc - 0.30) ** 2)
                        dz_w = 65.0 if self._throws >= 3 else 42.0
                        reward += dz_w * dz_gain * aim_gate
                        tr.best_airborne_z = capped_z
                        if capped_z >= 1.05 and not tr.throw_rewarded:
                            tr.throw_rewarded = True
                            self._throws += 1
                            self._time_since_last_event = 0.0
                            self._time_since_last_throw = 0.0
                            self._expected_throw_hand = 1 - tr.last_hand if tr.last_hand in (0, 1) else 0
                    if bpos[2] > 0.92 and tr.last_hand in (0, 1):
                        prog = (0.20 - rel_y_now) if tr.last_hand == 0 else (rel_y_now + 0.20)
                        prog = float(np.clip(prog, 0.0, 0.38))
                        if prog > tr.best_cross_prog:
                            cross_w = 36.0 if self._throws >= 3 else 24.0
                            reward += cross_w * (prog - tr.best_cross_prog)
                            tr.best_cross_prog = prog

                # Midline crossing check (relative to pelvis heading y)
                rel_y = rel_y_loc
                if (tr.last_hand == 1 and rel_y > 0.02) or (tr.last_hand == 0 and rel_y < -0.02):
                    tr.crossed_midline = True

                # Apex height milestone bonus (ONLY for valid staggered crossing flights!)
                apex_min = 1.54 if (self.num_balls >= 5 and self.active_balls < 5) else (1.42 if self.num_balls >= 5 else 1.12)
                apex_max = 2.15 if self.num_balls >= 5 else 1.75
                apex_tgt = 1.68 if self.num_balls >= 5 else 1.32
                if (
                    self.stage >= 1
                    and tr.valid_cascade_throw
                    and not tr.apex_rewarded
                    and tr.flight_max_z >= apex_min
                    and tr.flight_max_z <= apex_max
                    and tr.crossed_midline
                ):
                    tr.apex_rewarded = True
                    apex_base = 45.0 if self.num_balls >= 5 else (20.0 if self._throws >= 3 else 12.0)
                    reward += apex_base * math.exp(-3.5 * (tr.flight_max_z - apex_tgt) ** 2)

                # Predictive ballistic landing-point interception shaping (reward-only; Actor still uses ONLY stereo eyes!):
                # Compute where a crossing/descending ball will cross the palm catching plane (z=0.86m) so the
                # receiving hand moves IMMEDIATELY to the true landing spot instead of chasing behind apex!
                th = tr.target_hand if tr.target_hand in (0, 1) else (0 if rel_y >= 0 else 1)
                if self.stage == 0 or (tr.valid_cascade_throw and tr.airborne_time >= 0.16):
                    target_palm = palms[th]
                    catch_z = 0.86
                    # Ballistic time until ball descends to catch_z
                    dz_above = float(bpos[2] - catch_z)
                    disc = float(bvel[2] ** 2 + 2.0 * 9.81 * max(0.0, dz_above))
                    t_land = float((bvel[2] + math.sqrt(max(0.0, disc))) / 9.81) if dz_above > 0.0 else 0.0
                    # Only activate in the final ~0.48s (5-ball) / 0.42s (3-ball) before landing while ball is still catchable
                    t_land_win = 0.48 if self.num_balls >= 5 else 0.42
                    if 0.0 <= t_land <= t_land_win and bpos[2] >= 0.72 and (bvel[2] < 0.8 or self.stage == 0):
                        lx_loc = float(np.clip(rel_x_loc + vx_loc * t_land, 0.16, 0.46))
                        ly_loc = float(np.clip(rel_y_loc + vy_loc * t_land, -0.34, 0.34))
                        land_x = float(pelvis_pos[0] + pel_cy * lx_loc - pel_sy * ly_loc)
                        land_y = float(pelvis_pos[1] + pel_sy * lx_loc + pel_cy * ly_loc)
                        # Smoothly blend from predicted landing spot to live ball pos in the final 10cm
                        target_pt = np.array([land_x, land_y, catch_z], dtype=np.float64) if bpos[2] > 0.96 else bpos
                        d_land = float(np.linalg.norm(target_pt - target_palm))
                        xy_land = float(np.linalg.norm(target_pt[:2] - target_palm[:2]))
                        # Gate catch shaping by palm-up orientation so the receiving hand stays FLAT UPWARD (no side-roll drops!)
                        sid_t, y_sgn_t = (self._left_palm_sid, -1.0) if th == 0 else (self._right_palm_sid, 1.0)
                        p_up_t = max(0.0, float(self.data.site_xmat[sid_t].reshape(3, 3)[2, 1] * y_sgn_t))
                        palm_gate = 0.30 + 0.70 * (p_up_t ** 2)
                        urgency = math.exp(-3.5 * t_land)  # Peaks right before impact (0.23 at 0.42s -> 1.0 at impact!)
                        reward += urgency * palm_gate * (
                            1.40 * math.exp(-4.0 * d_land)
                            + 2.60 * math.exp(-14.0 * d_land)
                            + 1.60 * math.exp(-8.0 * xy_land)
                        )
                        # Extra sharp funnel right as ball enters catching zone (z < 1.08, descending)
                        if bvel[2] < 0.0 and bpos[2] < 1.08:
                            curr_dist = dist_l if th == 0 else dist_r
                            prev_dist = self._prev_ball_hand_dist[i, th]
                            progress = float(np.clip(prev_dist - curr_dist, -0.06, 0.06))
                            reward += palm_gate * (6.0 * progress + 4.5 * math.exp(-24.0 * curr_dist))

                # Small stay-in-juggling-plane bonus (keeps balls in front of chest in robot heading frame)
                reward += 0.12 * math.exp(-15.0 * (rel_x_loc - 0.30) ** 2)

        # In Stage 3, reward having at least 1 ball airborne (prevents static holding)
        if self.stage == 3 and airborne_count >= 1:
            reward += 0.35

        if dropped:
            # Strong balanced drop penalty (-140) under heavy medballs (3.5x old -40 without critic blowup!)
            reward -= (140.0 if self.med_ball_mass > 0.0 else 24.0) if self.stage == 3 else 6.0
            if self.respawn_on_drop and self.stage == 0:
                # Only respawn dropped balls in Stage 0 (standing balance + drop catch bootstrapping).
                # Stages 1-3 terminate cleanly on drop so dropping can never be farmed!
                self._respawn_stage0_ball()
            else:
                terminated = True

        return reward, terminated, {
            "term_reason": reason,
            "pelvis_z": pelvis_z,
            "up_z": up_z,
            "airborne": airborne_count,
        }

    def _respawn_stage0_ball(self) -> None:
        """Spawn a new incoming ball for continuous multi-catch episodes in Stage 0."""
        lpalm = self.data.site_xpos[self._left_palm_sid].copy()
        rpalm = self.data.site_xpos[self._right_palm_sid].copy()
        # Alternate hands!
        target_hand = 1 - self._ball_tracks[0].last_hand if self._ball_tracks[0].last_hand in (0, 1) else int(self._rng.integers(0, 2))
        target_palm = lpalm if target_hand == 0 else rpalm
        dx = float(self._rng.uniform(-0.02, 0.04))
        dy = float(self._rng.uniform(-0.035, 0.035))
        dz = float(self._rng.uniform(0.28, 0.42))
        vz = float(self._rng.uniform(0.1, 0.6))
        self._place_ball(0, target_palm + np.array([0.02 + dx, dy, dz]), np.array([0.0, 0.0, vz]))
        self._ball_tracks[0] = BallTrackState(
            active=True,
            in_hand=-1,
            last_hand=1 - target_hand,
            airborne_time=0.05,
            flight_max_z=float(target_palm[2] + dz),
            crossed_midline=True,
            throw_rewarded=True,
            apex_rewarded=True,
            target_hand=target_hand,
        )

    def _respawn_stage1_ball(self) -> None:
        """Respawn ball into alternating palm in Stage 1 after a drop (keeps balance episode going)."""
        lpalm = self.data.site_xpos[self._left_palm_sid].copy()
        rpalm = self.data.site_xpos[self._right_palm_sid].copy()
        start_hand = int(self._rng.integers(0, 2))
        palm = lpalm if start_hand == 0 else rpalm
        self._place_ball(0, palm + np.array([0.01, 0.0, 0.015]), np.zeros(3))
        self._ball_tracks[0] = BallTrackState(
            active=True,
            in_hand=start_hand,
            last_hand=start_hand,
            target_hand=1 - start_hand,
        )
        self._expected_throw_hand = start_hand

    def render_eval_frame(self, width: int = 320, height: int = 320) -> np.ndarray:
        """Render side-by-side eval frame: robot-centered third-person + stereo left/right eyes."""
        if self._eval_renderer is None:
            self._eval_renderer = mujoco.Renderer(self.model, height, width)
        # Always center the third-person camera cleanly on the robot even during large recovery steps
        pelvis = self.data.qpos[:3]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[0] = float(pelvis[0]) + 0.10
        cam.lookat[1] = float(pelvis[1])
        cam.lookat[2] = 1.24 if self.num_balls >= 5 else 0.96
        cam.distance = 2.75 if self.num_balls >= 5 else 2.20
        cam.azimuth = 163.5
        cam.elevation = -6.0 if self.num_balls >= 5 else -8.0
        self._eval_renderer.update_scene(self.data, camera=cam)
        front = self._eval_renderer.render().copy()

        # Upscale current stereo eye observation to stack vertically on the right
        vis = self._prev_vision  # (6, H, W)
        left_eye = np.transpose(vis[:3], (1, 2, 0))
        right_eye = np.transpose(vis[3:], (1, 2, 0))
        half_h = height // 2
        from PIL import Image
        l_img = np.asarray(Image.fromarray(left_eye).resize((half_h, half_h), Image.NEAREST))
        r_img = np.asarray(Image.fromarray(right_eye).resize((half_h, half_h), Image.NEAREST))
        eyes_col = np.vstack([l_img, r_img])
        return np.hstack([front, eyes_col])

    def close(self) -> None:
        if self._eye_renderer is not None:
            self._eye_renderer.close()
            self._eye_renderer = None
        if self._eval_renderer is not None:
            self._eval_renderer.close()
            self._eval_renderer = None
