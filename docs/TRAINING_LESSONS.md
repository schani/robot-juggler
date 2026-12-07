# Training a Humanoid Robot to Juggle 5 Balls from Onboard Stereo Vision: Engineering Lessons Learned

This document captures everything we learned across **8 days and 200+ training runs** (Nov 29 – Dec 6, 2026) training a standing **Unitree G1** humanoid with dual **Dex3-1** dexterous hands in MuJoCo to juggle a **5-ball cascade** using **strictly onboard stereo vision and proprioception** — while surviving 360° medicine-ball impacts up to `4.2 kg` — and deploying the exact FP32 policy 100% client-side in the browser.

Every metric, ablation, bug diagnosis, and architectural constant below comes directly from the codebase (`robot_juggler/`, `scripts/`, `web/`), `runs/`, and evaluation benchmarks in this repository.

---

## 1. Executive Summary & Top 10 Lessons

### Headline Progression

| Milestone | Architecture & Setup | Key Result |
| --- | --- | --- |
| **End-to-end 48×48 stereo PPO** (`g1_juggler_3ball_v1..v15`) | Monolithic CoordConv + SpatialSoftmax + GRU(256) | Hard ceiling at **`2.67` mean (`max 3`)** catches after `7.16M` steps |
| **Fixed-ball-ID privileged teacher** (`g1_teacher_v1..v4`) | Privileged GRU(256) with unordered `[b0, b1, b2]` + catch counter | Plateaued at **`4.00` catches** after `16.22M` steps (~4M steps per catch) |
| **Canonical role-slot teacher** (`g1_role_teacher_v1`) | Memoryless MLP (`512→512→256`), ball IDs & counters stripped | **`52.4` mean** (`600/600` steps), **`135` consecutive catches** in 30 s, `0` falls |
| **3-ball optics ablation** (`runs/optics_ablation_summary.json`) | 48×48 sensor-only student, 2×2 FoV × IPD grid (25 seeds) | `120° / 6.3 cm` won (`50.56`, `96%` full); `120° / 10 cm` collapsed (`34.56`, `52%`) |
| **5-ball clean teacher** (`g1_teacher_5ball_v3`) | 6-slot SE(2)-invariant `340D` role obs + high-arc `"55500"` bridge | **`60.0 / 60.0` catches** (`600/600` steps, `0%` falls) at `24.17M` steps |
| **Monolithic 5-ball vision students** (50+ runs: `hd96`, `binoc192`) | CNN + GRU(256), even with `2.17 cm` wide-calibrated vision | Brick wall at **`8–16` catches** @ `3.2 kg` (`p12_wide_v1`: `9.50`, max `15`) |
| **First `RoleStudentAC` champion** (`endure_dagger_v2`, `0238034`) | Decoupled `256×256` stereo frontend + `GRU(384)` tracker + `RoleActor` | **`30.17` mean** (`n=12`) and **`120` max** in 570-seed `3.2 kg` sweep (`0.53%` falls) |
| **Champion Teacher v7** (`1000catch_v4`) | Per-throw i.i.d. mass, relative palm-slip cradle, `1.65×` post-hit throw | 200 s: **`572.8` (`1 kg`), `496.2` (`2 kg`, max `1,069`), `128.4` (`3.2 kg`)** |
| **Final Deployed Student** (`Tracker v7` + `DAgger v5`, `30aae43`) | `832`-chunk occlusion-hardened tracker + `6×` pre-drop DAgger (`13.0 MB`) | 200 s: **`256.1` (`1 kg`), `85.5` (`2 kg`, min `52`), `36.0` (`3.2 kg`)**, **`0/40` falls**, **`BLIND = 0.00`** |

### The 10 Highest-Leverage Lessons

1. **Permutation symmetry is the #1 representation bottleneck in multi-object manipulation.** Fixed ball IDs turn 5-ball juggling into a `5! = 120` memorization problem. Sorting balls into canonical urgency-ordered role slots (`air_L1, air_R1, held_L, held_R, air_L2, air_R2`) + exact analytical ballistic landing features turned a `4`-catch RNN wall into `135+` catches with a pure memoryless MLP.
2. **Decouple geometry, temporal state estimation, and motor control.** Cramming pixel parsing, 5-ball state estimation, and 35-DoF whole-body control into one CNN+GRU hit a `~10–15` catch ceiling under heavy hits even with `2.17 cm` CNN accuracy. Factoring into `OnboardStereoFrontend` (exact geometry + FK) → `OnboardPerceptionTracker` (`GRU(384)` with gated stereo-residual fusion) → `RoleActor` (canonical MLP) shattered that ceiling by 10×.
3. **Strip every unobservable global coordinate (enforce SE(2) invariance) in the teacher from day one.** World XY and global yaw leak through simulator `critic_obs` whenever a medicine ball pushes or rotates the robot. Rotating all vectors into a yaw-zeroed heading frame ensures the teacher never learns policies the sensor-only student cannot realize.
4. **Never let the critic see confounded hidden variables across environments.** Fixed per-env `--mass-mix` (`0.0–3.8 kg`) caused Teacher PPO to peak and collapse (`33.2 → 27.6`) because `V(s)` could not observe which mass bucket an env belonged to. Per-throw i.i.d. mass randomization doubled performance immediately (`55.6`, max `156`).
5. **Reward physics in the right frame — and verify every threshold on real rollouts.** Penalizing *world-space* ball speed during cradling fought holding balls while recoiling (`0.5 m/s`) from a hit; switching to *palm-relative slip* cut critic loss `3.3×` (`696 → 213`). Similarly, a single mistuned impulse threshold (`dv > 0.14`) silently marked `100%` of juggling frames as "post-hit" across 4 tracker generations until we inspected empirical quantiles.
6. **Gated stereo-residual fusion beats both pure stereo and pure RNNs (and heuristic overrides backfire).** Anchoring `rel_t = g · (p_stereo_h + Δ) + (1 − g) · p_gru` gives crisp geometric accuracy on off-nominal post-hit trajectories while smoothly coasting through hand occlusions. Manual stereo anti-pull and Kalman overrides spiked `p99` error from `15.2 → 33.4 cm` on partial ball overlaps.
7. **Always run Jacobian sensitivity & occlusion X-rays before guessing what to train next.** A 6-way swap ablation proved body tracking (`0.47 cm` palms) was already solid and discrete flags (`99.6%`) weren't the culprit — **ball occlusion (`6.25%` of ball-frames = `27%` of timesteps)** and `rel_palm` error drove `10×` more actor sensitivity than body states. Targeting those directly cut occluded `p95` from `7.88 → 5.73 cm` and pushed zero-shot student catches past `100`.
8. **Alternating frozen-actor tracker refinement + frozen-tracker online DAgger consistently beat Asymmetric PPO and offline E2E.** At `150 FPS` stereo throughput and `std ≈ 0.02`, scalar RL credit assignment over 35 DoF regressed (`79.8 → 69.4`), while offline E2E overfitted static chunks. Online DAgger with **6× retroactive 40-frame pre-drop boosting** (`0.80 s` before every drop/fall), Huber loss, and `8–10%` GT anchoring gave dense 35D supervision right where failures happen.
9. **Always verify sensor honesty with a `BLIND` ablation.** Zeroing stereo pixels at eval (`BLIND = 0.00` catches) immediately catches any hidden privilege leak or open-loop memorization.
10. **Decouple visual complexity from physics and perception when deploying to browsers.** Rendering stereo eyes analytically on CPU (`< 0.6 ms/step`) eliminated `gl.readPixels()` GPU stalls, and building offline QEM render/shadow LODs (`629k → 95k` render / `17.9k` shadow tris) without touching a single byte of the physics STLs locked `60 FPS` on Retina displays with identical MuJoCo physics.

---

## 2. Unitree G1 Embodiment, MuJoCo Physics & Actuation Realism

Sources: [`robot_juggler/model_builder.py`](../robot_juggler/model_builder.py), [`robot_juggler/env.py`](../robot_juggler/env.py), [`assets/g1_juggling_5ball_binoc192_p12_fov148.xml`](../assets/g1_juggling_5ball_binoc192_p12_fov148.xml).

### 2.1 Kinematic Model & Mass Conservation
- Built from the real `mujoco_menagerie/unitree_g1/g1_with_hands.xml` (exact CAD inertia tensors, link masses, joint limits, and actuator torque bounds).
- To enable active gaze tracking without breaking real-world dynamics, `build_g1_juggling_xml()` converts the rigid head mount into a 2-DoF articulated neck (`neck_yaw_link`: `0.15 kg`, `[-1.05, 1.05] rad`; `head_link`: `0.85 kg`, `[-0.85, 0.95] rad`) and subtracts `1.00 kg` from `torso_link` (`7.818 → 6.818 kg`) so total robot mass remains conserved at **`34.394 kg`**.
- Compiled 5-ball MuJoCo dimensions: `nq = 94`, `nv = 87`, `nu = 45` actuators, `njnt = 52` (floating base + 45 hinge joints + 5 ball freejoints + 1 medball freejoint), `nbody = 53`, `ngeom = 108`, `nsensor = 12` (`nsensordata = 20`).
- **Flush athletic ready stance (`get_juggle_ready_joint_targets()`):** Knees bent (`hip_pitch = -0.22`, `knee = 0.44`, `ankle_pitch = -0.165`), slight rearward waist counter-lean (`waist_pitch = -0.04`) balancing forward forearms, wrists rolled `∓π/2` palms-up, Dex3-1 fingers opened into a triangular catching pocket, and `neck_pitch = +0.06 rad` (5-ball) / `+0.12 rad` (3-ball). Exact foot-flush root height **`_init_pelvis_z = 0.78694 m`** is solved dynamically so episodes start with zero ground penetration or bounce.

### 2.2 Action Space (35D → 45 Real Actuators)
All policy outputs are clipped to `[-1, 1]` and mapped to position targets around the ready stance (`env.py::_action_to_ctrl`):
- **31 Direct Joints (`a[0:31]`):**
  - 12 leg joints (`±0.45 rad`), 3 waist joints (`±0.35 rad`), 14 arm joints (L then R: `[0.95, 0.70, 0.70, 0.90, 0.70, 0.65, 0.65] rad`), 2 neck joints (`[0.35, 0.45] rad`).
- **4 Coupled Dex3-1 Hand Synergies (`a[31:35] = [l_curl, l_thumb, r_curl, r_thumb]`) → 14 Finger Actuators:**
  - Setting `c = 0.5 * (curl + 1) ∈ [0, 1]`, thumb opposition (`thumb_0`) is controlled linearly (`±0.45 rad`), index/middle joints curl linearly, and **`thumb_1/2` follow a quadratic `c²` curve** so `curl ∈ [-1, 0]` keeps the thumb pulled wide open as a generous catching funnel while `curl → +1` closes firmly into a cradle. Controlling 4 synergies instead of 14 independent finger DoFs dramatically accelerated grasping exploration without sacrificing physical dexterity.

### 2.3 PD Gains, Timing & Actuator Dynamics
| Joint Group | `kp` (Nm/rad) | `kv` (Nms/rad) | `armature` | Torque Limit (Nm) |
| --- | ---: | ---: | ---: | ---: |
| `hip_roll`, `knee` | `180.0` | `8.0` | `0.0251` | `±139` |
| `hip_pitch`, `hip_yaw`, `waist_yaw` | `160.0` | `7.0` | `0.01018` | `±88` |
| `ankle_pitch`, `ankle_roll` | `100.0` | `6.0` | `0.00722` | `±50` |
| `waist_roll`, `waist_pitch` | `100.0` | `4.0` | `0.00722` | `±50` |
| `shoulder_{pitch,roll,yaw}`, `elbow` | `55.0` | `2.2` | `0.00361` | `±25` |
| `wrist_roll` | `25.0` | `1.2` | `0.00361` | `±25` |
| `wrist_pitch`, `wrist_yaw` | `18.0` | `0.9` | `0.00425` | `±5` |
| `hand_thumb_0` / other fingers | `8.0` | `0.35` | `0.001` | `±2.45` / `±1.4` |
| `neck_yaw`, `neck_pitch` | `15.0` | `1.0` | `0.002` | `±5` |

- **Simulation & Control Rate:** `500 Hz` physics (`timestep = 0.002 s`, `integrator = "implicitfast"`, `iterations = 25`, `ls_iterations = 15`), stepped `frame_skip = 10` times per **`50 Hz` (`20 ms`)** policy tick.
- **Actuator Latency + Low-Pass Filter:** Every command passes through a **1-tick (`20 ms`) delay buffer** followed by a first-order filter (`filtered = 0.35 * filtered + 0.65 * delayed`, time constant `τ ≈ 19 ms`). Without this, RL policies exploit single-frame torque impulses to snap-fling balls instantaneously — unrealistic on real brushless actuators and impossible for a tracker to follow cleanly.

### 2.4 Contact Physics That Enable Honest Catching (Zero Sticky-Grasp Cheating)
- **Juggling Balls (`r = 0.0335 m`, `m = 0.120 kg`):** `friction="0.9 0.015 0.003"`, `solref="0.02 1.0"`, `solimp="0.9 0.95 0.001"`, `condim="4"`. Setting critical damping (`dampratio = 1.0`) gives authentic beanbag energy absorption so balls don't ping-pong off rigid metal palms, while `condim="4"` adds torsional friction to stop spin-outs.
- **Palms & Fingers (`*_wrist_yaw_link`, `*_hand_*`):** `friction="1.0 0.015 0.003"`, `solref="0.015 1.0"`, `condim="4"`. Zero artificial welds, magnets, or suction constraints — every catch is pure MuJoCo contact mechanics.
- **Feet (`foot` sphere geoms, `r = 8 mm`, `priority="1"`):** `friction="1.0 0.01 0.002"`, `solref="0.008 1"`. Stiff priority-1 floor contacts prevent foot skating during heavy medball recovery steps.
- **Medicine Ball (`r = 0.11 m` in XML):** Hardened in the 5-ball scene to `priority="1" solref="0.008 0.85" solimp="0.95 0.99 0.001"` so heavy `3–4 kg` hits transfer sharp rigid momentum rather than squashing softly through the torso/leg collision meshes. Only `torso_link ↔ head_link` is contact-excluded; the medball collides physically with every link and juggling ball.

### 2.5 Onboard Sensor Suite (`145D` Proprioception + Stereo RGB)
- **Joint Encoders (`90D`):** 45 relative positions + `N(0, 0.003 rad)`, 45 scaled velocities (`0.1 × qvel`) + `N(0, 0.004)` (`0.04 rad/s`).
- **Dual IMUs (`12D`):** Torso & pelvis gyros (`noise=5e-4, cutoff=34.9`) and accelerometers (`noise=1e-2, cutoff=157`, scaled `×0.1`).
- **Tactile Touch (`8D`):** Left & right `{palm, thumb, index, middle}` `<touch>` sensors (`noise=0.05`), compressed with `log1p(max(0, F))`.
- **Previous Action (`35D`):** Last clipped action vector.
- **Stereo Camera Shot Noise:** Uniform integer noise `U{-3..+3}` per RGB channel in Python training.

---

## 3. Task Mechanics, Anti-Cheating & Reward Engineering

Source: [`robot_juggler/env.py`](../robot_juggler/env.py).

Reinforcement learning will ruthlessly exploit any loophole in a juggling state machine. Almost half of our reward design was closing real exploits discovered during training.

### 3.1 Strict Cascade Verification
- **Substep Contact Accumulation:** Hand-ball contacts are OR-accumulated across all 10 physics substeps (`500 Hz`) and gated by palm distance (`< 0.14 m`). A brief 1–2 step elastic micro-bounce inside the catching pocket (`dist < 0.11 m`, `vz < 0.65 m/s`, `dwell < 0.12 s`) is tolerated without falsely firing an out-of-turn throw or resetting catch credit.
- **Throw Gate:** Requires upward launch (`vz > 0.7 m/s` or rising past `z ≥ 1.05 m`), **strict hand alternation** (`from_hand == expected_throw_hand`), and minimum beat stagger (`≥ 0.08 s` in Stage 3). Simultaneous or wrong-hand opening throws immediately terminate (`-18.0`). Throws are shaped toward inside-out figure-8 geometry (`r_in = 0.085 m → r_out = 0.215 m`, giving `13 cm ≈ 2× ball diameter` lateral clearance at equal height), target apex `1.68 m`, beat `0.175 s` (`5`-ball), and heading-frame ballistic landing accuracy `exp(-28 · err²)`.
- **Midline Crossing & Apex Gate:** In the pelvis heading frame, `R → L` must cross `rel_y > +0.02 m` (`L → R < -0.02 m`), and apex credit fires once per flight only for valid staggered crossing flights within `[1.42, 2.15] m` (5-ball).
- **2-Stage Cradle Catch Gate (Anti-Slap Exploit):** Early policies learned to slap incoming balls upward without controlling them. We split catches into:
  1. Initial impact gives only a small soft-cushion bonus (`8.0 · exp(-0.5 · ||v||)`) and arms `pending_catch_credit`.
  2. Full progressive streak credit (`60 + 25 · min(catches - 1, 12)`, plus **`+200.0`** during post-medball recovery) is awarded only after sustained contact for `catch_dwell = 0.05 s` (5-ball) / `0.12 s` (3-ball) with **`curr_hand != last_hand`** (forbidding unilateral same-hand juggling) and low relative slip.

### 3.2 Exploits Discovered & Fixed

| Exploit / Failure Mode | What Happened | Fix That Closed It |
| --- | --- | --- |
| **Standing & Holding** | Policy held balls indefinitely to farm alive/balance reward. | Scaled standing weight to `0.10` in Stages 1–3; `_time_since_last_event` resets only on verified throws/catches; shuts off standing reward past `0.55 s`, terminates at `1.15 s` (`-8.0`); active-hand prompt past `0.17 s`. |
| **Ball Dumping** | Policy dropped 1 ball to keep farming catches with the other 4 during the `0.4 s` fall to the floor. | Immediate `unthrown_drop` termination (`airborne ≥ 0.18 s`, `vz < -0.5`, `dist > 0.14 m`) and `-24.0` (clean) / **`-140.0`** (medball) drop penalty. |
| **World-Velocity Cradle Penalty (`1000catch_v1`)** | Holding a ball during `0.45–0.63 m/s` medball recoil triggered huge penalties (`UNTHROWN_SLIP`); `drop = -300` blew critic `vf` to `696`. | Changed cradle penalty from world `||bvel||` to **palm-relative slip `||bvel - palm_vel||`** and balanced `drop = -140`, `gamma = 0.9935–0.994` → critic `vf` plunged **`696 → 213`**. |
| **Sumo-Split Knee Collapse** | Repeated impacts widened foot stance to `0.55–0.63 m`, collapsing hip/knee torque margin. | Added knee-sag penalty (`pelvis_z < 0.73 m`), anti-splay penalty (`foot_sep > 0.45 m`), torso-tilt warning (`up_z < 0.88`), and `1.50 s` post-hit recoil arrest rewards. |
| **Weak Post-Hit Dud Throws** | Under heavy recoil the robot released weak `+0.66 m/s` throws that died mid-air. | Added **`1.65×` post-hit upward throw follow-through boost** and soft recovery throw-plane guardrails (`Teacher v6/v7`), jumping `2.0 kg` teacher endurance from `277 → 496.2` catches. |
| **Fixed Per-Env Mass Confounding (`bodyimpact_v2`)** | Assigning fixed masses (`0.0–3.8 kg`) per parallel env caused PPO to peak (`33.19`) and regress (`27.62`) because `V(s)` cannot see env mass. | Switched to **per-throw i.i.d. mass randomization** (`0.45–1.45×` base mass, clipped `[0.8, 4.2] kg`, updating sphere inertia via `mj_setConst()` in `0.272 ms/call`) → Teacher v3 jumped immediately to **`55.56` (`max 156`)**. |
| **Unsolvable Mid-Air Snipes (`diverse_med_v1`)** | `75–83%` of `FRONT:core/upper` drops were physically unsolvable `MED_HIT_JBALL` mid-air collisions. | Designed `med_mode = "diverse"`: 65% BACK, 25% LEFT/RIGHT, 10% FRONT; 72% legs (100% of FRONT throws), 20% core/hips, 8% upper back (`0/12` snipes), plus 20% fast flat hurls (`t_hit = 0.21–0.29 s`). |
| **Drift Cap False "Falls" at `0 kg`** | `dagger_v3` bench reported `8/8` "falls" at `0 kg` even though the robot was perfectly upright (`pz = 0.76 m`, `up_z = 0.998`). | `max_drift = 0.9 m` fired on clean episodes while medball episodes used `max_drift = 50.0 m` open floor. |

---

## 4. Representation & Symmetry: Canonical Role Slots & SE(2) Invariance

Sources: [`robot_juggler/role_student.py`](../robot_juggler/role_student.py), [`robot_juggler/train_role_teacher.py`](../robot_juggler/train_role_teacher.py).

### 4.1 Breaking the `5! = 120` Permutation Wall
Our earliest privileged teachers (`g1_teacher_v1..v4`, `train_teacher.py`) fed fixed-index `[ball_0, ball_1, ball_2]` states plus monotonic `catches` counters into a `GRU(256)`. After **`16.22M` steps**, `g1_teacher_v4` plateaued at **`4.00` catches** (~4M steps per extra catch) because the RNN was memorizing open-loop beat-by-beat trajectories indexed by arbitrary ball IDs and step counters.

Switching to **`RoleTeacherAC`** (`g1_role_teacher_v1`) — a **pure memoryless MLP** (`512→512→256`, LayerNorm + SiLU) — changed only the observation structure:
1. **Strip ball IDs and catch counters** (retaining only periodic `expected_throw_hand` and `time_since_last_event`).
2. **Augment each ball (`18D → 27D`) with exact analytical ballistic features:** time-to-landing `t_land` at palm height, predicted XY landing error relative to left/right/target palms (`err_l_xy, err_r_xy, err_tgt_xy`), urgency `exp(-3 · t_land)`, and descending flag (`vz < 0.25`).
3. **Sort balls into 6 canonical role slots (`340D` total for 5 balls; `286D` for 3 balls):**
   - **Slots 0 & 1 (`air_L1`, `air_R1`):** Soonest-landing airborne ball targeting Left / Right hand.
   - **Slots 2 & 3 (`held_L`, `held_R`):** Ball currently held in Left / Right hand.
   - **Slots 4 & 5 (`air_L2`, `air_R2`):** Second-soonest airborne lookahead ball targeting Left / Right hand.

Because Slots 0–3 occupy identical indices `[178:286]` in both 3-ball and 5-ball tasks, 3-ball teacher weights transferred zero-shot into 5-ball training by zero-expanding `[286:340]`. Result: `g1_role_teacher_v1` shattered the `16M`-step `4`-catch ceiling in **15 minutes (`1.97M` steps)** and hit **`52.4` mean / `135` consecutive catches** with zero falls.

### 4.2 Exact SE(2) Heading-Frame Invariance
Once 360° medicine balls started spinning and displacing the G1 across the floor, world-frame coordinates became unobservable without GPS or a compass. In `extract_role_obs(..., se2_invariant=True)`:
- Global `pelvis_xy` is zeroed (keeping only `pelvis_z`).
- Pelvis yaw `ψ` is extracted from `q_pelvis` and stripped via `q_local = [cos(ψ/2), 0, 0, -sin(ψ/2)] ⊗ q_pelvis` (`ql_z = 0`, pure roll/pitch).
- All 8 body 3-vectors (`pelvis_vel`, `com`, `palm_L/R pos & vel`) and all per-ball 3-vectors (`rel_t`, `bvel`, `rel_l`, `rel_r`) are inverse-yaw rotated into the robot's heading frame.

**Subtle bug caught late:** Earlier AR(1) noise injection in `BallDelayMatcher` added heading-frame tracker residuals directly to world-frame `critic_obs` *before* `extract_role_obs` rotated them by `-ψ` — misaligning the noise axis whenever the robot rotated! Fixing `BallDelayMatcher` to forward-rotate residuals into world frame (`_to_world`) restored exact heading-frame noise matching at every 360° yaw.

### 4.3 Winning `RoleStudentAC` Architecture (`3.25M` Inference Parameters)

```mermaid
flowchart LR
    Eyes["2 × 256×256 Stereo RGB<br/>148° FoV · 15.6 cm IPD · -12° pitch"]
    Prop["145D Onboard Proprio<br/>Noisy Joints + IMU + Touch + PrevAct"]
    FE["OnboardStereoFrontend (0 params)<br/>Disjoint 6-Band Chromaticity + Triangulation + FK"]
    GRU["OnboardPerceptionTracker (2.67M params)<br/>RMS(205) → MLP(384×2) → 2-Layer GRU(384)"]
    Body["body_head (31D)<br/>pelvis_z, q_local, vel, com, palms"]
    Fuse["Gated Stereo-Residual Fusion<br/>rel_t = g·(p_stereo_h + Δ) + (1−g)·p_gru"]
    Slots["Canonical 6-Slot Role Assembler<br/>340D SE(2)-Invariant + Ballistic Features"]
    Actor["RoleActor MLP (580k params)<br/>RMS(340) → 512 → 512 → 256 → 35D Action"]

    Eyes --> FE
    Prop --> FE
    FE -->|"60D stereo"| GRU
    Prop --> GRU
    GRU --> Body
    GRU --> Fuse
    Body -->|"q_local"| Fuse
    FE -->|"p_stereo_h, valid"| Fuse
    Body --> Slots
    Fuse -->|"55D ball_p"| Slots
    Prop --> Slots
    Slots --> Actor
```

---

## 5. Vision, Stereo Optics & Perception Tracking Evolution

Sources: [`robot_juggler/model.py`](../robot_juggler/model.py), [`robot_juggler/calibrate_vision.py`](../robot_juggler/calibrate_vision.py), [`robot_juggler/role_student.py`](../robot_juggler/role_student.py), [`runs/optics_ablation_summary.json`](../runs/optics_ablation_summary.json).

### 5.1 Why Monolithic CNN Students Stalled Across 50+ Runs
We tested three generations of CNN-based students before decoupling into `RoleStudentAC`:
1. **`48×48` CoordConv + SpatialSoftmax (`AsymmetricJugglingAC`):** End-to-end RL stalled at `2.67` catches. Pre-calibrating the CNN on 14k frames (`calibrate_vision.py`) + DAgger unlocked clean 3-ball (`43.5–50.6` catches), but `48×48` at `105°` FoV lacked angular/disparity precision for 5-ball high arcs.
2. **`96×96 HD` CNN + architectural heads (`split_ballistic_head`, `SoftRoleArmEncoder`, `pure_arm_slots`, `legbal`):** Reached `48.0–63.8` on clean `0 kg` 5-ball, but every `3.2 kg` run stalled at **`8–13` catches**.
3. **`192×192 binoc` hybrid (analytical pinhole stereo + stride-4 CNN):** Even after wide recalibration (`calib_binoc192_p12_wide.pt`: **`2.17 cm`** overall, off-nominal student **`p50 = 1.03 cm`**), `g1_student_5ball_med32kg_p12_wide_v1` peaked at **`9.50` mean (`max 15`)** @ `3.2 kg`.

**Why improving CNN vision 15× didn't move the needle:** (a) the monolithic `GRU(256)` actor still faced the `5! = 120` permutation wall without canonical role sorting, and (b) its auxiliary GRU ball predictions degraded from `1.03 cm` single-frame to `4.01 cm / 0.23 m/s` under recoil.

### 5.2 Controlled 2×2 Optics Ablation & Final Stereo Rig Geometry
In our controlled 2×2 ablation on 3-ball `48×48` sensor-only students (`runs/optics_ablation_summary.json`, 25 seeds, 12 s):

| Optics Configuration | `fovy` | IPD | Mean Catches | Min / Max | Full 12 s | Mean Return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_fov105_ipd63` | 105° | 6.3 cm | 43.52 | 4 / 52 | 20/25 (80%) | +18,365 |
| **`fov120_ipd63` (Winner)** | **120°** | **6.3 cm** | **50.56** | **10 / 53** | **24/25 (96%)** | **+21,558** |
| `fov105_ipd100` | 105° | 10.0 cm | 46.16 | 11 / 52 | 21/25 (84%) | +19,570 |
| `fov120_ipd100` (Collapsed) | 120° | 10.0 cm | **34.56** | 7 / 52 | **13/25 (52%)** | +14,141 |

**Lesson:** At low resolution (`48×48`), widening FoV shrank balls in pixels while widening IPD increased horizontal parallax at arm's reach, breaking local CNN stereo correspondence. Moving to **analytical sub-pixel centroiding at `256×256` (`50 Hz`)** eliminated the local-receptive-field constraint and let us exploit a wide brow rig:
- **Final Rig (`g1_juggling_5ball_binoc192_p12_fov148.xml`):** `15.6 cm` IPD (`pos = [0.068, ±0.078, 0.140]` in `head_link`), **`148°` FoV** (`f_norm = 0.28675`), pitched **`-12.0°` downward** in `head_link` (combining with ready `neck_pitch = +3.44°` downward to `-15.44°`, giving a vertical FoV of **`[-89.4°, +58.6°]`** that simultaneously keeps both hands at `-72°` and the `1.74 m` 5-ball apex at `+58°` inside frame!).
- Exact waist+neck FK from noisy onboard encoders (`proprio[[12,13,14,43,44]]`) achieved **`0.104 cm` mean / `0.227 cm` max** camera-pose error.

### 5.3 Three Silent Perception Bugs We Caught & Fixed
1. **Chromaticity Mask Bleed (`192px`, `p12_tracker_v2`):** Overlapping blue/magenta/purple masks let the purple medball (`[0.62, 0.10, 0.85]`) bleed into `ball_2`, causing **`364.5 cm` max / `26.5 cm` p95** raw stereo spikes! Enforcing strictly disjoint 6-band RGB opponent clauses (`g - r > 0.08` for blue, `r - b > 0.02` for magenta, `b - r > 0.04` for purple) eliminated cross-bleed completely.
2. **Sphere Front-Hemisphere Depth Bias:** A sphere's visible silhouette centroid sits on its front surface rather than its center, creating a systematic **`-4.3 mm` (`med -4.1 mm`)** radial depth bias. Upgrading to `256×256`, adding a **`+4 mm`** sphere-center depth offset, and lowering `min_fwd` to `0.02 m` (for high-apex balls passing close to the tilted camera plane) dropped raw stereo median error to **`1.03 cm`** and cut tracker AR(1) `bpos_std` by **-43%** (`1.34 → 0.77 cm`).
3. **The Silent `_detect_post_hit_mask` Bug (Trackers v1–v4):** We intended to upweight post-medball-hit windows `4.0×` using `dv_pelvis > 0.14 | dw_pelvis > 0.65`. Inspecting real empirical quantiles revealed that normal juggling micro-bounces had `dv q50/q95 = 0.143/0.273 m/s` and `dw q50/q95 = 0.911/2.343 rad/s` — meaning **`100%` of frames (`12,530 / 12,530`, `calm_frames = 0`) were dilated into "post-hit"**, silently neutralizing the `4×` weighting! Raising thresholds to **`dv > 0.30 | dw > 2.50`** fixed this in Trackers v5–v7.

### 5.4 Gated Fusion, Occlusion X-Ray & Tracker v3 → v7 Progression
`OnboardPerceptionTracker` fuses geometric stereo with its 2-layer `GRU(384)` via:
$$\text{rel}_t = g \cdot (p_{\text{stereo},h} + 0.12 \tanh(\Delta)) + (1 - g) \cdot p_{\text{gru}}, \qquad g = \sigma(\text{logit}) \cdot \text{valid}$$
When visible (`valid = 1`), `rel_t` stays anchored to stereo geometry (preventing RNN drift during wild post-hit trajectories); when occluded (`valid = 0`), `gate = 0` switches seamlessly to ballistic GRU extrapolation. Attempting to override this learned gate with hand-coded stereo anti-pull or a ballistic Kalman filter **failed badly** (`2 kg` `p99` error exploded **`15.2 → 33.4 cm`** and `3.2 kg` **`17.1 → 37.0 cm`**) because partial ball-on-ball overlaps corrupt one eye's centroid and create giant raw disparity spikes that the learned gate properly rejects.

Two deep diagnostic X-rays on Tracker v4 showed exactly where remaining drops came from:
- **340-Feature Sensitivity Attribution:** Replacing individual tracker outputs showed body features (`p_z, q_local, pelv_v/w, palms`) caused only `0.0010–0.0043` action RMSE, whereas **ball slots were `10×` more sensitive** (`slot0_airL1 = 0.0268`, `slot1_airR1 = 0.0269`; sub-fields led by `rel_l = 0.0119`, `rel_r = 0.0112`, `bvel = 0.0103`, `err_tgt_xy = 0.0087`).
- **Stereo Occlusion X-Ray:** `93.75%` of ball-frames were stereo-valid (`0.57 cm` mean error) and `6.25%` were occluded (`2.89 cm` mean, **`7.88 cm` p95**, `17.84 cm` p99 — `60.4%` zero-eye, `34.3%` epipolar/area-ratio rejected, `5.2%` one-eye). Because 5 balls are in flight simultaneously, **`27%` of all timesteps (`1,453 / 5,376`) had at least one ball occluded**, spiking student arm action RMSE from `0.0363` to `0.0581` (`p95 = 0.0956`)!

Targeting those exact bottlenecks in **Tracker v5 → v7** — adding **`6×` occlusion pos / `3×` occlusion vel weighting**, **single-ball occlusion augmentation** (`70%` of chunks mask 1 random ball for 4–9 steps, never all 5 so `BLIND` stays `0.00`), direct **`rel_palm` loss (`2.5×` near-palm boost `< 0.25 m`)**, **urgency-weighted ballistic landing loss**, fixed post-hit detection, and scaling closed-loop chunks to **`832` chunks up to `4.2 kg`** — delivered dramatic gains:

| Tracker Stage | Chunks (tr/val) | Pos Mean (`p50`/`p95`) | Visible | Occluded (`p95`) | Vel Err | Palm Err | Flags | Zero-Shot Eval (`2.5 kg` div / `BLIND`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `bodyimpact_tracker_v1` | 288 / 32 | `0.86 cm` (`0.62`/`2.02`) | — | — | `0.10 m/s` | `0.70 cm` | `99.46%` | `18.50` (`2.4 kg`) / `0.00` |
| `bodyimpact_tracker_v2` | 352 / 64 | `0.83 cm` (`0.58`/`1.81`) | — | — | `0.09 m/s` | `0.62 cm` | `99.48%` | `38.50` (`2.4 kg`) / `0.25` |
| `1000catch_tracker_v4` | 384 / 48 | `0.71 cm` (`0.55`/`1.41`) | `0.57 cm` | `2.89 cm` (`7.88`) | `0.080 m/s` | `0.56 cm` | `99.58%` | `79.83` (w/ D3) / `0.25` |
| `1000catch_tracker_v6` | 640 / 48 | `0.69 cm` (`0.56`/`1.30`) | `0.57 cm` | `2.58 cm` (`6.93`) | `0.075 m/s` | `0.48 cm` | `99.59%` | `78.08` (w/ D3) / `0.00` |
| **`1000catch_tracker_v7`** | **832 / 48** | **`0.67 cm` (`0.54`/`1.23`)** | **`0.55 cm`** | **`2.44 cm` (`5.73`)** | **`0.073 m/s`** | **`0.47 cm`** | **`99.59%`** | **`102.25` (med `87.5`, max `287`, w/ D4) / `0.00`** |

*(Operational tip on Apple Silicon: moving `GRU(384)` BPTT chunk training off MPS onto 8-thread CPU eliminated macOS Metal GPU watchdog timeouts with clean predictable throughput.)*

### 5.5 Measured AR(1) Tracker Residual Statistics (`runs/tracker_*_residual_stats.npz`)
Real tracker errors are **strongly temporally autocorrelated**, not white noise:

| Residual Profile | `bpos_std` [x, y, z] (cm) | `bpos_rho` [x, y, z] | `bvel_std` (m/s) | `bvel_rho` | `pelv_z` (cm) | `pelv_w` (rad/s) | Palm Pos (cm) |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| `tracker_r2` (`192px`) | `[1.11, 1.21, 1.71]` (`1.34`) | `[0.81, 0.76, 0.81]` | `[0.081, 0.085, 0.176]` | `[0.83, 0.77, 0.77]` | `0.287` | `[0.171, 0.201, 0.036]` | `0.51–0.65` |
| `tracker_v3` (`256px`) | `[0.73, 0.69, 0.88]` (`0.77`) | `[0.64, 0.49, 0.57]` | `[0.067, 0.067, 0.116]` | `[0.82, 0.72, 0.65]` | `0.277` | `[0.199, 0.192, 0.035]` | `0.50–0.61` |
| **`tracker_v4` (`1000c`)** | **`[0.61, 0.60, 0.78]` (`0.66`)** | **`[0.68, 0.67, 0.76]`** | **`[0.050, 0.054, 0.097]`** | **`[0.79, 0.74, 0.72]`** | **`0.183`** | **`[0.113, 0.094, 0.031]`** | **`0.35–0.43`** |

---

## 6. Teacher RL & Curriculum Engineering

Source: [`robot_juggler/train_role_teacher.py`](../robot_juggler/train_role_teacher.py).

### 6.1 PPO Stabilization Recipes That Mattered
- **Decoupled Actor & Critic Optimizers:** Long-horizon juggling returns reach `O(50,000–80,000)`! Using separate AdamW optimizers (`actor lr = 1e-4`, `action_log_std` at `3× lr`, grad clip `0.5`, std floor `0.015`; `critic lr ≥ 3e-4`, grad clip `2.0`) plus **Smooth-L1 value loss (`β = 50.0`)** and **critic warmup updates** prevented massive value-function TD gradients from blowing up the policy.
- **Adaptive KL Scheduling:** Scale LR `×0.85` above `1.6 × target_kl`, `×1.08` below `0.5 × target_kl`, and early-stop epochs at `2.5 × target_kl`.

### 6.2 Curriculum Lessons (What Worked vs. Collapsed)
- **Staged 5-Ball Bridge:** Direct 5-ball starts (`5ball_v1/v2`) stalled at `3.0–3.1` catches. Training a high-arc 3-ball `"55500"` warmup (`active_balls = 3`, `1.70 m` apex, `high3_170_v2 = 35.9` full episodes) taught the exact 5-ball timing and throw height before activating all 5 balls (`g1_teacher_5ball_v3` → **`60.0 / 60.0`**, `0%` falls).
- **Gradual Mass Ramp & Avoiding Over-Heavy Specialization:** Direct jumps to `2.5 kg` or `5.0 kg` collapsed (`12–17` catches, `30%` falls). Ramping gradually up to **`2.8 kg` base (`1.26–4.06 kg` per-throw)** produced **Champion Teacher v7 (`1000catch_v4`)** — whereas pushing base mass to `3.1 kg` (`1000catch_v5`, tighter `std = 0.018/0.017`) **regressed `2.0 kg` by `-59%` (`496.2 → 203.9`)** and `3.2 kg` by `-32%` (`128.4 → 87.0`).
- **Be Careful With Per-Axis Noise Magnitude (`×√3`):** Per-axis `noise_pos = 0.008 m` is already `1.39 cm` 3D error; doubling to `0.014 m / 0.034` (`1000catch_v8`) pushed 3D jitter to `2.42 cm / 0.236 m/s` and collapsed initial eval to `24.19`. Similarly, `nm_step4_med32_n35` (`3 cm`) collapsed to `4.5`, and `ar1_tracker` (`0.20 rad/s` `pelv_w` noise) fell to `10.4`.

### 6.3 Teacher Endurance Progression (`200 s` / `~1,070`-Catch Cap)

| Teacher Checkpoint | Key Intervention | `1.0 kg` Auto-Fire | `2.0 kg` Auto-Fire | `3.2 kg` Auto-Fire | `2.0 kg` Fast 360° |
| --- | --- | ---: | ---: | ---: | ---: |
| `bodyimpact_v3` (T3) | Per-throw i.i.d. mass (`2.4 kg`) | `568.0` (ref) | `118.4–120.0` | `72.5–73.4` | `48.7` |
| `1000catch_v1` (T4) | `gamma=0.996`, `drop=-300` (`vf=696`) | `568.0` (max **`1,080`**) | `213.5` (max `398`) | — | — |
| `1000catch_v2` (T5) | **Relative palm-slip cradle**, `drop=-140` (`vf=213`) | `401.1` (max `1,067`) | `277.0` (latest `655`) | `93.6` (latest `110.6`) | `58.6` |
| `1000catch_v3` (T6) | Soft throw-plane guardrails (`1.05–3.70 kg`) | `453.5` (max `1,068`) | `380.9` (max **`1,069`**) | `106.2` (max `255`) | `47.2` |
| **`1000catch_v4` (T7 Champion)** | **`1.65×` post-hit throw boost**, `2.8 kg` (`1.26–4.06`) | **`572.8`** (max **`1,066`**, 76.4 hits) | **`496.2`** (max **`1,069`**, 65.9 hits) | **`128.4`** (max **`345`**, 17.1 hits) | **`53.1`** (max `91`) |
| `1000catch_v5` (T8, regressed) | Over-heavy `3.1 kg` base, tight `std` | `520.8` | `203.9` (`-59%`) | `87.0` (`-32%`) | `46.8` |

---

## 7. Student Distillation: Why Online DAgger Beat Asymmetric PPO & E2E

Source: [`robot_juggler/train_role_student.py`](../robot_juggler/train_role_student.py).

### 7.1 Six-Way Ablation: Pinpointing the Teacher → Student Gap
Before tuning DAgger or RL, we ran a 6-way component swap (`Teacher v7` vs `DAgger v3`, `2.0 kg` 60 s / `3.2 kg` 45 s):

| Mode | `2.0 kg` (60 s) | `3.2 kg` (45 s) | Diagnosis |
| --- | ---: | ---: | --- |
| `teacher_gt` | `226.0` (max `319`) | `89.6` (max `187`) | Privileged upper bound |
| `student_gt` | `131.0` (max `307`) | `39.1` (max `77`) | Pure BC smoothing / calm-frame buffer dilution gap |
| `teacher_pred` | `28.0` (max `56`) | `18.9` (max `32`) | Unadapted teacher brittle to real tracker residuals |
| `stu_predBody_gtBall` | `160.0` (max `310`) | `36.0` (max `53`) | Body tracker already rock-solid |
| `stu_gtBody_predBall` | `87.1` (max `137`) | `32.2` (max `51`) | Ball tracking + occlusions dominate remaining gap |
| `student_full` | `93.2` (max `168`) | `35.5` (max `79`) | Live onboard baseline |

And a ball sub-ablation (`2.0 kg`, 60 s) proved **`T + pred_flg_only = 258.6`** (actually matching/exceeding `teacher_gt`!), ruling out discrete flag flips and confirming that **continuous ball pos/vel under occlusion + actor smoothing right before drops** were the exact two bottlenecks.

### 7.2 Why Alternating Frozen-Tracker DAgger Crushed Every Alternative
1. **Freeze `tracker` & `role_rms` during DAgger (`run_dagger_phase`):** Prevents action gradients from corrupting the `0.55–0.67 cm` stereo tracker (a failure mode we saw repeatedly in unfrozen legacy runs).
2. **6× Retroactive Pre-Drop Boosting (Biggest DAgger Breakthrough):** In a `250k`-frame ring buffer, `>95%` of frames are calm juggling, starving rare wide recovery states where actor error spiked `10×` (`bc = 0.15–0.28`). Tracking the last **40 buffer indices (`0.80 s`)** per env and retroactively boosting them **`6.0×`** on every early drop/fall (instead of masking out crash frames as legacy `distill_dagger.py` did!) — plus `4.0×` post-hit and `1.8×` late-episode endurance weights — **more than doubled `rd10` (`29.00 → 59.83`)**.
3. **Huber Loss (`β = 0.06–0.07`) + `8–10%` GT Anchor + `1.6×/2.4×` Leg/Arm Weights:** Huber loss stops rare stereo-glitch oracle spikes from pulling weights; blending `8–10%` loss evaluated on exact `extract_role_obs(critic_obs)` keeps the actor's clean physics manifold sharp; episode-level `beta` decay eliminates step-by-step switching jerk.
4. **Why Asymmetric PPO & Offline E2E Lost:**
   - **Asymmetric Student PPO (`p12_ppo_v1/v2`, `bodyimpact_ppo_v1`, `1000catch_ppo_v1/v2`):** Hit a `±0.2` value-clipping bug (`vl = 799,031`), cold-start Adam KL spikes (`0.20–0.30`), and even once KL was stabilized (`0.009–0.012`), `1000catch_ppo_v2`'s deterministic eval **regressed monotonically `79.83 → 77.33 → 72.92 → 65.67 → 69.42`**. At `~150 FPS` stereo throughput and `std ≈ 0.02`, scalar RL credit assignment over 35 DoF is vastly noisier than 35D dense oracle actions on every frame.
   - **Offline Joint E2E (`e2e_v1`):** Halved `S(gt)` RMSE (`0.0276 → 0.0137`) while **worsening validation `S(pred)` (`0.0402 → 0.0422`)** due to co-adaptation overfitting on static chunks without online rollouts.

### 7.3 Final 200-Second Onboard Student Championship Benchmark (`n = 8`, seeds `9000..9007`)

| Scenario (`200 s`, Strictly Onboard `256×256` Stereo) | `bodyimpact_dagger_v2` (`medv2`) | `tracker_v4 + dagger_v3` | `dagger_v4` (`rd80`) | `tracker_v7` (zero-shot w/ D4) | **`dagger_v5` (Deployed Champion)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`1.0 kg` Auto-Fire** | `114.1` | `126.2` | `236.0` (max `657`) | `177.1` (max `369`) | **`256.1`** (med **`221.0`**, max `493`, `38.4` hits) |
| **`2.0 kg` Auto-Fire** | `64.9` | `68.6` | **`89.2`** (max **`173`**) | `56.0` (max `115`) | **`85.5`** (med `69.5`, **min `52`**, max `142`, `12.6` hits) |
| **`3.2 kg` Auto-Fire** | `28.6` | `30.2` | `27.6` | `29.4` (max `49`) | **`36.0`** (med `21.0`, **max `111`**, `4.9` hits) |
| **`2.0 kg` Fast 360°** | `23.8` | `23.8` | `25.9` | `26.2` (max `45`) | **`27.6`** (med `26.5`, max `47`, `4.1` hits) |
| **`3.2 kg` Fast 360°** | — | — | — | `17.0` (max `31`) | **`19.6`** (med `13.5`, **max `40`**, `2.8` hits) |
| **Falls across all scenarios** | `0/32` | `0/32` | `0/32` | `0/40` | **`0/40` (`0.0%`)** |
| **`BLIND` Ablation (zero pixels)** | `0.75` | `0.25` | `0.25` | **`0.00`** `[0,0,0,0]` | **`0.00`** `[0,0,0,0]` |

---

## 8. Browser Deployment, Bit-Parity & Real-Time Performance

Sources: [`scripts/export_browser_assets.py`](../scripts/export_browser_assets.py), [`web/js/policy.js`](../web/js/policy.js), [`web/js/stereo_camera.js`](../web/js/stereo_camera.js), [`scripts/simplify_lods.cpp`](../scripts/simplify_lods.cpp).

- **Compact FP32 Export (`web/assets/policy_fp32.bin`):** Strips training-only `critic_net` (`571k`) and `action_log_std` (`35`), packing all **`55` inference tensors (`3,251,538` floats = `13.01 MB`)** contiguously as little-endian `<f4` alongside `policy_manifest.json` (which also exports exact `initPelvisZ`, ready poses, actuator/sensor names, and camera constants so JS never drifts from Python).
- **Zero-Dependency Bit-Accurate Pure-JS Inference (`web/js/policy.js`):** Preallocated typed arrays (zero per-step GC), 4-wide unrolled `linear()`, exact PyTorch GRU (`r, z, n`) and `LayerNorm`/`SiLU` math, neutral-pixel fast-reject skipping ~97% of pixels in chromaticity segmentation, deterministic `writeTopK` tie-breaking — runs in **`~2.5 ms/step`** with verified Node.js IEEE-754 parity of **`3.58e-7`** max abs diff vs PyTorch.
- **Zero-Stall CPU Stereo Renderer (`web/js/stereo_camera.js`):** Rendering stereo eyes via WebGL + `gl.readPixels()` causes severe GPU pipeline stalls. Implementing exact analytic 3D ray-sphere intersection + Z-buffer + 12 arm/hand capsule occluders + `148°` wide-angle oval distortion on CPU renders `2 × 256×256` RGBA buffers in **`< 0.6 ms/step`**, completely decoupled from Three.js visuals.
- **Decoupled Visual LODs Without Touching Physics STLs:** The 49 raw Unitree CAD `.STL` files total `629,338` non-indexed triangles (`325k+` in the two Dex3-1 hands alone) and are used by MuJoCo WASM for collision hulls — so we kept all 49 `.STL` files byte-identical and compiled an offline C++17 Garland-Heckbert QEM simplifier (`scripts/simplify_lods.cpp`) that packs `94,975` indexed `42°`-crease-smoothed render triangles and `17,908` shadow-proxy triangles (`0.0000 mm` max bounds deviation) into `web/assets/robot_lods.bin` (`2.50 MB`). Combined with static lab batching, baked tangent-space normal maps, shader prewarming, and zero-mipmap live telemetry textures, Retina M2 Max performance jumped from `44 FPS mean / 20 FPS p95 (183 ms max hitch)` to **locked `60.0 FPS` (`16.8 ms` max, `0` spikes > 25 ms, `50.0 Hz` sim)**.
- **Minor Parity Details Noted in Audit:** (1) `web/js/stereo_camera.js` declares `_noiseState` but omits Python's `±3` uint8 shot noise; (2) `web/js/sim_env.js` defines `MED_BALL_RADIUS = 0.12` (matching the visual CrossFit wall ball) while `scene.xml` and `stereo_camera.js` use `0.11`.

---

## 9. Master Forensic Failure Catalog & Practitioner's Checklist

### All 18 Documented Failures & Root Causes

| # | Experiment / Idea | Failure Result | Root Cause & Resolution |
|---:| --- | --- | --- |
| 1 | End-to-end `48×48` stereo PPO (`3ball_v1..v15`) | Peaked `2.67` catches (`7.16M` steps) | Sparse RL couldn't co-learn vision + bipedal balance + juggling → decouple teacher/student. |
| 2 | Fixed-ID GRU teachers (`g1_teacher_v1..v4`) | Stuck at `4.00` catches (`16.2M` steps) | Ball IDs + catch counters induced trajectory memorization → canonical role-sorted MLP (`135` catches). |
| 3 | `ablation_fov120_ipd100` (`48×48` CNN) | Dropped `50.56 → 34.56` (`52%` full) | Wider FoV shrank pixels while `10 cm` IPD broke local CNN correspondence → analytical `256px` stereo. |
| 4 | First 3-ball DAgger (`student_dagger_v1`) | Stuck at `0.88–1.00` catches | Too few grad steps (`50`), premature `beta` decay, stale GRU hidden states, missing skip connections. |
| 5 | Direct 5-ball & direct `2.5/5.0 kg` jumps | `5ball_v1/v2`: `3.0–3.1`; `med25kg`: `12–17` | Skipped rhythm/balance scaffolding → `"55500"` high-arc bridge + gradual mass ramp. |
| 6 | 50+ monolithic CNN/HD96/Binoc192 students | Hard ceiling `8–16` @ `3.2 kg` (`p12_wide`: `9.50`) | No 6-slot permutation sorting; GRU `aux_head` degraded to `4.01 cm` → `RoleStudentAC`. |
| 7 | `192px` overlapping color masks & radial bias | `ball_2` max error `364.5 cm`; `-4.3 mm` bias | Purple medball bled into blue/magenta; front-hemisphere reflection → `256px` disjoint masks + `+4 mm`. |
| 8 | Fixed per-env `--mass-mix` (`bodyimpact_v2`) | Peaked `33.19`, regressed to `27.62` | Hidden per-env mass confounded critic `V(s)` → per-throw i.i.d. mass randomization (`55.56`). |
| 9 | Unfiltered front-core throws (`diverse_med_v1`) | `75–83%` drops were `MED_HIT_JBALL` | Physically unsolvable mid-air snipes → body-impact targeting (`0/12` snipes). |
| 10 | World-vel cradle & `drop = -300` (`1000catch_v1`) | Critic `vf = 696`; `UNTHROWN_SLIP` on recoil | World `|bvel|` fought cradling during body recoil → palm-relative slip + `drop = -140` (`vf = 213`). |
| 11 | Over-heavy `3.1 kg` Teacher v8 (`1000catch_v5`) | `2 kg` plunged `496.2 → 203.9` (`-59%`) | Over-specialized mass distribution + overly tight `std` hurt multi-mass endurance → keep `2.8 kg` T7. |
| 12 | Over-noised & misaligned AR(1) teachers | `n35`: `4.5`; `1000c_v8`: `24.2`; `ar1`: `10.4` | Per-axis noise scales by `√3` in 3D; heading noise added before world→heading rotation. |
| 13 | Asymmetric Student PPO (`p12/body/1000c_ppo`) | Regressed `79.83 → 69.42`; KL `0.20–0.30` | `±0.2` VF clip bug, cold Adam spikes, low stereo FPS, high-variance 35D scalar RL → frozen-tracker DAgger. |
| 14 | Mistuned `_detect_post_hit_mask` (Tracker v1–v4) | `calm_frames = 0`, `100%` frames dilated | Normal juggling exceeded `dv > 0.14 | dw > 0.65` → calibrated to `dv > 0.30 | dw > 2.50`. |
| 15 | Offline joint E2E (`e2e_v1`) | Val `S(pred)` worsened `0.0402 → 0.0422` | Co-adaptation overfitted static 384 chunks without online rollouts. |
| 16 | Heuristic stereo anti-pull / Kalman override | `p99` exploded `15.2 → 33.4 / 37.0 cm` | Partial ball overlaps corrupt one eye's centroid; learned gate rejects them better than heuristics. |
| 17 | Unboosted DAgger (`dagger_v3`) | `rd10 = 29.0`; `10×` error spikes pre-drop | `>95%` calm buffer starved rare failure states → `6×` retroactive 40-frame pre-drop boosting (`rd10 = 59.8`). |
| 18 | Clean `0 kg` drift cap (`max_drift = 0.9 m`) | False `8/8` "falls" while perfectly upright | Drift termination remained active when `med_ball_mass == 0`. |

### Reusable Practitioner's Checklist for Sim-to-Vision Humanoid RL

- [ ] **Design for symmetry first:** Enforce SE(2) invariance (strip world XY/yaw) and canonical permutation-invariant slot ordering before scaling PPO compute.
- [ ] **Decouple perception from control:** Put exact geometry + FK in a deterministic frontend, put temporal filtering & occlusion memory in a dedicated recurrent tracker with gated residual fusion, and keep the motor actor a clean Markovian MLP.
- [ ] **Never confound the critic:** Randomize hidden environment parameters i.i.d. per event/throw (or expose them to the privileged critic) so `V(s)` never averages incompatible regimes.
- [ ] **Use decoupled Actor/Critic optimizers + Smooth-L1 value loss** whenever long-horizon returns grow past `O(10^3)`.
- [ ] **Audit every heuristic threshold on real rollout quantiles** (post-hit detectors, dwell gates, clip ranges, per-axis vs 3D `√3` noise magnitudes).
- [ ] **Diagnose before retraining:** Run component-swap ablations (`GT_Body + Pred_Ball`, `Pred_Body + GT_Ball`, `Pred_Flags_Only`), feature Jacobian sensitivity, and occlusion breakdowns to target the true bottleneck.
- [ ] **Prefer alternating frozen-actor tracker refinement + frozen-tracker online DAgger** with **retroactive pre-failure boosting**, Huber loss, and GT anchoring over raw vision-in-the-loop PPO.
- [ ] **Always ship a `BLIND` zero-pixel test** in every evaluation script to guarantee honest onboard perception.
