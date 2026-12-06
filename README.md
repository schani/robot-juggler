# Robot Juggler — Unitree G1 5-Ball Stereo Juggling

A standing **Unitree G1** humanoid robot trained with reinforcement learning to juggle a **5-ball cascade** using **strictly onboard stereo vision and proprioception** — while shrugging off 360° medicine-ball impacts — running **100% client-side in the browser** with MuJoCo WebAssembly, pure-JS FP32 neural inference, Three.js, and procedural Web Audio.

![Unitree G1 5-Ball Stereo Juggling Web UI](docs/web_ui.png)

## Highlights

- **Strictly Onboard Perception:** At inference time the policy has zero access to simulator ground-truth ball positions. It sees only two head-mounted `256×256` wide-angle RGB eyes (`148°` FoV, `15.6 cm` baseline) plus noisy joint encoders, IMU, and palm tactile sensors.
- **Perturbation-Resilient Whole-Body Control:** Balances upright on two legs while simultaneously coordinating both arms, wrists, and Dex3-1 hands to catch and throw 5 balls — even when struck from any angle by medicine balls up to `4.0 kg`.
- **Zero-Backend Browser Studio:** Official DeepMind MuJoCo `4.0.1` WASM (`500 Hz` physics / `50 Hz` control), custom CPU stereo camera rendering (`< 0.6 ms/step`, zero GPU readback stalls), pure-JavaScript neural inference (`~2.5 ms/step`), and `60–120 FPS` Three.js rendering.
- **Procedural 3D-Spatialized Audio & Personality:** Real-time synthesized brushless arm/leg servos driven by live MuJoCo joint speeds and torques, Hertzian ball catches/bounces, heavy medicine-ball impacts, metallic floor crashes with 3D joint sparks, rare delayed disassembly pops (`10%` chance `1 s` after hitting the floor), and spatialized binary-counting voice lines (`64 → 512`).

---

## How It Works

### Closed-Loop Control Pipeline (`50 Hz`)

```mermaid
flowchart LR
    Sim["MuJoCo Physics<br/>500 Hz (10 substeps / tick)"]
    Cam["Onboard Stereo Eyes<br/>2 × 256×256 RGB (148° FoV)"]
    Prop["Onboard Proprioception<br/>Noisy Joints + IMU + Touch"]
    FE["OnboardStereoFrontend<br/>Chromaticity + Triangulation + FK"]
    GRU["OnboardPerceptionTracker<br/>2-Layer GRU(384) + Gated Fusion"]
    Actor["RoleActor MLP<br/>Canonical 6-Slot Role Obs → 35D"]
    Act["20 ms Motor Latency<br/>+ Low-Pass Filter → Actuators"]

    Sim --> Cam
    Sim --> Prop
    Cam --> FE
    Prop --> FE
    FE --> GRU
    Prop --> GRU
    GRU --> Actor
    Actor --> Act
    Act --> Sim
```

### 1. Simulation & Embodiment

The simulation models a full standing **Unitree G1** with dual **Dex3-1** hands in MuJoCo (`500 Hz` physics stepped 10× per `50 Hz` policy tick):

- **Action Space (35D):** 31 direct joint position targets (legs, waist, neck, shoulders, elbows, wrists) plus 4 coupled hand synergies (left/right finger curl and thumb opposition), passed through a `20 ms` control delay and exponential low-pass filter to mirror real actuator dynamics.
- **Onboard Sensors:** Noisy joint positions and velocities, pelvis/torso IMUs, palm touch sensors, and a brow-mounted binocular stereo camera rig (`15.6 cm` IPD, pitched `-12°` upward, `148°` FoV).
- **Perturbation Launcher:** Launches configurable medicine balls (`0–4.0 kg`) from any 360° quadrant or directly along the user's live 3D camera ray.

### 2. Vision, Tracking & Role-Invariant Policy (`RoleStudentAC`)

Rather than feeding raw RGB directly into a monolithic CNN-to-torque policy, `RoleStudentAC` separates geometry, temporal tracking, and motor control while keeping inference strictly onboard:

1. **`OnboardStereoFrontend`:** Segments the 5 colored juggling balls in both `256×256` eye images via chromaticity weighting, computes sub-pixel silhouette centroids, triangulates 3D positions from stereo disparity, and transforms them into the robot's heading frame using forward kinematics from the noisy waist and neck encoders.
2. **`OnboardPerceptionTracker`:** A 2-layer `GRU(384)` fuses stereo observations with proprioception via a learned confidence gate (`p = g · (p_stereo + Δ) + (1 − g) · p_gru`) to maintain smooth 3D velocity estimates through hand occlusions, fast head motion, and med-ball recoils. It also predicts per-ball state flags (`in_left`, `in_right`, `airborne`, `apex`, `target_hand`) and formats all 5 balls into a canonical **role-ordered** representation (sorted by catch/throw urgency rather than arbitrary ball ID).
3. **`RoleActor`:** A 3-layer LayerNorm + SiLU MLP maps the `340`-dim canonical role observation to the `35`-dim action vector.

### 3. Training Pipeline (Teacher → Student Distillation & Asymmetric PPO)

- **Privileged Role Teacher (`train_role_teacher.py`):** Trained first with PPO across a multi-stage curriculum (3-ball cascade → 5-ball cascade → 360° medicine-ball endurance) using exact simulator ball states organized into the canonical role slots.
- **Onboard Stereo Student (`train_role_student.py`):** Distilled from the teacher via DAgger and fine-tuned end-to-end with **Asymmetric PPO** directly on live stereo rollouts — the student actor sees only onboard stereo pixels and noisy proprioception, while a privileged training-only critic stabilizes value estimation.
- **Browser Export (`scripts/export_browser_assets.py`):** Exports the trained `RoleStudentAC` weights into a single flat FP32 binary (`web/assets/policy_fp32.bin`, `13 MB`), a tensor/scene manifest (`policy_manifest.json`), `scene.xml`, and the 49 Unitree G1 STL meshes shared between MuJoCo WASM and Three.js.

### 4. Zero-Backend In-Browser Architecture (`web/`)

| Module | Responsibility |
| --- | --- |
| [`web/js/sim_env.js`](web/js/sim_env.js) | Wraps `@mujoco/mujoco@4.0.1` WASM (`500 Hz`), motor latency/LPF, strict cascade catch/throw/drop tracking, 360° & camera-aimed medicine-ball launcher, contact-force audio event extraction, and delayed fall explosions. |
| [`web/js/stereo_camera.js`](web/js/stereo_camera.js) | Analytical CPU pinhole stereo renderer (`256×256` × 2 eyes) reproducing exact `148°` wide-angle perspective, Z-buffer occlusion, and robot arm/hand occluders in `< 0.6 ms/step` with zero `gl.readPixels()` stalls. |
| [`web/js/policy.js`](web/js/policy.js) | Dependency-free, bit-accurate pure-JS FP32 implementation of `OnboardStereoFrontend`, `OnboardPerceptionTracker`, and `RoleActor` (`~2.5 ms/step`). |
| [`web/js/stereo_renderer.js`](web/js/stereo_renderer.js) | Three.js 3D studio scene with spherical orbit/strafe camera, parabolic ball trails, 3D ballistic short-circuit joint sparks, and constituent-parts ballistic scatter on explosion. |
| [`web/js/sound_engine.js`](web/js/sound_engine.js) | Procedural Web Audio synthesizer (live stereo-panned & distance-attenuated joint servos, catches, rubber bounces, med-ball hits, crashes, electric sparks, pop-apart clatter) + spatialized Clank-O voice playback. |
| [`web/js/main.js`](web/js/main.js) | Fixed-timestep simulation loop, pose interpolation (`60–120 FPS`), `localStorage` best-score persistence, HUD telemetry, and live onboard stereo PiP display. |

---

## Quick Start (Web Demo)

Because the web app loads ES modules and WebAssembly, serve `web/` over any local static HTTP server (no build step or backend required):

```bash
python3 -m http.server 8765 -d web
```

Then open **`http://127.0.0.1:8765/`** in a modern browser.

- **Voice Soundboard:** `http://127.0.0.1:8765/soundboard.html` — preview all binary milestone callouts (`64` → `512`), record-break cheers, and fall yells.
- **Test Explosion Mode:** Append `?explodeProb=1` (e.g. `http://127.0.0.1:8765/?explodeProb=1`) to trigger the constituent-parts explosion on every fall instead of the default `10%` chance.

### Controls

| Input | Action |
| --- | --- |
| **Drag** | Orbit camera around the juggler |
| **Shift + Drag** (or Right-Drag) | Strafe camera in screen plane |
| **Scroll / Pinch** | Zoom in / out |
| **`W` `A` `S` `D`** | Launch medicine ball from Front / Left / Back / Right |
| **`Space`** | Hurl medicine ball straight along where the camera is pointing |
| **`P`** | Pause / Resume simulation |
| **`M`** | Mute / Unmute audio |
| **`R`** | Reset episode with a fresh random seed |

---

## Training & Exporting (Python)

Requires Python `3.11–3.12` (see [`pyproject.toml`](pyproject.toml)):

```bash
pip install -e .
```

Key training and export entry points:

- `robot_juggler/train_role_teacher.py` — PPO training for the privileged role-invariant teacher.
- `robot_juggler/train_role_student.py` — DAgger distillation + Asymmetric PPO fine-tuning for the onboard stereo student (`RoleStudentAC`).
- `robot_juggler/eval.py` — Evaluation and video rendering utilities.
- `scripts/export_browser_assets.py` — Exports a PyTorch checkpoint into `web/assets/policy_fp32.bin`, `policy_manifest.json`, `scene.xml`, and STL meshes.

---

## Repository Layout

```text
robot-juggler/
├── docs/
│   └── web_ui.png                # Live web studio screenshot
├── robot_juggler/
│   ├── env.py                    # MuJoCo Unitree G1 5-ball juggling environment
│   ├── model_builder.py          # Scene XML & wide-baseline stereo rig builder
│   ├── role_student.py           # OnboardStereoFrontend + GRU tracker + RoleStudentAC
│   ├── train_role_teacher.py     # Privileged teacher PPO trainer
│   ├── train_role_student.py     # Onboard stereo student DAgger + Asymmetric PPO trainer
│   └── eval.py                   # Policy evaluation
├── scripts/
│   └── export_browser_assets.py  # PyTorch -> static browser FP32 asset exporter
├── web/
│   ├── index.html                # Main 3D juggling studio
│   ├── soundboard.html           # Interactive voice line soundboard
│   ├── styles.css                # Studio HUD & dock styling
│   ├── js/                       # MuJoCo WASM env, stereo cam, JS policy, renderer, audio
│   ├── assets/                   # FP32 weights, scene XML, STL meshes, voice MP3s
│   └── vendor/                   # Three.js, STLLoader, MuJoCo 4.0.1 WASM
├── pyproject.toml
└── README.md
```
