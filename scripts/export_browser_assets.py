"""Export standalone static browser assets for 100% client-side Unitree G1 5-ball stereo juggling.

Outputs into `web/assets/`:
  - `policy_fp32.bin`       (13.0 MB exact FP32 inference weights for RoleStudentAC)
  - `policy_manifest.json`  (tensor layout, env constants, STL file list)
  - `scene.xml`             (Unitree G1 5-ball wide-baseline stereo MuJoCo XML)
  - `meshes/*.STL`          (49 Unitree G1 STL meshes, shared by MuJoCo WASM + Three.js)

Also writes `/tmp/policy_golden_test.json` for automated Node.js bit-parity verification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from robot_juggler.env import G1JugglingEnv
from robot_juggler.role_student import DEFAULT_BINOC_XML, RoleStudentAC

CKPT_PATH = REPO_ROOT / "runs/g1_rolestudent_5ball_bodyimpact_dagger_v2/checkpoints/best_stage3.pt"
XML_PATH = REPO_ROOT / DEFAULT_BINOC_XML
SRC_MESH_DIR = REPO_ROOT / "assets/mujoco_menagerie/unitree_g1/assets"
OUT_DIR = REPO_ROOT / "web/assets"

EXPORT_TENSORS = [
    "tracker.torso_rel_pelvis",
    "tracker.in_rms.mean",
    "tracker.in_rms.var",
    "tracker.enc.0.weight",
    "tracker.enc.0.bias",
    "tracker.enc.1.weight",
    "tracker.enc.1.bias",
    "tracker.enc.3.weight",
    "tracker.enc.3.bias",
    "tracker.enc.4.weight",
    "tracker.enc.4.bias",
    "tracker.gru.weight_ih_l0",
    "tracker.gru.weight_hh_l0",
    "tracker.gru.bias_ih_l0",
    "tracker.gru.bias_hh_l0",
    "tracker.gru.weight_ih_l1",
    "tracker.gru.weight_hh_l1",
    "tracker.gru.bias_ih_l1",
    "tracker.gru.bias_hh_l1",
    "tracker.body_head.0.weight",
    "tracker.body_head.0.bias",
    "tracker.body_head.1.weight",
    "tracker.body_head.1.bias",
    "tracker.body_head.3.weight",
    "tracker.body_head.3.bias",
    "tracker.body_head.4.weight",
    "tracker.body_head.4.bias",
    "tracker.body_head.6.weight",
    "tracker.body_head.6.bias",
    "tracker.ball_head.0.weight",
    "tracker.ball_head.0.bias",
    "tracker.ball_head.1.weight",
    "tracker.ball_head.1.bias",
    "tracker.ball_head.3.weight",
    "tracker.ball_head.3.bias",
    "tracker.ball_head.4.weight",
    "tracker.ball_head.4.bias",
    "tracker.ball_head.6.weight",
    "tracker.ball_head.6.bias",
    "role_rms.mean",
    "role_rms.var",
    "actor_net.0.weight",
    "actor_net.0.bias",
    "actor_net.1.weight",
    "actor_net.1.bias",
    "actor_net.3.weight",
    "actor_net.3.bias",
    "actor_net.4.weight",
    "actor_net.4.bias",
    "actor_net.6.weight",
    "actor_net.6.bias",
    "actor_net.7.weight",
    "actor_net.7.bias",
    "actor_net.9.weight",
    "actor_net.9.bias",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RoleStudentAC checkpoint to standalone browser assets.")
    parser.add_argument("--ckpt", type=str, default=str(CKPT_PATH), help="Path to RoleStudentAC .pt checkpoint")
    args = parser.parse_args()
    ckpt_path = Path(args.ckpt)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mesh_out = OUT_DIR / "meshes"
    mesh_out.mkdir(parents=True, exist_ok=True)

    # 1. Copy XML and all referenced STL files
    shutil.copy2(XML_PATH, OUT_DIR / "scene.xml")
    tree = ET.parse(XML_PATH)
    mesh_map: dict[str, str] = {}
    stl_files: list[str] = []
    for el in tree.findall(".//mesh"):
        f = el.attrib.get("file", "")
        if not f:
            continue
        fname = Path(f).name
        mname = el.attrib.get("name") or Path(f).stem
        mesh_map[mname] = fname
        if fname not in stl_files:
            stl_files.append(fname)
            shutil.copy2(SRC_MESH_DIR / fname, mesh_out / fname)

    # 2. Extract exact env constants (render_vision=False works offline/sandboxed!)
    env = G1JugglingEnv(
        stage=3,
        img_size=256,
        render_vision=False,
        xml_path=XML_PATH,
        med_ball_mass=3.2,
        seed=2504,
    )

    # 3. Pack exact FP32 RoleStudentAC inference weights
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    print(f"Loading checkpoint: {ckpt_path}")
    sd = ck["model"]
    img_size = int(ck.get("img_size", 256))

    chunks: list[np.ndarray] = []
    tensor_info: dict[str, dict] = {}
    float_offset = 0
    for k in EXPORT_TENSORS:
        arr = sd[k].detach().cpu().contiguous().numpy().astype("<f4", copy=False)
        tensor_info[k] = {
            "offset": float_offset,
            "length": int(arr.size),
            "shape": [int(d) for d in arr.shape],
        }
        chunks.append(arr.reshape(-1))
        float_offset += int(arr.size)

    flat = np.concatenate(chunks, axis=0)
    bin_path = OUT_DIR / "policy_fp32.bin"
    flat.tofile(bin_path)

    manifest = {
        "imgSize": img_size,
        "fovyDeg": 148.0,
        "ipdM": 0.156,
        "totalFloats": float_offset,
        "bytes": int(bin_path.stat().st_size),
        "tensors": tensor_info,
        "stlFiles": stl_files,
        "meshNameToFile": mesh_map,
        "env": {
            "initPelvisZ": float(env._init_pelvis_z),
            "robotJointNames": list(env._robot_joint_names),
            "readyQposRobot": [float(x) for x in env._ready_qpos_robot],
            "actuatorNames": list(env._actuator_names),
            "readyCtrl": [float(x) for x in env._ready_ctrl],
            "directJointNames": list(env._direct_joint_names),
            "directReady": [float(x) for x in env._direct_ready],
            "directScales": [float(x) for x in env._direct_scales],
            "leftHandJoints": list(env.LEFT_HAND_JOINTS),
            "rightHandJoints": list(env.RIGHT_HAND_JOINTS),
            "imuSensors": [
                "imu-torso-angular-velocity",
                "imu-torso-linear-acceleration",
                "imu-pelvis-angular-velocity",
                "imu-pelvis-linear-acceleration",
            ],
            "touchSensors": [
                f"touch_{side}_{part}"
                for side in ("left", "right")
                for part in ("palm", "thumb", "index", "middle")
            ],
        },
    }
    manifest_path = OUT_DIR / "policy_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Exported {bin_path} ({bin_path.stat().st_size / 1e6:.2f} MB, {float_offset:,} floats)")
    print(f"Exported {manifest_path} + {len(stl_files)} STL meshes into {mesh_out}")

    # 4. Generate 3-step golden parity test vector for Node.js verification
    torch.set_num_threads(1)
    model = RoleStudentAC(env.proprio_dim, env.action_dim, 340, img_size=img_size)
    model.load_state_dict(sd)
    model.eval()

    rng = np.random.default_rng(12345)
    h = model.init_hidden(1, torch.device("cpu"))
    golden_steps = []
    for step_i in range(3):
        # Create synthetic 256x256 stereo pair with crisp colored blobs at known positions
        vis = np.full((6, img_size, img_size), 180, dtype=np.uint8)
        blobs = [
            # (r, g, b, cy, cxL, cxR, rad)
            (235, 38, 38, 90 + step_i * 5, 140, 110, 8),   # red
            (242, 204, 25, 130 - step_i * 4, 165, 130, 8), # yellow
            (30, 128, 242, 70 + step_i * 3, 125, 98, 7),   # blue
            (25, 224, 71, 150 + step_i * 2, 115, 86, 8),   # green
            (240, 46, 199, 105 - step_i * 2, 155, 122, 8), # magenta
            (158, 25, 217, 175, 180, 145, 12),             # purple medball
        ]
        yy, xx = np.ogrid[:img_size, :img_size]
        for r, g, b, cy, cx_l, cx_r, rad in blobs:
            ml = (xx - cx_l) ** 2 + (yy - cy) ** 2 <= rad * rad
            mr = (xx - cx_r) ** 2 + (yy - cy) ** 2 <= rad * rad
            vis[0][ml], vis[1][ml], vis[2][ml] = r, g, b
            vis[3][mr], vis[4][mr], vis[5][mr] = r, g, b

        proprio = rng.normal(0.0, 0.25, size=(env.proprio_dim,)).astype(np.float32)
        with torch.no_grad():
            vis_t = torch.from_numpy(vis).unsqueeze(0)
            prop_t = torch.from_numpy(proprio).unsqueeze(0)
            stereo_t = model.tracker.frontend(vis_t, prop_t)
            role_obs, h, body_p, ball_p = model.tracker.step_stereo_to_role_obs(stereo_t, prop_t, h)
            act = model.actor_net(model.role_rms.normalize(role_obs))
        golden_steps.append(
            {
                "blobs": blobs,
                "proprio": proprio.tolist(),
                "stereo": stereo_t.squeeze(0).tolist(),
                "body_p": body_p.squeeze(0).tolist(),
                "ball_p": ball_p.squeeze(0).tolist(),
                "role_obs": role_obs.squeeze(0).tolist(),
                "action": act.squeeze(0).tolist(),
            }
        )

    golden_path = Path("/tmp/policy_golden_test.json")
    golden_path.write_text(json.dumps({"imgSize": img_size, "steps": golden_steps}))
    print(f"Wrote golden parity test to {golden_path}")


if __name__ == "__main__":
    main()
