"""Build the Unitree G1 + Dex3-1 juggling MJCF scene from MuJoCo Menagerie.

Preserves all real Unitree G1 link masses, inertias, joint ranges, and motor
torque limits (`forcerange`) from `google-deepmind/mujoco_menagerie/unitree_g1`,
while adding:
  - Realistic sim-to-real PD actuator gains (from MuJoCo Playground g1_mjx)
  - 2-DoF articulated pan-tilt neck/head with stereo RGB eyes (6.3 cm IPD)
  - 8 tactile <touch> sensors (palm + 3 fingertips per hand)
  - 3 realistic 67 mm, 120 g juggling balls (low-bounce beanbag contact physics)
  - Tuned `juggle_ready` standing keyframe (palms up, athletic stance)
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
MENAGERIE_G1_DIR = REPO_ROOT / "assets" / "mujoco_menagerie" / "unitree_g1"
GENERATED_SCENE_PATH = REPO_ROOT / "assets" / "g1_juggling.xml"

# Juggling ball physical specs (standard adult beanbag juggling ball)
BALL_RADIUS = 0.0335  # 67 mm diameter
BALL_MASS = 0.120     # 120 g
MED_BALL_RADIUS = 0.11  # 220 mm diameter medicine ball
MED_BALL_MASS = 1.0     # 1.0 kg default light medicine ball (scaled dynamically in env)
BALL_COLORS = [
    ("ball_red", "0.92 0.15 0.15 1"),
    ("ball_yellow", "0.95 0.80 0.10 1"),
    ("ball_blue", "0.12 0.50 0.95 1"),
    ("ball_green", "0.10 0.88 0.28 1"),
    ("ball_magenta", "0.94 0.18 0.78 1"),
]

# Actuator PD gains (tuned from MuJoCo Playground g1_mjx + Dex3-1 hand specs)
def _actuator_gains(joint_name: str) -> tuple[float, float, float]:
    """Return (kp, kv, armature) for a given G1 joint."""
    if "ankle" in joint_name:
        return (100.0, 6.0, 0.00722)
    if "hip_roll" in joint_name or "knee" in joint_name:
        return (180.0, 8.0, 0.0251)
    if "hip" in joint_name or "waist_yaw" in joint_name:
        return (160.0, 7.0, 0.01018)
    if "waist" in joint_name:
        return (100.0, 4.0, 0.00722)
    if "shoulder" in joint_name or "elbow" in joint_name:
        return (55.0, 2.2, 0.00361)
    if "wrist_roll" in joint_name:
        return (25.0, 1.2, 0.00361)
    if "wrist" in joint_name:
        return (18.0, 0.9, 0.00425)
    if "hand" in joint_name:
        return (8.0, 0.35, 0.001)
    if "neck" in joint_name:
        return (15.0, 1.0, 0.002)
    return (75.0, 2.5, 0.01)


def build_g1_juggling_xml(
    output_path: Path = GENERATED_SCENE_PATH,
    eye_fovy: float = 105.0,
    eye_ipd: float = 0.063,
    num_balls: int = 3,
) -> Path:
    """Generate the complete Unitree G1 juggling scene MJCF."""
    src_xml = MENAGERIE_G1_DIR / "g1_with_hands.xml"
    if not src_xml.exists():
        raise FileNotFoundError(
            f"Missing Unitree G1 asset at {src_xml}. "
            "Run sparse checkout of google-deepmind/mujoco_menagerie first."
        )

    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.attrib["model"] = "unitree_g1_juggling_scene"

    # Point meshdir to menagerie G1 assets relative to output_path.parent
    rel_meshdir = Path(
        MENAGERIE_G1_DIR / "assets"
    ).relative_to(output_path.parent)
    compiler = root.find("compiler")
    assert compiler is not None
    compiler.attrib["meshdir"] = str(rel_meshdir)

    # Physics options: 500 Hz (dt=0.002) for crisp ball-hand impacts
    option = root.find("option")
    assert option is not None
    option.attrib["timestep"] = "0.002"
    option.attrib["integrator"] = "implicitfast"
    option.attrib["iterations"] = "25"
    option.attrib["ls_iterations"] = "15"
    option.attrib["gravity"] = "0 0 -9.81"

    # Visual & studio rendering settings (keep extent=2.5 & znear=0.005 -> 1.25cm near clip so balls never clip!)
    statistic = ET.Element("statistic", extent="2.5", center="0.3 0 1.0")
    root.insert(2, statistic)

    visual = ET.Element("visual")
    ET.SubElement(
        visual,
        "headlight",
        diffuse="0.65 0.65 0.65",
        ambient="0.42 0.42 0.42",
        specular="0.25 0.25 0.25",
    )
    ET.SubElement(visual, "rgba", haze="0.15 0.2 0.25 1")
    ET.SubElement(visual, "map", znear="0.005", zfar="30")
    ET.SubElement(visual, "global", azimuth="140", elevation="-15", offwidth="640", offheight="480")
    ET.SubElement(visual, "quality", shadowsize="2048")
    root.insert(3, visual)

    # Tune default class: keep realistic joint friction & contact params
    default_g1 = root.find("./default/default[@class='g1']")
    assert default_g1 is not None
    jnt_def = default_g1.find("joint")
    if jnt_def is not None:
        jnt_def.attrib["frictionloss"] = "0.1"
        jnt_def.attrib["damping"] = "0.05"
    pos_def = default_g1.find("position")
    if pos_def is not None:
        pos_def.attrib.pop("dampratio", None)
        pos_def.attrib["kp"] = "75"
        pos_def.attrib["kv"] = "2.5"
        pos_def.attrib["inheritrange"] = "1"

    # Slightly increase foot friction & contact stability for solid standing
    foot_def = default_g1.find("./default[@class='collision']/default[@class='foot']/geom")
    if foot_def is not None:
        foot_def.attrib["friction"] = "1.0 0.01 0.002"
        foot_def.attrib["solref"] = "0.008 1"
        foot_def.attrib["size"] = "0.008"

    # Add scene textures & materials to <asset>
    asset = root.find("asset")
    assert asset is not None
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.82 0.86 0.90",
        rgb2="0.45 0.50 0.56",
        width="256",
        height="1536",
    )
    ET.SubElement(
        asset,
        "texture",
        type="2d",
        name="groundplane",
        builtin="checker",
        mark="edge",
        rgb1="0.28 0.31 0.35",
        rgb2="0.22 0.25 0.29",
        markrgb="0.55 0.58 0.62",
        width="300",
        height="300",
    )
    ET.SubElement(
        asset,
        "material",
        name="groundplane",
        texture="groundplane",
        texuniform="true",
        texrepeat="6 6",
        reflectance="0.08",
    )
    ET.SubElement(asset, "material", name="backdrop_mat", rgba="0.86 0.88 0.90 1", specular="0.05")
    for mat_name, rgba in BALL_COLORS:
        ET.SubElement(asset, "material", name=mat_name, rgba=rgba, specular="0.25", shininess="0.3")

    # Add studio floor, lights, backdrop wall, and external evaluation cameras to <worldbody>
    worldbody = root.find("worldbody")
    assert worldbody is not None
    worldbody.insert(
        0,
        ET.Element("light", pos="1.5 0.5 3.5", dir="-0.3 -0.1 -1", directional="true", diffuse="0.8 0.8 0.8"),
    )
    worldbody.insert(
        1,
        ET.Element("light", pos="0.4 0.0 0.3", dir="0 0 1", directional="false", diffuse="0.35 0.35 0.35"),
    )
    worldbody.insert(
        2,
        ET.Element(
            "geom",
            name="floor",
            size="0 0 0.05",
            type="plane",
            material="groundplane",
            friction="1.0 0.01 0.002",
            solref="0.01 1",
        ),
    )
    # External cameras (ONLY for rendering evaluation videos — NEVER fed to the actor!)
    worldbody.insert(
        3,
        ET.Element(
            "camera",
            name="eval_front",
            pos="1.95 -0.55 1.18",
            xyaxes="0.28 0.96 0 -0.10 0.03 0.99",
            fovy="50",
        ),
    )
    worldbody.insert(
        4,
        ET.Element(
            "camera",
            name="eval_side",
            pos="0.45 -1.85 1.15",
            xyaxes="1 0 0 0 0.08 0.997",
            fovy="50",
        ),
    )

    # 1. Convert rigid head_link geoms on torso_link into an articulated 2-DoF pan-tilt neck/head
    torso = worldbody.find(".//body[@name='torso_link']")
    assert torso is not None
    # Split 1.0 kg off torso_link (7.818 -> 6.818) for articulated head so total mass is unchanged
    torso_inertial = torso.find("inertial")
    assert torso_inertial is not None
    torso_inertial.attrib["mass"] = "6.818"

    head_geoms = []
    for geom in list(torso.findall("geom")):
        if geom.attrib.get("mesh") == "head_link":
            head_geoms.append(copy.deepcopy(geom))
            torso.remove(geom)

    # Neck pivot at base of head in torso_link frame: pos=(0.0039635, 0, 0.29)
    neck_yaw_body = ET.SubElement(torso, "body", name="neck_yaw_link", pos="0.0039635 0 0.29")
    ET.SubElement(
        neck_yaw_body,
        "inertial",
        pos="0 0 0.01",
        mass="0.15",
        diaginertia="0.0002 0.0002 0.0002",
    )
    ET.SubElement(
        neck_yaw_body,
        "joint",
        name="neck_yaw_joint",
        axis="0 0 1",
        range="-1.05 1.05",
        armature="0.002",
    )
    head_body = ET.SubElement(neck_yaw_body, "body", name="head_link", pos="0 0 0.02")
    ET.SubElement(
        head_body,
        "inertial",
        pos="0 0 0.075",
        mass="0.85",
        diaginertia="0.0035 0.0035 0.0028",
    )
    ET.SubElement(
        head_body,
        "joint",
        name="neck_pitch_joint",
        axis="0 1 0",
        range="-0.85 0.95",
        armature="0.002",
    )
    # Reattach original head_link STL meshes shifted by -(0.0039635, 0, 0.31) so visual aligns identically
    for hg in head_geoms:
        hg.attrib["pos"] = "0 0 -0.354"
        head_body.append(hg)

    # Stereo RGB cameras ("eyes") mounted cleanly on front of G1 visor (max visor x=0.080m)
    # Looking forward (+X), up (+Z); configurable IPD (default 6.3cm human) and fovy (default 105 deg)
    half_ipd = 0.5 * float(eye_ipd)
    fovy_str = f"{float(eye_fovy):.1f}"
    ET.SubElement(
        head_body,
        "camera",
        name="left_eye",
        pos=f"0.084 {half_ipd:.4f} 0.085",
        xyaxes="0 -1 0 0 0 1",
        fovy=fovy_str,
    )
    ET.SubElement(
        head_body,
        "camera",
        name="right_eye",
        pos=f"0.084 {-half_ipd:.4f} 0.085",
        xyaxes="0 -1 0 0 0 1",
        fovy=fovy_str,
    )
    # Small visual lens dots on front visor so third-person viewer shows gaze direction
    ET.SubElement(
        head_body,
        "site",
        name="left_eye_site",
        pos=f"0.079 {half_ipd:.4f} 0.085",
        size="0.006",
        rgba="0.1 0.85 1.0 1",
        group="1",
    )
    ET.SubElement(
        head_body,
        "site",
        name="right_eye_site",
        pos=f"0.079 {-half_ipd:.4f} 0.085",
        size="0.006",
        rgba="0.1 0.85 1.0 1",
        group="1",
    )

    # 2. Add tactile <touch> sensor sites + palm reference sites on both Dex3-1 hands
    # Also tune hand collision friction so balls can be gripped/cradled cleanly without slipping artificially
    for side, y_sign in (("left", -1.0), ("right", 1.0)):
        wrist_body = worldbody.find(f".//body[@name='{side}_wrist_yaw_link']")
        assert wrist_body is not None
        # Improve hand contact friction & damping on palm + fingers
        for g in wrist_body.findall(".//geom[@class='collision']"):
            g.attrib["friction"] = "1.0 0.015 0.003"
            g.attrib["solref"] = "0.015 1.0"
            g.attrib["condim"] = "4"

        # Palm center site (used both for touch sensing and critic/reward reference)
        ET.SubElement(
            wrist_body,
            "site",
            name=f"{side}_palm_center",
            pos=f"0.095 {y_sign * 0.035:.4f} 0.0",
            size="0.012",
            rgba="0.2 0.9 0.2 0.5",
            group="5",
        )
        ET.SubElement(
            wrist_body,
            "site",
            name=f"{side}_palm_touch",
            type="box",
            pos=f"0.088 {y_sign * 0.012:.4f} 0.0",
            size="0.040 0.024 0.042",
            rgba="0.2 0.9 0.2 0.2",
            group="5",
        )

        # Fingertip touch sites
        thumb_tip = wrist_body.find(f".//body[@name='{side}_hand_thumb_2_link']")
        index_tip = wrist_body.find(f".//body[@name='{side}_hand_index_1_link']")
        middle_tip = wrist_body.find(f".//body[@name='{side}_hand_middle_1_link']")
        assert thumb_tip is not None and index_tip is not None and middle_tip is not None
        ET.SubElement(
            thumb_tip,
            "site",
            name=f"{side}_thumb_touch",
            type="sphere",
            pos=f"0 {y_sign * 0.025:.4f} 0",
            size="0.024",
            group="5",
        )
        ET.SubElement(
            index_tip,
            "site",
            name=f"{side}_index_touch",
            type="sphere",
            pos="0.025 0 0",
            size="0.024",
            group="5",
        )
        ET.SubElement(
            middle_tip,
            "site",
            name=f"{side}_middle_touch",
            type="sphere",
            pos="0.025 0 0",
            size="0.024",
            group="5",
        )

    # 3. Update joint armatures and actuator gains, and add neck actuators
    for jnt in root.findall(".//joint"):
        jname = jnt.attrib.get("name", "")
        if jname:
            _, _, arm = _actuator_gains(jname)
            jnt.attrib["armature"] = f"{arm}"

    actuator = root.find("actuator")
    assert actuator is not None
    for act in actuator.findall("position"):
        jname = act.attrib["joint"]
        kp, kv, _ = _actuator_gains(jname)
        act.attrib["kp"] = f"{kp}"
        act.attrib["kv"] = f"{kv}"

    # Add neck yaw & pitch actuators (realistic small head servos, ±5 Nm)
    kp_n, kv_n, _ = _actuator_gains("neck_yaw_joint")
    ET.SubElement(
        actuator,
        "position",
        **{
            "class": "g1",
            "name": "neck_yaw_joint",
            "joint": "neck_yaw_joint",
            "kp": f"{kp_n}",
            "kv": f"{kv_n}",
            "forcerange": "-5 5",
        },
    )
    ET.SubElement(
        actuator,
        "position",
        **{
            "class": "g1",
            "name": "neck_pitch_joint",
            "joint": "neck_pitch_joint",
            "kp": f"{kp_n}",
            "kv": f"{kv_n}",
            "forcerange": "-5 5",
        },
    )

    # 4. Add tactile <touch> sensors to <sensor>
    sensor = root.find("sensor")
    assert sensor is not None
    for side in ("left", "right"):
        for part in ("palm", "thumb", "index", "middle"):
            ET.SubElement(
                sensor,
                "touch",
                name=f"touch_{side}_{part}",
                site=f"{side}_{part}_touch",
                noise="0.05",
            )

    # 5. Add realistic juggling balls (3 or 5) to <worldbody>
    # Low-bounce beanbag contact dynamics: solref="0.02 1.0" (critically damped), friction=0.9
    ball_init_positions = [
        (0.28, -0.20, 0.88),  # ball 0 (red)
        (0.28, 0.20, 0.88),   # ball 1 (yellow)
        (0.32, -0.20, 0.96),  # ball 2 (blue)
        (0.32, 0.20, 0.96),   # ball 3 (green)
        (0.30, 0.00, 1.35),   # ball 4 (magenta)
    ]
    n_balls = max(1, min(int(num_balls), len(BALL_COLORS)))
    for i in range(n_balls):
        mat_name, _ = BALL_COLORS[i]
        bx, by, bz = ball_init_positions[i]
        ball_body = ET.SubElement(worldbody, "body", name=f"ball_{i}", pos=f"{bx} {by} {bz}")
        ET.SubElement(ball_body, "freejoint", name=f"ball_{i}_joint")
        ET.SubElement(
            ball_body,
            "geom",
            name=f"ball_{i}_geom",
            type="sphere",
            size=f"{BALL_RADIUS}",
            mass=f"{BALL_MASS}",
            material=mat_name,
            friction="0.9 0.015 0.003",
            solref="0.02 1.0",
            solimp="0.9 0.95 0.001",
            condim="4",
        )

    # 6. Add physical medicine ball (parked far off-camera when inactive!)
    med_body = ET.SubElement(worldbody, "body", name="med_ball", pos=f"30.0 -30.0 {MED_BALL_RADIUS}")
    ET.SubElement(med_body, "freejoint", name="med_ball_joint")
    ET.SubElement(
        med_body,
        "geom",
        name="med_ball_geom",
        type="sphere",
        size=f"{MED_BALL_RADIUS}",
        mass=f"{MED_BALL_MASS}",
        rgba="0.62 0.10 0.85 1",
        friction="0.7 0.01 0.002",
        solref="0.018 0.65",
        solimp="0.9 0.95 0.001",
        condim="3",
    )
    # Visual white equator band (non-colliding) so spin & orientation are crisp on video
    ET.SubElement(
        med_body,
        "geom",
        name="med_ball_stripe",
        type="cylinder",
        size=f"{MED_BALL_RADIUS + 0.001:.4f} 0.014",
        rgba="0.95 0.95 0.98 1",
        contype="0",
        conaffinity="0",
        mass="0",
    )

    # Exclude adjacent parent-grandchild collision between torso collar and articulated head_link
    # AND exclude medicine ball from colliding with the 3 juggling balls and the robot's lower arms/hands
    # (torso, pelvis, waist, shoulders/upper arms, hips, thighs, knees, ankles, head all take full impacts!)
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    ET.SubElement(contact, "exclude", body1="torso_link", body2="head_link")
    for i in range(n_balls):
        ET.SubElement(contact, "exclude", body1="med_ball", body2=f"ball_{i}")
    lower_arm_suffixes = (
        "elbow_link",
        "wrist_roll_link",
        "wrist_pitch_link",
        "wrist_yaw_link",
        "hand_thumb_0_link",
        "hand_thumb_1_link",
        "hand_thumb_2_link",
        "hand_middle_0_link",
        "hand_middle_1_link",
        "hand_index_0_link",
        "hand_index_1_link",
    )
    for side in ("left", "right"):
        for suf in lower_arm_suffixes:
            ET.SubElement(contact, "exclude", body1="med_ball", body2=f"{side}_{suf}")

    # Remove stale keyframe (will compute exact juggling-ready pose dynamically and write cleanly)
    old_kf = root.find("keyframe")
    if old_kf is not None:
        root.remove(old_kf)

    ET.indent(tree, space="  ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_path, encoding="utf-8", xml_declaration=False)
    return output_path


def get_juggle_ready_joint_targets() -> dict[str, float]:
    """Return a balanced athletic standing pose with forearms forward and palms facing UP."""
    return {
        # Balanced athletic standing stance (COM centered over feet when arms are held forward)
        "left_hip_pitch_joint": -0.22,
        "left_hip_roll_joint": 0.02,
        "left_hip_yaw_joint": 0.0,
        "left_knee_joint": 0.44,
        "left_ankle_pitch_joint": -0.165,
        "left_ankle_roll_joint": -0.02,
        "right_hip_pitch_joint": -0.22,
        "right_hip_roll_joint": -0.02,
        "right_hip_yaw_joint": 0.0,
        "right_knee_joint": 0.44,
        "right_ankle_pitch_joint": -0.165,
        "right_ankle_roll_joint": 0.02,
        # Upright waist (slight rearward counter-lean to balance forward forearms)
        "waist_yaw_joint": 0.0,
        "waist_roll_joint": 0.0,
        "waist_pitch_joint": -0.04,
        # Left arm: comfortably forward (~30 cm in front of torso), palm facing UP (-pi/2 roll)
        "left_shoulder_pitch_joint": -0.05,
        "left_shoulder_roll_joint": 0.16,
        "left_shoulder_yaw_joint": 0.05,
        "left_elbow_joint": 0.32,
        "left_wrist_roll_joint": -math.pi / 2.0,
        "left_wrist_pitch_joint": 0.0,
        "left_wrist_yaw_joint": 0.0,
        # Left Dex3-1 hand: open-thumb triangular catching pocket
        "left_hand_thumb_0_joint": 0.0,
        "left_hand_thumb_1_joint": -0.60,
        "left_hand_thumb_2_joint": 0.15,
        "left_hand_middle_0_joint": -0.45,
        "left_hand_middle_1_joint": -0.55,
        "left_hand_index_0_joint": -0.45,
        "left_hand_index_1_joint": -0.55,
        # Right arm: symmetric, palm facing UP (+pi/2 roll)
        "right_shoulder_pitch_joint": -0.05,
        "right_shoulder_roll_joint": -0.16,
        "right_shoulder_yaw_joint": -0.05,
        "right_elbow_joint": 0.32,
        "right_wrist_roll_joint": math.pi / 2.0,
        "right_wrist_pitch_joint": 0.0,
        "right_wrist_yaw_joint": 0.0,
        # Right Dex3-1 hand: open-thumb triangular catching pocket
        "right_hand_thumb_0_joint": 0.0,
        "right_hand_thumb_1_joint": 0.60,
        "right_hand_thumb_2_joint": -0.15,
        "right_hand_middle_0_joint": 0.45,
        "right_hand_middle_1_joint": 0.55,
        "right_hand_index_0_joint": 0.45,
        "right_hand_index_1_joint": 0.55,
        # Head: pitched ~7 deg down so BOTH hands (lower peripheral) and full 1.55m apex are visible simultaneously!
        "neck_yaw_joint": 0.0,
        "neck_pitch_joint": 0.12,
    }


if __name__ == "__main__":
    path = build_g1_juggling_xml()
    print(f"Generated {path}")
