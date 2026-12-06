/**
 * Pure client-side Unitree G1 5-ball juggling environment wrapping official
 * Google DeepMind `@mujoco/mujoco@4.0.1` WebAssembly (`500 Hz` physics, `50 Hz` control).
 *
 * Matches `robot_juggler/env.py` Stage-3 5-ball cascade physics, 20 ms actuator
 * latency + low-pass filter, 360-deg medicine ball launcher, exact contact-force
 * impulse integration (`DoubleBuffer`), and strict catch/throw/drop detection.
 */

export const BALL_RADIUS = 0.0335;
export const MED_BALL_RADIUS = 0.12;

class SeededRNG {
  constructor(seed = 2504) {
    this.state = (seed >>> 0) || 1;
    this._spare = null;
  }

  next() {
    // Mulberry32 deterministic PRNG
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  uniform(lo, hi) {
    return lo + (hi - lo) * this.next();
  }

  normal(mean = 0.0, std = 1.0) {
    if (this._spare !== null) {
      const z = this._spare;
      this._spare = null;
      return mean + std * z;
    }
    let u = 0, v = 0;
    while (u <= 1e-12) u = this.next();
    v = this.next();
    const r = Math.sqrt(-2.0 * Math.log(u));
    const th = 2.0 * Math.PI * v;
    this._spare = r * Math.sin(th);
    return mean + std * r * Math.cos(th);
  }

  permutation(arr) {
    const out = arr.slice();
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(this.next() * (i + 1));
      const tmp = out[i];
      out[i] = out[j];
      out[j] = tmp;
    }
    return out;
  }
}

function qconj(q) {
  return [q[0], -q[1], -q[2], -q[3]];
}

function qmul(a, b) {
  const [w1, x1, y1, z1] = a;
  const [w2, x2, y2, z2] = b;
  return [
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ];
}

function qrot(q, v) {
  const [qw, qx, qy, qz] = q;
  const [vx, vy, vz] = v;
  const tx = 2.0 * (qy * vz - qz * vy);
  const ty = 2.0 * (qz * vx - qx * vz);
  const tz = 2.0 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function makeBallTrack() {
  return {
    active: false,
    inHand: -1,
    lastHand: -1,
    airborneTime: 0.0,
    dwellTime: 0.0,
    flightMaxZ: 0.0,
    bestAirborneZ: 0.92,
    bestCrossProg: 0.0,
    crossedMidline: false,
    throwRewarded: false,
    validCascadeThrow: false,
    apexRewarded: false,
    pendingCatchCredit: false,
    targetHand: -1,
  };
}

export class G1WasmEnv {
  /**
   * @param {object} mj - Loaded `@mujoco/mujoco` WASM module
   * @param {object} manifest - Loaded `policy_manifest.json`
   * @param {string} xmlText - Contents of `scene.xml`
   * @param {Map<string, Uint8Array>} stlBytesMap - Filename -> raw STL bytes
   */
  constructor(mj, manifest, xmlText, stlBytesMap) {
    this.mj = mj;
    this.manifest = manifest;
    this.envCfg = manifest.env;
    this.frameSkip = 10; // 500 Hz physics / 10 = 50 Hz control
    this.dt = 0.02;
    this.maxSteps = 6000; // 120 seconds
    this.sensorNoise = true;
    this.respawnOnDrop = true;
    this.medBallMass = 1.0;
    this.medBallInterval = [1.1, 1.7];
    this.autoMed = true;
    this.explodeProb = 0.10; // 10% chance a fallen robot explodes 1.0s after hitting the floor

    // Write XML + 49 STL meshes into Emscripten virtual filesystem
    try { mj.FS.mkdir('/working'); } catch (_) {}
    try { mj.FS.mkdir('/working/mujoco_menagerie'); } catch (_) {}
    try { mj.FS.mkdir('/working/mujoco_menagerie/unitree_g1'); } catch (_) {}
    try { mj.FS.mkdir('/working/mujoco_menagerie/unitree_g1/assets'); } catch (_) {}

    for (const [fname, bytes] of stlBytesMap.entries()) {
      mj.FS.writeFile('/working/mujoco_menagerie/unitree_g1/assets/' + fname, bytes);
    }
    mj.FS.writeFile('/working/scene.xml', xmlText);

    this.model = mj.MjModel.mj_loadXML('/working/scene.xml');
    this.data = new mj.MjData(this.model);
    this._cforceBuf = new mj.DoubleBuffer(6);

    this._indexModel();
    this._initPelvisZ = this.envCfg.initPelvisZ;
    this._readyQposRobot = new Float64Array(this.envCfg.readyQposRobot);
    this._readyCtrl = new Float64Array(this.envCfg.readyCtrl);
    this._directReady = new Float64Array(this.envCfg.directReady);
    this._directScales = new Float64Array(this.envCfg.directScales);
    this.nDirect = this._directReady.length;
    this.actionDim = this.nDirect + 4;
    this.proprioDim = this._robotQposIds.length * 2 + 12 + 8 + this.actionDim;

    // Apply default med ball mass cleanly via scratch MjData
    this.setMedMass(this.medBallMass);

    // Pre-allocated runtime buffers
    this._prevAction = new Float32Array(this.actionDim);
    this._delayedCtrl = new Float64Array(this.model.nu);
    this._filteredCtrl = new Float64Array(this.model.nu);
    this._ctrlTmp = new Float64Array(this.model.nu);
    this._proprio = new Float32Array(this.proprioDim);

    this._rng = new SeededRNG(2504);
    this.reset(2504, 1.0, true);
  }

  _name2id(objType, name) {
    return this.mj.mj_name2id(this.model, objType.value, name);
  }

  _id2name(objType, id) {
    return this.mj.mj_id2name(this.model, objType.value, id) || '';
  }

  _indexModel() {
    const mj = this.mj;
    const m = this.model;
    const OBJ = mj.mjtObj;

    // Robot hinge joints in exact manifest order
    this._robotQposIds = new Int32Array(this.envCfg.robotJointNames.length);
    this._robotQvelIds = new Int32Array(this.envCfg.robotJointNames.length);
    for (let i = 0; i < this.envCfg.robotJointNames.length; i++) {
      const jid = this._name2id(OBJ.mjOBJ_JOINT, this.envCfg.robotJointNames[i]);
      this._robotQposIds[i] = m.jnt_qposadr[jid];
      this._robotQvelIds[i] = m.jnt_dofadr[jid];
    }

    // Actuator control limits
    this._ctrlLow = new Float64Array(m.nu);
    this._ctrlHigh = new Float64Array(m.nu);
    const cr = m.actuator_ctrlrange;
    for (let a = 0; a < m.nu; a++) {
      this._ctrlLow[a] = cr[2 * a];
      this._ctrlHigh[a] = cr[2 * a + 1];
    }

    this._directActIds = new Int32Array(this.envCfg.directJointNames.length);
    for (let i = 0; i < this.envCfg.directJointNames.length; i++) {
      this._directActIds[i] = this._name2id(OBJ.mjOBJ_ACTUATOR, this.envCfg.directJointNames[i]);
    }

    this._leftHandAct = {};
    for (const n of this.envCfg.leftHandJoints) {
      this._leftHandAct[n] = this._name2id(OBJ.mjOBJ_ACTUATOR, n);
    }
    this._rightHandAct = {};
    for (const n of this.envCfg.rightHandJoints) {
      this._rightHandAct[n] = this._name2id(OBJ.mjOBJ_ACTUATOR, n);
    }

    // Bodies & sites
    this._pelvisBid = this._name2id(OBJ.mjOBJ_BODY, 'pelvis');
    this._torsoBid = this._name2id(OBJ.mjOBJ_BODY, 'torso_link');
    this._headBid = this._name2id(OBJ.mjOBJ_BODY, 'head_link');
    this._leftShoulderBid = this._name2id(OBJ.mjOBJ_BODY, 'left_shoulder_pitch_link');
    this._rightShoulderBid = this._name2id(OBJ.mjOBJ_BODY, 'right_shoulder_pitch_link');
    if (this._leftShoulderBid < 0) this._leftShoulderBid = this._torsoBid;
    if (this._rightShoulderBid < 0) this._rightShoulderBid = this._torsoBid;
    this._leftPalmSid = this._name2id(OBJ.mjOBJ_SITE, 'left_palm_center');
    this._rightPalmSid = this._name2id(OBJ.mjOBJ_SITE, 'right_palm_center');

    // 5 juggling balls
    this._ballQposAdr = [];
    this._ballQvelAdr = [];
    this._ballGeomIds = [];
    this._ballGeomToIdx = new Map();
    for (let i = 0; i < 5; i++) {
      const jid = this._name2id(OBJ.mjOBJ_JOINT, `ball_${i}_joint`);
      const gid = this._name2id(OBJ.mjOBJ_GEOM, `ball_${i}_geom`);
      this._ballQposAdr.push(m.jnt_qposadr[jid]);
      this._ballQvelAdr.push(m.jnt_dofadr[jid]);
      this._ballGeomIds.push(gid);
      this._ballGeomToIdx.set(gid, i);
    }
    this.numBalls = this._ballGeomIds.length;

    // Medicine ball
    this._medBallBid = this._name2id(OBJ.mjOBJ_BODY, 'med_ball');
    this._medBallGid = this._name2id(OBJ.mjOBJ_GEOM, 'med_ball_geom');
    const medJid = this._name2id(OBJ.mjOBJ_JOINT, 'med_ball_joint');
    this._medQposAdr = medJid >= 0 ? m.jnt_qposadr[medJid] : -1;
    this._medQvelAdr = medJid >= 0 ? m.jnt_dofadr[medJid] : -1;

    // Hand, floor & robot crash geoms for contact & audio detection
    this._floorGid = this._name2id(OBJ.mjOBJ_GEOM, 'floor');
    this._leftHandGeoms = new Set();
    this._rightHandGeoms = new Set();
    this._geomCrashPart = new Map();
    this._armGeoms = new Set();
    for (let g = 0; g < m.ngeom; g++) {
      const bname = this._id2name(OBJ.mjOBJ_BODY, m.geom_bodyid[g]);
      if (bname.startsWith('left_hand') || bname === 'left_wrist_yaw_link') {
        this._leftHandGeoms.add(g);
      } else if (bname.startsWith('right_hand') || bname === 'right_wrist_yaw_link') {
        this._rightHandGeoms.add(g);
      }
      if (
        bname.includes('shoulder') ||
        bname.includes('elbow') ||
        bname.includes('wrist') ||
        bname.includes('hand')
      ) {
        this._armGeoms.add(g);
      }
      // Non-foot robot body parts that produce metallic crash audio when slamming the floor
      if (
        bname &&
        bname !== 'world' &&
        !bname.startsWith('ball_') &&
        bname !== 'med_ball' &&
        !bname.includes('ankle_roll')
      ) {
        let part = 'torso';
        if (bname.includes('head')) part = 'head';
        else if (this._armGeoms.has(g)) part = 'arm';
        else if (bname.includes('hip') || bname.includes('knee') || bname.includes('ankle')) part = 'leg';
        this._geomCrashPart.set(g, part);
      }
    }

    // Leg bodies for auto-fire leg targeting (left & right hip/thigh/knee/shin segments)
    this._leftLegChain = [
      this._name2id(OBJ.mjOBJ_BODY, 'left_hip_roll_link'),
      this._name2id(OBJ.mjOBJ_BODY, 'left_hip_yaw_link'),
      this._name2id(OBJ.mjOBJ_BODY, 'left_knee_link'),
      this._name2id(OBJ.mjOBJ_BODY, 'left_ankle_pitch_link'),
    ].filter((id) => id >= 0);
    this._rightLegChain = [
      this._name2id(OBJ.mjOBJ_BODY, 'right_hip_roll_link'),
      this._name2id(OBJ.mjOBJ_BODY, 'right_hip_yaw_link'),
      this._name2id(OBJ.mjOBJ_BODY, 'right_knee_link'),
      this._name2id(OBJ.mjOBJ_BODY, 'right_ankle_pitch_link'),
    ].filter((id) => id >= 0);

    // Joint bodies eligible to spray electrical short-circuit sparks when the robot falls or takes a hit!
    this._sparkJointBodyIds = [];
    this._hitJointBodyIds = [];
    for (let bi = 1; bi < m.nbody; bi++) {
      const bname = this._id2name(OBJ.mjOBJ_BODY, bi) || '';
      const isArticulatedJoint =
        bname.includes('shoulder_pitch') ||
        bname.includes('elbow') ||
        bname.includes('wrist_roll') ||
        bname.includes('hip_pitch') ||
        bname.includes('knee') ||
        bname.includes('ankle_pitch') ||
        bname.includes('waist') ||
        bname === 'head_link';
      if (isArticulatedJoint || bname === 'torso_link') {
        this._sparkJointBodyIds.push(bi);
      }
      if (isArticulatedJoint) {
        this._hitJointBodyIds.push(bi);
      }
    }

    // Separate left arm, right arm, and leg/waist joint indices for physically-driven servo audio
    this._legQvelIds = [];
    this._legQposIds = [];
    this._legActIds = [];
    this._leftArmQvelIds = [];
    this._leftArmQposIds = [];
    this._leftArmActIds = [];
    this._rightArmQvelIds = [];
    this._rightArmQposIds = [];
    this._rightArmActIds = [];
    for (let i = 0; i < this.envCfg.robotJointNames.length; i++) {
      const n = this.envCfg.robotJointNames[i];
      const aid = this._name2id(OBJ.mjOBJ_ACTUATOR, n);
      if (n.includes('hip') || n.includes('knee') || n.includes('ankle') || n.includes('waist')) {
        this._legQvelIds.push(this._robotQvelIds[i]);
        this._legQposIds.push(this._robotQposIds[i]);
        this._legActIds.push(aid);
      } else if (n.startsWith('left_')) {
        this._leftArmQvelIds.push(this._robotQvelIds[i]);
        this._leftArmQposIds.push(this._robotQposIds[i]);
        this._leftArmActIds.push(aid);
      } else if (n.startsWith('right_')) {
        this._rightArmQvelIds.push(this._robotQvelIds[i]);
        this._rightArmQposIds.push(this._robotQposIds[i]);
        this._rightArmActIds.push(aid);
      }
    }

    // IMU & tactile sensors
    this._imuSlices = this.envCfg.imuSensors.map((name) => {
      const sid = this._name2id(OBJ.mjOBJ_SENSOR, name);
      return [m.sensor_adr[sid], m.sensor_dim[sid]];
    });
    this._touchSlices = this.envCfg.touchSensors.map((name) => {
      const sid = this._name2id(OBJ.mjOBJ_SENSOR, name);
      return [m.sensor_adr[sid], m.sensor_dim[sid]];
    });
  }

  /** Export scene geometry metadata for Three.js (matching build_scene_manifest in Python). */
  buildSceneManifest() {
    const mj = this.mj;
    const m = this.model;
    const OBJ = mj.mjtObj;
    const GEOM = mj.mjtGeom;

    const bodies = [];
    for (let bi = 0; bi < m.nbody; bi++) {
      bodies.push({
        id: bi,
        name: this._id2name(OBJ.mjOBJ_BODY, bi) || `body_${bi}`,
      });
    }

    const typeMap = new Map([
      [GEOM.mjGEOM_PLANE.value, 'plane'],
      [GEOM.mjGEOM_SPHERE.value, 'sphere'],
      [GEOM.mjGEOM_CAPSULE.value, 'capsule'],
      [GEOM.mjGEOM_ELLIPSOID.value, 'ellipsoid'],
      [GEOM.mjGEOM_CYLINDER.value, 'cylinder'],
      [GEOM.mjGEOM_BOX.value, 'box'],
      [GEOM.mjGEOM_MESH.value, 'mesh'],
    ]);

    const meshNameToFile = this.manifest.meshNameToFile;
    const geoms = [];
    for (let gi = 0; gi < m.ngeom; gi++) {
      const grp = m.geom_group[gi];
      if (grp === 3) continue; // skip hidden collision meshes
      const tname = typeMap.get(m.geom_type[gi]);
      if (!tname) continue;

      const bid = m.geom_bodyid[gi];
      const gname = this._id2name(OBJ.mjOBJ_GEOM, gi) || `geom_${gi}`;
      const matid = m.geom_matid[gi];
      let rgba;
      if (matid >= 0) {
        rgba = [
          m.mat_rgba[4 * matid],
          m.mat_rgba[4 * matid + 1],
          m.mat_rgba[4 * matid + 2],
          m.mat_rgba[4 * matid + 3],
        ];
      } else {
        rgba = [
          m.geom_rgba[4 * gi],
          m.geom_rgba[4 * gi + 1],
          m.geom_rgba[4 * gi + 2],
          m.geom_rgba[4 * gi + 3],
        ];
      }

      let gpos = [m.geom_pos[3 * gi], m.geom_pos[3 * gi + 1], m.geom_pos[3 * gi + 2]];
      let gquat = [m.geom_quat[4 * gi], m.geom_quat[4 * gi + 1], m.geom_quat[4 * gi + 2], m.geom_quat[4 * gi + 3]];
      let meshFile = null;

      if (tname === 'mesh') {
        const mid = m.geom_dataid[gi];
        const mname = this._id2name(OBJ.mjOBJ_MESH, mid);
        meshFile = meshNameToFile[mname] || null;
        if (!meshFile) continue;

        // Compensate for MuJoCo principal-inertia recentering so raw STL files align exactly
        const mp = [m.mesh_pos[3 * mid], m.mesh_pos[3 * mid + 1], m.mesh_pos[3 * mid + 2]];
        const mq = [m.mesh_quat[4 * mid], m.mesh_quat[4 * mid + 1], m.mesh_quat[4 * mid + 2], m.mesh_quat[4 * mid + 3]];
        let qNet = qmul(gquat, qconj(mq));
        if (qNet[0] < 0) qNet = [-qNet[0], -qNet[1], -qNet[2], -qNet[3]];
        const rotMp = qrot(qNet, mp);
        gpos = [gpos[0] - rotMp[0], gpos[1] - rotMp[1], gpos[2] - rotMp[2]];
        gquat = qNet;
      }

      geoms.push({
        id: gi,
        name: gname,
        bodyId: bid,
        type: tname,
        pos: gpos,
        quat: gquat,
        size: [m.geom_size[3 * gi], m.geom_size[3 * gi + 1], m.geom_size[3 * gi + 2]],
        rgba,
        meshFile,
      });
    }

    return { nbody: m.nbody, bodies, geoms };
  }

  setMedMass(mass) {
    mass = clamp(Number(mass) || 0.0, 0.0, 5.0);
    this.medBallMass = mass;
    if (this._medBallBid >= 0 && mass > 0.0) {
      if (Math.abs(this.model.body_mass[this._medBallBid] - mass) > 1e-6) {
        this.model.body_mass[this._medBallBid] = mass;
        const inertiaVal = 0.4 * mass * MED_BALL_RADIUS * MED_BALL_RADIUS;
        const ib = 3 * this._medBallBid;
        this.model.body_inertia[ib] = inertiaVal;
        this.model.body_inertia[ib + 1] = inertiaVal;
        this.model.body_inertia[ib + 2] = inertiaVal;
        // Pass a scratch MjData so mj_setConst NEVER overwrites live data.qpos!
        const tmp = new this.mj.MjData(this.model);
        this.mj.mj_setConst(this.model, tmp);
        tmp.delete();
      }
    } else if (mass <= 0.0) {
      this._parkMedBall();
    }
  }

  _placeBall(idx, pos, vel = null) {
    const qa = this._ballQposAdr[idx];
    const va = this._ballQvelAdr[idx];
    const qpos = this.data.qpos;
    const qvel = this.data.qvel;
    qpos[qa] = pos[0]; qpos[qa + 1] = pos[1]; qpos[qa + 2] = pos[2];
    qpos[qa + 3] = 1.0; qpos[qa + 4] = 0.0; qpos[qa + 5] = 0.0; qpos[qa + 6] = 0.0;
    if (vel) {
      qvel[va] = vel[0]; qvel[va + 1] = vel[1]; qvel[va + 2] = vel[2];
      qvel[va + 3] = 0.0; qvel[va + 4] = 0.0; qvel[va + 5] = 0.0;
    } else {
      for (let k = 0; k < 6; k++) qvel[va + k] = 0.0;
    }
  }

  _parkMedBall() {
    if (this._medQposAdr < 0) return;
    const qa = this._medQposAdr;
    const va = this._medQvelAdr;
    const qpos = this.data.qpos;
    const qvel = this.data.qvel;
    qpos[qa] = 30.0; qpos[qa + 1] = -30.0; qpos[qa + 2] = MED_BALL_RADIUS;
    qpos[qa + 3] = 1.0; qpos[qa + 4] = 0.0; qpos[qa + 5] = 0.0; qpos[qa + 6] = 0.0;
    for (let k = 0; k < 6; k++) qvel[va + k] = 0.0;
    this._medActive = false;
    this._medFlightT = 0.0;
  }

  _initStage3Balls() {
    const sx = this.data.site_xpos;
    const lp = [sx[3 * this._leftPalmSid], sx[3 * this._leftPalmSid + 1], sx[3 * this._leftPalmSid + 2]];
    const rp = [sx[3 * this._rightPalmSid], sx[3 * this._rightPalmSid + 1], sx[3 * this._rightPalmSid + 2]];

    this._ballTracks = Array.from({ length: this.numBalls }, () => makeBallTrack());
    this._placeBall(4, [rp[0], rp[1], rp[2] + 0.008]);
    this._placeBall(3, [lp[0], lp[1], lp[2] + 0.008]);
    Object.assign(this._ballTracks[4], { active: true, inHand: 1, lastHand: 1, targetHand: 0 });
    Object.assign(this._ballTracks[3], { active: true, inHand: 0, lastHand: 0, targetHand: 1 });

    const pelvisX = this.data.qpos[0];
    const pelvisY = this.data.qpos[1];
    const tFlight = this.respawnOnDrop ? this._rng.uniform(0.76, 0.80) : 0.78;
    const jit = this.respawnOnDrop ? 0.025 : 0.015;
    const airSpecs = [
      [0, 1, 0, 0.300], // ball_0: R->L
      [1, 0, 1, 0.475], // ball_1: L->R
      [2, 1, 0, 0.650], // ball_2: R->L
    ];
    for (const [bi, fH, tH, tRem] of airSpecs) {
      const pFrom = fH === 0 ? lp : rp;
      const pTo = tH === 0 ? lp : rp;
      const yStart = pelvisY + (fH === 0 ? 0.085 : -0.085);
      const yEnd = pTo[1] + (fH === 0 ? -0.01 : 0.01);
      const sp = [pelvisX + 0.30, yStart, pFrom[2] + 0.22];
      const ep = [pTo[0], yEnd, pTo[2] + 0.02];
      const vx0 = (ep[0] - sp[0]) / tFlight + this._rng.uniform(-jit, jit);
      const vy0 = (ep[1] - sp[1]) / tFlight + this._rng.uniform(-jit, jit);
      const vz0 = (ep[2] - sp[2] + 0.5 * 9.81 * tFlight * tFlight) / tFlight;
      const tEl = tFlight - tRem;
      const curP = [
        sp[0] + vx0 * tEl,
        sp[1] + vy0 * tEl,
        sp[2] + vz0 * tEl - 0.5 * 9.81 * tEl * tEl,
      ];
      const curV = [vx0, vy0, vz0 - 9.81 * tEl];
      const apexZ = sp[2] + (vz0 * vz0) / (2.0 * 9.81);
      this._placeBall(bi, curP, curV);
      Object.assign(this._ballTracks[bi], {
        active: true,
        inHand: -1,
        lastHand: fH,
        airborneTime: tEl,
        flightMaxZ: Math.max(curP[2], tEl > 0.35 ? apexZ : curP[2]),
        bestAirborneZ: 1.74,
        bestCrossProg: 0.38,
        crossedMidline: tEl >= 0.32,
        throwRewarded: true,
        validCascadeThrow: true,
        apexRewarded: true,
        targetHand: tH,
      });
    }
    this._expectedThrowHand = 0;
    this._timeSinceLastThrow = 0.20;
  }

  reset(seed = null, medMass = null, autoMed = null) {
    if (medMass !== null && medMass !== undefined) {
      this.setMedMass(medMass);
    }
    if (autoMed !== null && autoMed !== undefined) {
      this.autoMed = Boolean(autoMed);
    }
    if (seed === null || seed === undefined) {
      seed = Math.floor(Math.random() * 89999) + 1000;
    }
    this.seed = seed | 0;
    this._rng = new SeededRNG(this.seed);

    this.mj.mj_resetData(this.model, this.data);
    const qpos = this.data.qpos;
    const qvel = this.data.qvel;
    qpos[0] = 0.0;
    qpos[1] = 0.0;
    qpos[2] = this._initPelvisZ;
    qpos[3] = 1.0; qpos[4] = 0.0; qpos[5] = 0.0; qpos[6] = 0.0;

    for (let i = 0; i < this._robotQposIds.length; i++) {
      qpos[this._robotQposIds[i]] = this._readyQposRobot[i] + this._rng.normal(0.0, 0.015);
    }
    qvel.fill(0);
    this.data.ctrl.set(this._readyCtrl);
    this.mj.mj_forward(this.model, this.data);

    this._initStage3Balls();
    this._parkMedBall();
    this.medHits = 0;
    this.medLaunches = 0;
    this._medHitThisThrow = false;
    this._medThrowImpulse = 0.0;
    this.medImpulses = [];
    this.medDirs = [];
    this._medCurrDir = 'FRONT';
    this._medQuadQueue = this._rng.permutation([0, 1, 2, 3]);
    this._postHitTimer = 0.0;
    this._medNextLaunchT = this.autoMed && this.medBallMass > 0.0 ? this._rng.uniform(0.75, 1.15) : 1e9;
    this.mj.mj_forward(this.model, this.data);

    this.stepCount = 0;
    this._prevAction.fill(0);
    this._delayedCtrl.set(this._readyCtrl);
    this._filteredCtrl.set(this._readyCtrl);
    this.catches = 0;
    this.throws = 0;
    this.cascadeCatches = 0;
    this._timeSinceLastEvent = 0.0;
    this.hitFlashSteps = 0;
    this.lastHitDir = '';
    this.lastHitImp = 0.0;
    this.failed = false;
    this.postFailSteps = 0;
    this.postFailLimit = 150; // Keep running live for 3.0s (150 x 20ms) after drop/fail!
    this.done = false;
    this.fell = false;
    this.termReason = 'alive';

    // Real-time physical audio event state & per-contact cooldowns
    this.audioEvents = [];
    this._prevBallFloor = [false, false, false, false, false];
    this._ballFloorCd = [0, 0, 0, 0, 0];
    this._ballHandCd = [0, 0, 0, 0, 0];
    this._prevBallHand = [-1, -1, -1, 0, 1];
    this._medHitAudioCd = 0;
    this._medBallBallCd = 0;
    this._prevMedFloor = false;
    this._medFloorCd = 0;
    this._crashPartCd = { torso: 0, head: 0, arm: 0, leg: 0 };
    this._prevCrashForce = { torso: 0, head: 0, arm: 0, leg: 0 };
    this._partCrashCount = { torso: 0, head: 0, arm: 0, leg: 0 };
    this._partAirSteps = { torso: 99, head: 99, arm: 99, leg: 99 };
    if (!this._prevBodyXpos || this._prevBodyXpos.length !== this.data.xpos.length) {
      this._prevBodyXpos = new Float32Array(this.data.xpos.length);
      this._preBodyXpos = new Float32Array(this.data.xpos.length);
    }
    this._prevBodyXpos.set(this.data.xpos);
    this._preBodyXpos.set(this.data.xpos);
    this._nextSparkT = 0.06;
    this._nextBinaryMilestone = 64;
    this._fallVoiceEmitted = false;
    this._willExplode = Math.random() < this.explodeProb;
    this._floorHitStep = -1;
    this._explodeAtStep = -1;
    this._exploded = false;
  }

  _launchMedBall(isAuto = false, forcedQuad = null) {
    if (this._medQposAdr < 0 || this.medBallMass <= 0.0) return;
    const qpos = this.data.qpos;
    const qvel = this.data.qvel;
    const tb = 3 * this._torsoBid;
    const core = [
      0.5 * (qpos[0] + this.data.xpos[tb]),
      0.5 * (qpos[1] + this.data.xpos[tb + 1]),
      0.5 * (qpos[2] + this.data.xpos[tb + 2]),
    ];
    const pvx = clamp(qvel[0], -1.2, 1.2);
    const pvy = clamp(qvel[1], -1.2, 1.2);

    let quad;
    if (forcedQuad !== null && forcedQuad !== undefined) {
      quad = forcedQuad;
    } else if (isAuto) {
      // Auto-Fire distribution: mostly from behind (80%), ~15% left/right (7.5% each), 5% front
      const r = this._rng.next();
      if (r < 0.05) quad = 0;         // FRONT (p = 0.05)
      else if (r < 0.125) quad = 1;   // LEFT  (p = 0.075)
      else if (r < 0.20) quad = 3;    // RIGHT (p = 0.075; total left/right = 0.15)
      else quad = 2;                  // BACK  (p = 0.80)
    } else {
      if (!this._medQuadQueue.length) {
        this._medQuadQueue = this._rng.permutation([0, 1, 2, 3]);
      }
      quad = this._medQuadQueue.shift();
    }
    const qNames = ['FRONT', 'LEFT', 'BACK', 'RIGHT'];
    this._medCurrDir = qNames[quad];

    // Auto-Fire targets his legs ~85% of the time (thigh / knee / upper shin on live leg coords)
    const aimAtLeg = isAuto && this._rng.next() < 0.85 && this._leftLegChain.length >= 3 && this._rightLegChain.length >= 3;
    const tHit = aimAtLeg ? this._rng.uniform(0.32, 0.40) : this._rng.uniform(0.36, 0.44);

    let tgt;
    if (aimAtLeg) {
      // Pick near-side leg for side shots, random left/right leg for back/front shots
      const useLeft = quad === 1 ? true : quad === 3 ? false : this._rng.next() < 0.5;
      const chain = useLeft ? this._leftLegChain : this._rightLegChain;
      // Interpolate across mid-thigh (1), knee (2), and upper shin (between 2 and 3)
      const u = this._rng.uniform(0.60, 2.45);
      const idx0 = Math.min(chain.length - 2, Math.floor(u));
      const frac = u - idx0;
      const b0 = 3 * chain[idx0];
      const b1 = 3 * chain[idx0 + 1];
      const lx = this.data.xpos[b0] * (1 - frac) + this.data.xpos[b1] * frac;
      const ly = this.data.xpos[b0 + 1] * (1 - frac) + this.data.xpos[b1 + 1] * frac;
      const lz = this.data.xpos[b0 + 2] * (1 - frac) + this.data.xpos[b1 + 2] * frac;
      tgt = [
        lx + 0.22 * pvx * tHit,
        ly + 0.22 * pvy * tHit,
        clamp(lz + this._rng.uniform(-0.03, 0.03), 0.22, 0.60),
      ];
    } else {
      const predCore = [core[0] + 0.30 * pvx * tHit, core[1] + 0.30 * pvy * tHit, core[2]];
      tgt = [predCore[0], predCore[1], predCore[2] + this._rng.uniform(-0.06, 0.08)];
    }

    const qw = qpos[3], qx = qpos[4], qy = qpos[5], qz = qpos[6];
    const robotYaw = Math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
    const azSpread = aimAtLeg ? 0.38 : 0.55;
    const azim = robotYaw + quad * (0.5 * Math.PI) + this._rng.uniform(-azSpread, azSpread);
    const dist = this._rng.uniform(1.00, 1.25);
    const z0 = aimAtLeg
      ? Math.max(0.22, tgt[2] + this._rng.uniform(-0.04, 0.14))
      : tgt[2] + this._rng.uniform(-0.08, 0.18);
    const startPos = [tgt[0] + dist * Math.cos(azim), tgt[1] + dist * Math.sin(azim), z0];

    const vx = (tgt[0] - startPos[0]) / tHit;
    const vy = (tgt[1] - startPos[1]) / tHit;
    const vz = (tgt[2] - startPos[2] + 0.5 * 9.81 * tHit * tHit) / tHit;

    const qa = this._medQposAdr;
    const va = this._medQvelAdr;
    qpos[qa] = startPos[0]; qpos[qa + 1] = startPos[1]; qpos[qa + 2] = startPos[2];
    qpos[qa + 3] = 1.0; qpos[qa + 4] = 0.0; qpos[qa + 5] = 0.0; qpos[qa + 6] = 0.0;
    qvel[va] = vx; qvel[va + 1] = vy; qvel[va + 2] = vz;
    qvel[va + 3] = this._rng.uniform(-3.0, 3.0);
    qvel[va + 4] = this._rng.uniform(-3.0, 3.0);
    qvel[va + 5] = this._rng.uniform(-3.0, 3.0);

    this._medActive = true;
    this._medFlightT = 0.0;
    this._medHitThisThrow = false;
    this._medThrowImpulse = 0.0;
    this.medLaunches += 1;
    this.audioEvents.push({ type: 'whoosh', pos: startPos });
  }

  manualThrow(direction = 'RANDOM', origin = null, aimDir = null) {
    if (this.done || this._exploded || this._medQposAdr < 0) return;
    const effMass = this.medBallMass > 0.05 ? this.medBallMass : 1.0;
    this.setMedMass(effMass);

    if (origin && origin.length === 3) {
      const qpos = this.data.qpos;
      const qvel = this.data.qvel;
      const tb = 3 * this._torsoBid;
      const core = [
        0.5 * (qpos[0] + this.data.xpos[tb]),
        0.5 * (qpos[1] + this.data.xpos[tb + 1]),
        0.5 * (qpos[2] + this.data.xpos[tb + 2]),
      ];

      let startPos, tgt, tHit;
      if (aimDir && aimDir.length === 3) {
        // True camera-aimed ballistic hurl: shoot directly along the camera's 3D look ray!
        const dNorm = Math.hypot(aimDir[0], aimDir[1], aimDir[2]) || 1.0;
        const dx = aimDir[0] / dNorm;
        const dy = aimDir[1] / dNorm;
        const dz = aimDir[2] / dNorm;

        // Intersect camera ray with the front vertical plane of the robot (~0.14 m toward camera from spine)
        const toCoreX = core[0] - origin[0];
        const toCoreY = core[1] - origin[1];
        const toCoreZ = core[2] - origin[2];
        const horizLen2 = dx * dx + dy * dy;
        const rawDist = horizLen2 > 0.04
          ? (toCoreX * dx + toCoreY * dy) / horizLen2
          : (toCoreX * dx + toCoreY * dy + toCoreZ * dz);
        const rayDist = clamp(rawDist - 0.14, 0.70, 12.0);
        tgt = [
          origin[0] + dx * rayDist,
          origin[1] + dy * rayDist,
          Math.max(0.14, origin[2] + dz * rayDist - 0.09),
        ];

        // Launch cleanly along the sight ray with a tight, flat arc (no loopy high softball lob!)
        const launchBack = clamp(rayDist - 0.45, 0.82, 1.22);
        startPos = [
          tgt[0] - dx * launchBack,
          tgt[1] - dy * launchBack,
          Math.max(0.16, tgt[2] - dz * launchBack),
        ];
        const flightDist = Math.hypot(tgt[0] - startPos[0], tgt[1] - startPos[1], tgt[2] - startPos[2]);
        tHit = clamp(flightDist / 4.3, 0.18, 0.28);
      } else {
        let cx = origin[0] - core[0];
        let cy = origin[1] - core[1];
        const norm = Math.hypot(cx, cy);
        if (norm < 1e-3) { cx = 1.0; cy = 0.0; }
        else { cx /= norm; cy /= norm; }

        const dist = 1.12;
        startPos = [core[0] + dist * cx, core[1] + dist * cy, core[2] + 0.08];
        tHit = 0.40;
        const pvx = clamp(qvel[0], -1.2, 1.2);
        const pvy = clamp(qvel[1], -1.2, 1.2);
        tgt = [core[0] + 0.30 * pvx * tHit, core[1] + 0.30 * pvy * tHit, core[2]];
      }

      const vx = (tgt[0] - startPos[0]) / tHit;
      const vy = (tgt[1] - startPos[1]) / tHit;
      const vz = (tgt[2] - startPos[2] + 0.5 * 9.81 * tHit * tHit) / tHit;

      const qa = this._medQposAdr;
      const va = this._medQvelAdr;
      qpos[qa] = startPos[0]; qpos[qa + 1] = startPos[1]; qpos[qa + 2] = startPos[2];
      qpos[qa + 3] = 1.0; qpos[qa + 4] = 0.0; qpos[qa + 5] = 0.0; qpos[qa + 6] = 0.0;
      qvel[va] = vx; qvel[va + 1] = vy; qvel[va + 2] = vz;
      qvel[va + 3] = 1.5; qvel[va + 4] = -2.0; qvel[va + 5] = 0.8;

      this._medActive = true;
      this._medFlightT = 0.0;
      this._medHitThisThrow = false;
      this._medThrowImpulse = 0.0;
      this.medLaunches += 1;
      this._medCurrDir = 'USER CAM';
      this.audioEvents.push({ type: 'whoosh', pos: startPos });
      this.mj.mj_forward(this.model, this.data);
      return;
    }

    const dirMap = { FRONT: 0, LEFT: 1, BACK: 2, RIGHT: 3 };
    const forcedQuad = direction in dirMap ? dirMap[direction] : null;
    this._launchMedBall(false, forcedQuad);
    this.mj.mj_forward(this.model, this.data);
  }

  _actionToCtrl(action) {
    const ctrl = this._ctrlTmp;
    ctrl.set(this._readyCtrl);
    for (let i = 0; i < this.nDirect; i++) {
      const a = clamp(action[i], -1.0, 1.0);
      ctrl[this._directActIds[i]] = this._directReady[i] + a * this._directScales[i];
    }

    const lCurl = clamp(action[this.nDirect], -1.0, 1.0);
    const lThumb = clamp(action[this.nDirect + 1], -1.0, 1.0);
    const rCurl = clamp(action[this.nDirect + 2], -1.0, 1.0);
    const rThumb = clamp(action[this.nDirect + 3], -1.0, 1.0);

    const lh = this._leftHandAct;
    const lc = 0.5 * (lCurl + 1.0);
    ctrl[lh.left_hand_thumb_0_joint] = lThumb * 0.45;
    ctrl[lh.left_hand_thumb_1_joint] = -0.72 + 1.10 * lc * lc;
    ctrl[lh.left_hand_thumb_2_joint] = 0.05 + 0.75 * lc * lc;
    ctrl[lh.left_hand_middle_0_joint] = -(0.25 + 0.75 * lc);
    ctrl[lh.left_hand_middle_1_joint] = -(0.35 + 0.65 * lc);
    ctrl[lh.left_hand_index_0_joint] = -(0.25 + 0.75 * lc);
    ctrl[lh.left_hand_index_1_joint] = -(0.35 + 0.65 * lc);

    const rh = this._rightHandAct;
    const rc = 0.5 * (rCurl + 1.0);
    ctrl[rh.right_hand_thumb_0_joint] = rThumb * 0.45;
    ctrl[rh.right_hand_thumb_1_joint] = 0.72 - 1.10 * rc * rc;
    ctrl[rh.right_hand_thumb_2_joint] = -(0.05 + 0.75 * rc * rc);
    ctrl[rh.right_hand_middle_0_joint] = 0.25 + 0.75 * rc;
    ctrl[rh.right_hand_middle_1_joint] = 0.35 + 0.65 * rc;
    ctrl[rh.right_hand_index_0_joint] = 0.25 + 0.75 * rc;
    ctrl[rh.right_hand_index_1_joint] = 0.35 + 0.65 * rc;

    for (let i = 0; i < ctrl.length; i++) {
      ctrl[i] = clamp(ctrl[i], this._ctrlLow[i], this._ctrlHigh[i]);
    }
    return ctrl;
  }

  getProprio() {
    const out = this._proprio;
    const qpos = this.data.qpos;
    const qvel = this.data.qvel;
    const nJ = this._robotQposIds.length;
    let idx = 0;

    for (let i = 0; i < nJ; i++) {
      let v = qpos[this._robotQposIds[i]] - this._readyQposRobot[i];
      if (this.sensorNoise) v += this._rng.normal(0.0, 0.003);
      out[idx++] = v;
    }
    for (let i = 0; i < nJ; i++) {
      let v = qvel[this._robotQvelIds[i]] * 0.1;
      if (this.sensorNoise) v += this._rng.normal(0.0, 0.004);
      out[idx++] = v;
    }

    const sd = this.data.sensordata;
    const imuStart = idx;
    for (const [adr, dim] of this._imuSlices) {
      for (let k = 0; k < dim; k++) {
        out[idx++] = sd[adr + k];
      }
    }
    // Scale accelerometer readings by 0.1 (matches env.py)
    out[imuStart + 3] *= 0.1; out[imuStart + 4] *= 0.1; out[imuStart + 5] *= 0.1;
    out[imuStart + 9] *= 0.1; out[imuStart + 10] *= 0.1; out[imuStart + 11] *= 0.1;

    for (const [adr] of this._touchSlices) {
      out[idx++] = Math.log1p(Math.max(0.0, sd[adr]));
    }
    for (let i = 0; i < this.actionDim; i++) {
      out[idx++] = this._prevAction[i];
    }
    return out;
  }

  getJointMotionMetrics() {
    const qvel = this.data.qvel;
    const qpos = this.data.qpos;
    const ctrl = this.data.ctrl;

    let leftArmSpeed = 0.0;
    let leftArmTorque = 0.0;
    let rightArmSpeed = 0.0;
    let rightArmTorque = 0.0;
    let legSpeed = 0.0;
    let legTorqueLoad = 0.0;

    for (let i = 0; i < this._leftArmQvelIds.length; i++) {
      leftArmSpeed += Math.abs(qvel[this._leftArmQvelIds[i]]);
      const aid = this._leftArmActIds[i];
      if (aid >= 0) leftArmTorque += Math.abs(ctrl[aid] - qpos[this._leftArmQposIds[i]]);
    }
    for (let i = 0; i < this._rightArmQvelIds.length; i++) {
      rightArmSpeed += Math.abs(qvel[this._rightArmQvelIds[i]]);
      const aid = this._rightArmActIds[i];
      if (aid >= 0) rightArmTorque += Math.abs(ctrl[aid] - qpos[this._rightArmQposIds[i]]);
    }
    for (let i = 0; i < this._legQvelIds.length; i++) {
      legSpeed += Math.abs(qvel[this._legQvelIds[i]]);
      const aid = this._legActIds[i];
      if (aid >= 0) legTorqueLoad += Math.abs(ctrl[aid] - qpos[this._legQposIds[i]]);
    }
    const xp = this.data.xpos;
    const lb = 3 * this._leftShoulderBid;
    const rb = 3 * this._rightShoulderBid;
    const pb = 3 * this._pelvisBid;
    const hb = 3 * (this._headBid >= 0 ? this._headBid : this._torsoBid);
    return {
      leftArmSpeed,
      leftArmTorque,
      rightArmSpeed,
      rightArmTorque,
      legSpeed,
      legTorqueLoad,
      leftArmPos: [xp[lb], xp[lb + 1], xp[lb + 2]],
      rightArmPos: [xp[rb], xp[rb + 1], xp[rb + 2]],
      pelvisPos: [xp[pb], xp[pb + 1], xp[pb + 2]],
      headPos: [xp[hb], xp[hb + 1], xp[hb + 2]],
    };
  }

  consumeAudioEvents() {
    if (!this.audioEvents.length) return [];
    const out = this.audioEvents;
    this.audioEvents = [];
    return out;
  }

  step(action) {
    // Decrement per-channel audio cooldowns
    const simDt = this.dt;
    for (let i = 0; i < 5; i++) {
      if (this._ballFloorCd[i] > 0) this._ballFloorCd[i] = Math.max(0, this._ballFloorCd[i] - simDt);
      if (this._ballHandCd[i] > 0) this._ballHandCd[i] = Math.max(0, this._ballHandCd[i] - simDt);
    }
    if (this._medHitAudioCd > 0) this._medHitAudioCd = Math.max(0, this._medHitAudioCd - simDt);
    if (this._medBallBallCd > 0) this._medBallBallCd = Math.max(0, this._medBallBallCd - simDt);
    if (this._medFloorCd > 0) this._medFloorCd = Math.max(0, this._medFloorCd - simDt);
    for (const k of Object.keys(this._crashPartCd)) {
      if (this._crashPartCd[k] > 0) this._crashPartCd[k] = Math.max(0, this._crashPartCd[k] - simDt);
    }

    // Snapshot pre-step vertical velocities for crisp velocity-scaled floor impact audio
    const preBallVz = [0, 0, 0, 0, 0];
    const preBallSpeed = [0, 0, 0, 0, 0];
    for (let i = 0; i < 5; i++) {
      const va = this._ballQvelAdr[i];
      preBallVz[i] = this.data.qvel[va + 2];
      preBallSpeed[i] = Math.hypot(this.data.qvel[va], this.data.qvel[va + 1], this.data.qvel[va + 2]);
    }
    const preMedVz = this._medQvelAdr >= 0 ? this.data.qvel[this._medQvelAdr + 2] : 0;
    this._preBodyXpos.set(this.data.xpos);

    // 1. 20 ms motor latency + low-pass filter
    const newCtrl = this._actionToCtrl(action);
    for (let i = 0; i < this._filteredCtrl.length; i++) {
      const applied = this._delayedCtrl[i];
      this._delayedCtrl[i] = newCtrl[i];
      this._filteredCtrl[i] = 0.35 * this._filteredCtrl[i] + 0.65 * applied;
    }
    this.data.ctrl.set(this._filteredCtrl);

    // 2. Medicine ball auto-launcher & post-impact cleanup
    if (!this.autoMed) {
      this._medNextLaunchT = 1e9;
    }
    if (this.medBallMass > 0.0 && this._medQposAdr >= 0) {
      const simT = this.stepCount * this.dt;
      if (!this._medActive && simT >= this._medNextLaunchT) {
        this._launchMedBall(true);
      } else if (this._medActive) {
        this._medFlightT += this.dt;
        // Let manual throws rest slumped on the floor longer; keep auto-fire cadence crisp!
        const parkT = this.autoMed
          ? Math.min(1.05, Math.max(0.80, this.medBallInterval[1]))
          : 2.60;
        if (this._medFlightT >= parkT) {
          const wasSolid = this._medHitThisThrow;
          this._parkMedBall();
          if (this.autoMed) {
            this._medNextLaunchT = wasSolid
              ? simT + this._rng.uniform(this.medBallInterval[0], this.medBallInterval[1])
              : simT + 0.40;
          } else {
            this._medNextLaunchT = 1e9;
          }
        }
      }
    }

    // 3. Step 500 Hz physics (10 substeps) + accumulate contacts, medball impulse & real audio triggers
    const everL = [false, false, false, false, false];
    const everR = [false, false, false, false, false];
    const everF = [false, false, false, false, false];
    const dtSub = 0.002;
    const solidThresh = Math.max(1.8, 2.2 * this.medBallMass);

    let medPeakForce = 0.0;
    let medHitIsArm = false;
    let medHitBodyId = -1;
    let medHitBall = false;
    let medTouchedFloor = false;
    const crashPeakByPart = { torso: 0, head: 0, arm: 0, leg: 0 };
    const crashPosByPart = { torso: null, head: null, arm: null, leg: null };
    const crashDownVelByPart = { torso: 0, head: 0, arm: 0, leg: 0 };

    for (let sub = 0; sub < this.frameSkip; sub++) {
      this.mj.mj_step(this.model, this.data);
      const contacts = this.data.contact;
      const ncon = contacts.size();
      for (let ci = 0; ci < ncon; ci++) {
        const c = contacts.get(ci);
        const g1 = c.geom1;
        const g2 = c.geom2;
        c.delete();

        // Ball-hand & ball-floor contacts
        let bi = this._ballGeomToIdx.get(g1);
        let other = g2;
        if (bi === undefined) {
          bi = this._ballGeomToIdx.get(g2);
          other = g1;
        }
        if (bi !== undefined) {
          if (this._leftHandGeoms.has(other)) everL[bi] = true;
          else if (this._rightHandGeoms.has(other)) everR[bi] = true;
          else if (other === this._floorGid) everF[bi] = true;
        }

        // Medicine ball contact force norm (N) -> physical impulse & immediate hit/bounce audio
        if (this._medActive && (g1 === this._medBallGid || g2 === this._medBallGid)) {
          const otherMed = g1 === this._medBallGid ? g2 : g1;
          if (otherMed === this._floorGid) {
            medTouchedFloor = true;
          } else if (this._ballGeomToIdx.has(otherMed)) {
            medHitBall = true;
          } else {
            this.mj.mj_contactForce(this.model, this.data, ci, this._cforceBuf);
            const fv = this._cforceBuf.GetView();
            const fNorm = Math.hypot(fv[0], fv[1], fv[2]);
            if (fNorm > 0.0) {
              this._medThrowImpulse += fNorm * dtSub;
              if (fNorm > medPeakForce) {
                medPeakForce = fNorm;
                medHitIsArm = this._armGeoms.has(otherMed);
                medHitBodyId = this.model.geom_bodyid[otherMed];
              }
            }
          }
        }

        // Non-foot robot body/limb crashing onto studio floor
        if (g1 === this._floorGid || g2 === this._floorGid) {
          const og = g1 === this._floorGid ? g2 : g1;
          const part = this._geomCrashPart.get(og);
          if (part !== undefined) {
            this.mj.mj_contactForce(this.model, this.data, ci, this._cforceBuf);
            const fv = this._cforceBuf.GetView();
            const fNorm = Math.hypot(fv[0], fv[1], fv[2]);
            const bid = this.model.geom_bodyid[og];
            const zIdx = 3 * bid + 2;
            const vDown = (this._prevBodyXpos[zIdx] - this._preBodyXpos[zIdx]) / this.dt;
            if (vDown > crashDownVelByPart[part]) {
              crashDownVelByPart[part] = vDown;
            }
            if (fNorm > crashPeakByPart[part]) {
              crashPeakByPart[part] = fNorm;
              crashPosByPart[part] = [
                this.data.xpos[3 * bid],
                this.data.xpos[3 * bid + 1],
                this.data.xpos[3 * bid + 2],
              ];
            }
          }
        }
      }
      contacts.delete();
    }

    // Emit immediate, zero-latency physical contact audio events
    for (let i = 0; i < 5; i++) {
      const qa = this._ballQposAdr[i];
      const bx = this.data.qpos[qa], by = this.data.qpos[qa + 1], bz = this.data.qpos[qa + 2];

      // Ball hitting / bouncing on floor
      if (everF[i] && !this._prevBallFloor[i] && this._ballFloorCd[i] <= 0) {
        const impactSpeed = Math.max(Math.abs(preBallVz[i]), preBallSpeed[i] * 0.45);
        if (impactSpeed > 0.45) {
          this.audioEvents.push({
            type: 'drop',
            intensity: clamp(impactSpeed / 4.2, 0.14, 1.0),
            pos: [bx, by, bz],
          });
          this._ballFloorCd[i] = 0.095;
        }
      }
      this._prevBallFloor[i] = everF[i];

      // Ball landing in hand (immediate tactile catch slap on first physical contact!)
      const hNow = everL[i] ? 0 : everR[i] ? 1 : -1;
      if (hNow !== -1 && this._prevBallHand[i] === -1 && this._ballHandCd[i] <= 0 && preBallSpeed[i] > 1.1) {
        this.audioEvents.push({
          type: 'catch',
          hand: hNow,
          speed: preBallSpeed[i],
          pos: [bx, by, bz],
        });
        this._ballHandCd[i] = 0.16;
      } else if (hNow === -1 && this._prevBallHand[i] !== -1 && this.data.qvel[this._ballQvelAdr[i] + 2] > 2.2) {
        this.audioEvents.push({
          type: 'throw',
          hand: this._prevBallHand[i],
          pos: [bx, by, bz],
        });
      }
      this._prevBallHand[i] = hNow;
    }

    // Medicine ball slamming robot torso/arms/legs -> heavy dead-blow thump + sparks from a closeby joint!
    if (medPeakForce > 32.0 && this._medHitAudioCd <= 0 && this._medQposAdr >= 0) {
      const qa = this._medQposAdr;
      const mx = this.data.qpos[qa], my = this.data.qpos[qa + 1], mz = this.data.qpos[qa + 2];
      const medInten = clamp(medPeakForce / 225.0, 0.36, 1.0);
      this.audioEvents.push({
        type: 'medhit',
        intensity: medInten,
        mass: this.medBallMass,
        isArm: medHitIsArm,
        pos: [mx, my, mz],
      });

      if (!this._exploded && this._hitJointBodyIds.length > 0) {
        // Locate impact midpoint and pick the nearest articulated joint (shoulder, elbow, waist, hip, knee, neck)
        let ix = mx, iy = my, iz = mz;
        if (medHitBodyId >= 0) {
          const hb = 3 * medHitBodyId;
          ix = 0.5 * (mx + this.data.xpos[hb]);
          iy = 0.5 * (my + this.data.xpos[hb + 1]);
          iz = 0.5 * (mz + this.data.xpos[hb + 2]);
        }
        let bestBi = this._hitJointBodyIds[0];
        let bestD2 = Infinity;
        for (let k = 0; k < this._hitJointBodyIds.length; k++) {
          const bi = this._hitJointBodyIds[k];
          const jx = this.data.xpos[3 * bi];
          const jy = this.data.xpos[3 * bi + 1];
          const jz = this.data.xpos[3 * bi + 2];
          const d2 = (jx - ix) * (jx - ix) + (jy - iy) * (jy - iy) + (jz - iz) * (jz - iz);
          if (d2 < bestD2) {
            bestD2 = d2;
            bestBi = bi;
          }
        }
        const jx = this.data.xpos[3 * bestBi];
        const jy = this.data.xpos[3 * bestBi + 1];
        const jz = Math.max(0.04, this.data.xpos[3 * bestBi + 2]);
        const tb = 3 * this._torsoBid;
        const ox = jx - this.data.xpos[tb];
        const oy = jy - this.data.xpos[tb + 1];
        const oz = (jz - this.data.xpos[tb + 2]) * 0.35 + 0.35;
        const oLen = Math.hypot(ox, oy, oz) || 1.0;
        this.audioEvents.push({
          type: 'spark',
          compact: true,
          delay: 0.018,
          intensity: clamp(0.50 + 0.42 * medInten, 0.50, 0.92),
          count: 5 + Math.round(medInten * 4) + Math.floor(Math.random() * 3), // 5–11 crisp joint sparks
          pos: [jx, jy, jz],
          dir: [ox / oLen, oy / oLen, oz / oLen],
        });
      }

      this._medHitAudioCd = 0.22;
    }

    // Medicine ball knocking a juggling ball mid-air
    if (medHitBall && this._medBallBallCd <= 0 && this._medQposAdr >= 0) {
      const qa = this._medQposAdr;
      this.audioEvents.push({
        type: 'medball_ball',
        intensity: 0.85,
        pos: [this.data.qpos[qa], this.data.qpos[qa + 1], this.data.qpos[qa + 2]],
      });
      this._medBallBallCd = 0.12;
    }

    // Medicine ball slamming/bouncing onto the studio floor
    if (medTouchedFloor && !this._prevMedFloor && this._medFloorCd <= 0 && this._medQposAdr >= 0) {
      const vImpact = Math.abs(preMedVz);
      if (vImpact > 0.55) {
        const qa = this._medQposAdr;
        this.audioEvents.push({
          type: 'medbounce',
          intensity: clamp(vImpact / 4.2, 0.20, 1.0),
          mass: this.medBallMass,
          pos: [this.data.qpos[qa], this.data.qpos[qa + 1], this.data.qpos[qa + 2]],
        });
        this._medFloorCd = 0.14;
      }
    }
    this._prevMedFloor = medTouchedFloor;

    // Robot torso / head / limbs crashing onto the studio floor — gated on genuine downward impact
    // velocity + clean airborne separation so resting/twitching limbs on the floor NEVER re-trigger!
    const anyBodyFloorContact =
      crashPeakByPart.torso > 30 ||
      crashPeakByPart.head > 25 ||
      crashPeakByPart.arm > 30 ||
      crashPeakByPart.leg > 40;
    const crashThresholds = { torso: 80, head: 48, arm: 55, leg: 75 };
    const minImpactVel = { torso: 0.55, head: 0.65, arm: 0.72, leg: 0.62 };
    const crashCooldowns = { torso: 0.75, head: 0.70, arm: 0.55, leg: 0.65 };
    const settledLongOnFloor = this._floorHitStep >= 0 && (this.stepCount - this._floorHitStep) > 55;
    if (!this._exploded) {
      for (const part of ['torso', 'head', 'arm', 'leg']) {
        const f = crashPeakByPart[part];
        const vDown = crashDownVelByPart[part];
        const prevF = this._prevCrashForce[part];
        const count = this._partCrashCount[part];
        const airSteps = this._partAirSteps[part];

        const minV = count === 0 ? minImpactVel[part] : Math.max(1.30, minImpactVel[part] * 2.0);
        const minF = count === 0 ? crashThresholds[part] : Math.max(165, crashThresholds[part] * 2.2);
        const minAir = count === 0 ? 2 : 4;
        const allowedAfterSettle = !settledLongOnFloor || vDown >= 1.85;

        if (
          count < 2 &&
          allowedAfterSettle &&
          f > minF &&
          vDown >= minV &&
          airSteps >= minAir &&
          prevF < 18.0 &&
          this._crashPartCd[part] <= 0
        ) {
          const vNorm = clamp(vDown / 2.6, 0.0, 1.0);
          const fNormInt = clamp(f / 650.0, 0.0, 1.0);
          const crashInten = clamp(0.65 * vNorm + 0.35 * fNormInt, 0.32, 1.0) * (count > 0 ? 0.72 : 1.0);
          this.audioEvents.push({
            type: 'crash',
            part,
            intensity: crashInten,
            pos: crashPosByPart[part],
          });
          // Immediate shower of sparks right out of the crashing joint/limb!
          if (crashPosByPart[part]) {
            this.audioEvents.push({
              type: 'spark',
              intensity: clamp(crashInten * 1.1, 0.55, 1.0),
              count: 24 + Math.floor(Math.random() * 20),
              pos: crashPosByPart[part],
            });
          }
          this._crashPartCd[part] = crashCooldowns[part];
          this._partCrashCount[part] = count + 1;
        }

        if (f < 12.0) {
          this._partAirSteps[part] = Math.min(99, airSteps + 1);
        } else {
          this._partAirSteps[part] = 0;
        }
        this._prevCrashForce[part] = f;
      }

      // Random chaotic short-circuit sparks spraying from damaged joints while fallen!
      if (this.fell && this._sparkJointBodyIds.length > 0) {
        this._nextSparkT -= this.dt;
        if (this._nextSparkT <= 0) {
          const bi = this._sparkJointBodyIds[Math.floor(Math.random() * this._sparkJointBodyIds.length)];
          const sx = this.data.xpos[3 * bi];
          const sy = this.data.xpos[3 * bi + 1];
          const sz = Math.max(0.03, this.data.xpos[3 * bi + 2]);
          this.audioEvents.push({
            type: 'spark',
            intensity: 0.52 + Math.random() * 0.48,
            count: 18 + Math.floor(Math.random() * 26),
            pos: [sx, sy, sz],
          });
          this._nextSparkT = 0.10 + Math.random() * 0.34;
        }
      }
    }
    this._prevBodyXpos.set(this._preBodyXpos);

    // 4. Solid hit bookkeeping
    if (this._medActive && this._medThrowImpulse >= solidThresh) {
      if (!this._medHitThisThrow) {
        this._medHitThisThrow = true;
        this.medHits += 1;
        this.medImpulses.push(Math.round(this._medThrowImpulse * 100) / 100);
        this.medDirs.push(this._medCurrDir);
        this._postHitTimer = 1.50;
        this.hitFlashSteps = 25;
        this.lastHitDir = this._medCurrDir;
        this.lastHitImp = this.medImpulses[this.medImpulses.length - 1];
      } else if (this.medImpulses.length > 0) {
        this.medImpulses[this.medImpulses.length - 1] = Math.round(this._medThrowImpulse * 100) / 100;
        this.lastHitImp = this.medImpulses[this.medImpulses.length - 1];
      }
    } else {
      if (this._postHitTimer > 0.0) {
        this._postHitTimer = Math.max(0.0, this._postHitTimer - this.dt);
      }
      if (this.hitFlashSteps > 0) {
        this.hitFlashSteps -= 1;
      }
    }

    this.stepCount += 1;
    this._timeSinceLastEvent += this.dt;
    this._timeSinceLastThrow += this.dt;
    for (let i = 0; i < this.actionDim; i++) {
      this._prevAction[i] = clamp(action[i], -1.0, 1.0);
    }

    // 5. Evaluate catches, throws, drops, stalls, falls — and run 3.0s aftermath after first drop!
    if (this.failed) {
      const pz = this.data.qpos[2];
      const upZ = this.data.xmat[9 * this._torsoBid + 8];
      const pelvisUpZ = this.data.xmat[9 * this._pelvisBid + 8];
      if (pz < 0.46 || upZ < 0.42 || pelvisUpZ < 0.42) {
        this.fell = true;
      }
      this.postFailSteps += 1;
    } else {
      this._evaluateEvents(everL, everR, everF);
    }

    // 6. Delayed robot explosion (probability 0.1): 1.00 s (50 steps) after hitting the floor,
    //    blow apart into constituent parts and play out for at least 1.80 s (90 steps) after!
    const fallPz = this.data.qpos[2];
    const fallVz = this.data.qvel[2];
    const fallUpZ = this.data.xmat[9 * this._torsoBid + 8];
    const fallPelUpZ = this.data.xmat[9 * this._pelvisBid + 8];
    const isLosingBalance =
      this.fell ||
      fallPz < 0.71 ||
      fallPelUpZ < 0.94 ||
      fallUpZ < 0.92 ||
      (fallPz < 0.73 && fallVz < -0.35);
    const hitFloorNow =
      (this.fell || fallPz < 0.56 || fallUpZ < 0.60 || fallPelUpZ < 0.60) &&
      (anyBodyFloorContact || (this.fell && fallPz < 0.38));

    if (this._floorHitStep < 0 && hitFloorNow) {
      this._floorHitStep = this.stepCount;
      if (this._willExplode) {
        this._explodeAtStep = this._floorHitStep + 50; // exact 1.00 s after floor impact
        this.postFailLimit = Math.max(this.postFailLimit, this.postFailSteps + 50 + 90);
      }
    }

    if (this._willExplode && !this._exploded && this._explodeAtStep >= 0) {
      const stepsUntilBoom = this._explodeAtStep - this.stepCount;
      if (stepsUntilBoom === 14 || stepsUntilBoom === 6) {
        const tb = 3 * this._torsoBid;
        this.audioEvents.push({
          type: 'spark',
          intensity: 1.0,
          count: 34,
          pos: [this.data.xpos[tb], this.data.xpos[tb + 1], Math.max(0.06, this.data.xpos[tb + 2])],
        });
      }
      if (stepsUntilBoom <= 0) {
        this._exploded = true;
        if (!this.failed) {
          this._markFailed('fell');
        }
        // Guarantee >= 1.80 s (90 steps) of dramatic debris playout AFTER the explosion!
        this.postFailLimit = Math.max(this.postFailLimit, this.postFailSteps + 90);
        const tb = 3 * this._torsoBid;
        const origin = [
          this.data.xpos[tb],
          this.data.xpos[tb + 1],
          Math.max(0.14, this.data.xpos[tb + 2]),
        ];
        this._applyBlastImpulseToBalls(origin);
        this.audioEvents.push({ type: 'explode', pos: origin });
      }
    }

    if (this.failed && this.postFailSteps >= this.postFailLimit) {
      this.done = true;
    }

    // One-shot dying Clank-O fall yell the instant the robot starts losing balance!
    if (isLosingBalance && !this._fallVoiceEmitted && !this._exploded) {
      this._fallVoiceEmitted = true;
      const hb = 3 * (this._headBid >= 0 ? this._headBid : this._torsoBid);
      this.audioEvents.push({
        type: 'voice_fall',
        pos: [this.data.xpos[hb], this.data.xpos[hb + 1], this.data.xpos[hb + 2]],
      });
    }
  }

  _applyBlastImpulseToBalls(origin) {
    const qpos = this.data.qpos;
    const qvel = this.data.qvel;
    const blastOne = (qa, va, scale) => {
      const dx = qpos[qa] - origin[0];
      const dy = qpos[qa + 1] - origin[1];
      const dz = qpos[qa + 2] - origin[2];
      const dist = Math.hypot(dx, dy, dz);
      if (dist > 1.8) return;
      const inv = 1.0 / (dist + 0.18);
      const kick = scale / (0.45 + dist);
      qvel[va] += dx * inv * kick;
      qvel[va + 1] += dy * inv * kick;
      qvel[va + 2] += Math.max(0.5, (dz * inv + 0.55) * kick * 0.70);
    };
    for (let i = 0; i < this.numBalls; i++) {
      blastOne(this._ballQposAdr[i], this._ballQvelAdr[i], 1.45);
    }
    if (this._medActive && this._medQposAdr >= 0) {
      blastOne(this._medQposAdr, this._medQvelAdr, 0.90);
    }
  }

  _markFailed(reason) {
    if (!this.failed) {
      this.failed = true;
      this.termReason = reason;
      this.postFailSteps = 0;
    }
    if (reason === 'fell') {
      this.fell = true;
    }
  }

  _evaluateEvents(everL, everR, everF) {
    const qpos = this.data.qpos;
    const px = qpos[0], py = qpos[1], pz = qpos[2];
    const upZ = this.data.xmat[9 * this._torsoBid + 8];
    const pelvisUpZ = this.data.xmat[9 * this._pelvisBid + 8];

    if (this._timeSinceLastEvent >= 1.15) {
      this._markFailed('stalled');
      return;
    }

    // Only mark as FELL on a genuine physical collapse (no artificial arena xy-drift cutoff!)
    if (pz < 0.46 || upZ < 0.42 || pelvisUpZ < 0.42) {
      this._markFailed('fell');
      return;
    }

    const sx = this.data.site_xpos;
    const lpx = sx[3 * this._leftPalmSid], lpy = sx[3 * this._leftPalmSid + 1], lpz = sx[3 * this._leftPalmSid + 2];
    const rpx = sx[3 * this._rightPalmSid], rpy = sx[3 * this._rightPalmSid + 1], rpz = sx[3 * this._rightPalmSid + 2];

    for (let i = 0; i < this.numBalls; i++) {
      const tr = this._ballTracks[i];
      if (!tr.active) continue;
      const qa = this._ballQposAdr[i];
      const va = this._ballQvelAdr[i];
      const bx = qpos[qa], by = qpos[qa + 1], bz = qpos[qa + 2];
      const bvx = this.data.qvel[va], bvy = this.data.qvel[va + 1], bvz = this.data.qvel[va + 2];
      const distL = Math.hypot(bx - lpx, by - lpy, bz - lpz);
      const distR = Math.hypot(bx - rpx, by - rpy, bz - rpz);

      const unthrownDrop =
        tr.inHand === -1 &&
        (!tr.validCascadeThrow || !tr.throwRewarded) &&
        tr.airborneTime >= 0.18 &&
        bvz < -0.5 &&
        distL > 0.14 &&
        distR > 0.14;

      if (everF[i] || bz < 0.12 || unthrownDrop || Math.hypot(bx - px, by - py) > 1.4) {
        this._markFailed(`ball_${i}_dropped`);
        return;
      }

      const inLeft = everL[i] && distL < 0.14;
      const inRight = everR[i] && distR < 0.14;
      const currHand = inLeft && (!inRight || distL <= distR) ? 0 : inRight ? 1 : -1;

      if (currHand !== -1) {
        if (tr.inHand === -1) {
          const validFlight =
            tr.validCascadeThrow &&
            tr.airborneTime >= 0.30 &&
            tr.flightMaxZ >= 1.42 &&
            currHand !== tr.lastHand;
          if (validFlight) {
            tr.pendingCatchCredit = true;
            this._timeSinceLastEvent = 0.0;
            tr.targetHand = 1 - currHand;
          } else {
            tr.pendingCatchCredit = false;
          }
          tr.inHand = currHand;
          tr.lastHand = currHand;
          tr.airborneTime = 0.0;
          tr.dwellTime = 0.0;
          tr.flightMaxZ = bz;
          tr.bestAirborneZ = Math.max(0.92, bz + 0.02);
          tr.bestCrossProg = 0.0;
          tr.crossedMidline = false;
          tr.throwRewarded = false;
          tr.validCascadeThrow = false;
          tr.apexRewarded = false;
        } else {
          const prevDwell = tr.dwellTime;
          tr.dwellTime += this.dt;
          if (tr.pendingCatchCredit && prevDwell < 0.05 && tr.dwellTime >= 0.05) {
            tr.pendingCatchCredit = false;
            this.catches += 1;
            this.cascadeCatches += 1;
            this._timeSinceLastEvent = 0.0;
            // Call out binary power-of-two catch milestones from 64 up to 512 (1000000000 - I wer' narrisch!)
            if (this.cascadeCatches === this._nextBinaryMilestone && this._nextBinaryMilestone <= 512) {
              const hb = 3 * (this._headBid >= 0 ? this._headBid : this._torsoBid);
              this.audioEvents.push({
                type: 'voice_milestone',
                catches: this.cascadeCatches,
                pos: [this.data.xpos[hb], this.data.xpos[hb + 1], this.data.xpos[hb + 2]],
              });
              this._nextBinaryMilestone *= 2;
            }
          }
        }
      } else {
        if (tr.inHand !== -1) {
          const distFrom = tr.inHand === 0 ? distL : distR;
          if (distFrom < 0.11 && bvz < 0.65 && tr.dwellTime < 0.12) {
            continue;
          }
          const fromHand = tr.inHand;
          tr.inHand = -1;
          tr.lastHand = fromHand;
          tr.targetHand = 1 - fromHand;
          tr.airborneTime = this.dt;
          tr.flightMaxZ = bz;
          tr.bestAirborneZ = Math.max(0.92, bz);
          tr.bestCrossProg = 0.0;
          tr.crossedMidline = false;
          tr.apexRewarded = false;

          const inTurn = fromHand === this._expectedThrowHand && this._timeSinceLastThrow >= 0.08;
          tr.validCascadeThrow = inTurn;
          if (bvz > 0.7 && !tr.throwRewarded) {
            if (inTurn) {
              tr.throwRewarded = true;
              this.throws += 1;
              this._timeSinceLastEvent = 0.0;
              this._timeSinceLastThrow = 0.0;
              this._expectedThrowHand = 1 - fromHand;
            } else {
              tr.throwRewarded = true;
              if (this.throws < 2 || this._timeSinceLastThrow < 0.06) {
                this._markFailed('out_of_turn_throw');
                return;
              } else {
                this._timeSinceLastThrow = 0.0;
                this._expectedThrowHand = 1 - fromHand;
              }
            }
          }
        } else {
          tr.airborneTime += this.dt;
          tr.flightMaxZ = Math.max(tr.flightMaxZ, bz);
          if (!tr.validCascadeThrow && bz > 1.02) {
            if (this.throws < 2) {
              this._markFailed('out_of_turn_throw');
              return;
            } else if (!tr.throwRewarded) {
              tr.throwRewarded = true;
            }
          }
        }

        if (tr.validCascadeThrow && tr.airborneTime >= 0.04) {
          const cappedZ = Math.min(bz, 1.74);
          if (cappedZ > tr.bestAirborneZ) {
            tr.bestAirborneZ = cappedZ;
            if (cappedZ >= 1.05 && !tr.throwRewarded) {
              tr.throwRewarded = true;
              this.throws += 1;
              this._timeSinceLastEvent = 0.0;
            }
          }
        }
      }
    }
  }

  /** Transform policy's onboard 3D ball estimates (heading-frame relative to torso) into world coords for visualization ONLY. */
  getTrackerWorldPositions(ballP, outArr) {
    const qpos = this.data.qpos;
    const qw = qpos[3], qx = qpos[4], qy = qpos[5], qz = qpos[6];
    const yaw = Math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const tb = 3 * this._torsoBid;
    const tx = this.data.xpos[tb], ty = this.data.xpos[tb + 1], tz = this.data.xpos[tb + 2];

    for (let i = 0; i < 5; i++) {
      const rx = ballP[11 * i];
      const ry = ballP[11 * i + 1];
      const rz = ballP[11 * i + 2];
      outArr[i][0] = tx + cy * rx - sy * ry;
      outArr[i][1] = ty + sy * rx + cy * ry;
      outArr[i][2] = tz + rz;
    }
  }

  getTotalImpulse() {
    let sum = 0.0;
    for (let i = 0; i < this.medImpulses.length; i++) sum += this.medImpulses[i];
    return sum;
  }

  dispose() {
    this._cforceBuf.delete();
    this.data.delete();
    this.model.delete();
  }
}
