/**
 * Pure client-side Unitree G1 5-ball juggling environment wrapping official
 * Google DeepMind `@mujoco/mujoco@4.0.1` WebAssembly (`500 Hz` physics, `50 Hz` control).
 *
 * Matches `robot_juggler/env.py` Stage-3 5-ball cascade physics, 20 ms actuator
 * latency + low-pass filter, 360-deg medicine ball launcher, exact contact-force
 * impulse integration (`DoubleBuffer`), and strict catch/throw/drop detection.
 */

export const BALL_RADIUS = 0.0335;
export const MED_BALL_RADIUS = 0.11;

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
    this.medBallMass = 3.2;
    this.medBallInterval = [1.1, 1.7];
    this.autoMed = true;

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
    this.reset(2504, 3.2, true);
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

    // Hand & floor geoms for contact detection
    this._floorGid = this._name2id(OBJ.mjOBJ_GEOM, 'floor');
    this._leftHandGeoms = new Set();
    this._rightHandGeoms = new Set();
    for (let g = 0; g < m.ngeom; g++) {
      const bname = this._id2name(OBJ.mjOBJ_BODY, m.geom_bodyid[g]);
      if (bname.startsWith('left_hand') || bname === 'left_wrist_yaw_link') {
        this._leftHandGeoms.add(g);
      } else if (bname.startsWith('right_hand') || bname === 'right_wrist_yaw_link') {
        this._rightHandGeoms.add(g);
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
  }

  _launchMedBall() {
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
    const tHit = this._rng.uniform(0.36, 0.44);
    const predCore = [core[0] + 0.30 * pvx * tHit, core[1] + 0.30 * pvy * tHit, core[2]];

    if (!this._medQuadQueue.length) {
      this._medQuadQueue = this._rng.permutation([0, 1, 2, 3]);
    }
    const quad = this._medQuadQueue.shift();
    const qNames = ['FRONT', 'LEFT', 'BACK', 'RIGHT'];
    this._medCurrDir = qNames[quad];

    const qw = qpos[3], qx = qpos[4], qy = qpos[5], qz = qpos[6];
    const robotYaw = Math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
    const azim = robotYaw + quad * (0.5 * Math.PI) + this._rng.uniform(-0.55, 0.55);
    const dist = this._rng.uniform(1.00, 1.25);
    const z0 = predCore[2] + this._rng.uniform(-0.08, 0.18);
    const startPos = [predCore[0] + dist * Math.cos(azim), predCore[1] + dist * Math.sin(azim), z0];

    const tgt = [predCore[0], predCore[1], predCore[2] + this._rng.uniform(-0.06, 0.08)];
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
  }

  manualThrow(direction = 'RANDOM', origin = null) {
    if (this.done || this._medQposAdr < 0) return;
    const effMass = this.medBallMass > 0.05 ? this.medBallMass : 3.2;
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
      let cx = origin[0] - core[0];
      let cy = origin[1] - core[1];
      const norm = Math.hypot(cx, cy);
      if (norm < 1e-3) { cx = 1.0; cy = 0.0; }
      else { cx /= norm; cy /= norm; }

      const dist = 1.12;
      const startPos = [core[0] + dist * cx, core[1] + dist * cy, core[2] + 0.08];
      const tHit = 0.40;
      const pvx = clamp(qvel[0], -1.2, 1.2);
      const pvy = clamp(qvel[1], -1.2, 1.2);
      const tgt = [core[0] + 0.30 * pvx * tHit, core[1] + 0.30 * pvy * tHit, core[2]];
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
      this.mj.mj_forward(this.model, this.data);
      return;
    }

    const dirMap = { FRONT: 0, LEFT: 1, BACK: 2, RIGHT: 3 };
    if (direction in dirMap) {
      this._medQuadQueue = [dirMap[direction]];
    }
    this._launchMedBall();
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

  step(action) {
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
        this._launchMedBall();
      } else if (this._medActive) {
        this._medFlightT += this.dt;
        const parkT = Math.min(1.05, Math.max(0.80, this.medBallInterval[1]));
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

    // 3. Step 500 Hz physics (10 substeps) + accumulate contacts & medball impulse
    const everL = [false, false, false, false, false];
    const everR = [false, false, false, false, false];
    const everF = [false, false, false, false, false];
    const dtSub = 0.002;
    const solidThresh = Math.max(3.0, 2.4 * this.medBallMass);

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

        // Medicine ball contact force norm (N) -> physical impulse (N*s)
        if (this._medActive && (g1 === this._medBallGid || g2 === this._medBallGid)) {
          const otherMed = g1 === this._medBallGid ? g2 : g1;
          if (otherMed !== this._floorGid && !this._ballGeomToIdx.has(otherMed)) {
            this.mj.mj_contactForce(this.model, this.data, ci, this._cforceBuf);
            const fv = this._cforceBuf.GetView();
            const fNorm = Math.hypot(fv[0], fv[1], fv[2]);
            if (fNorm > 0.0) {
              this._medThrowImpulse += fNorm * dtSub;
            }
          }
        }
      }
      contacts.delete();
    }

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
      if (pz < 0.54 || upZ < 0.65 || pelvisUpZ < 0.65) {
        this.fell = true;
      }
      this.postFailSteps += 1;
      if (this.postFailSteps >= this.postFailLimit) {
        this.done = true;
      }
    } else {
      this._evaluateEvents(everL, everR, everF);
      if (this.stepCount >= this.maxSteps && !this.failed) {
        this.done = true;
        this.termReason = 'max_time';
      }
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
    const xyDrift = Math.hypot(px, py);

    if (this._timeSinceLastEvent >= 1.15) {
      this._markFailed('stalled');
      return;
    }

    const maxDrift = this.medBallMass > 0.0 ? 4.5 : 0.9;
    if (pz < 0.54 || upZ < 0.65 || pelvisUpZ < 0.65 || xyDrift > maxDrift) {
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
