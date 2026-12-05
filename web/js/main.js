/**
 * 100% Client-Side Unitree G1 5-Ball Stereo Juggling Controller.
 * Zero backend: runs official MuJoCo 4.0.1 WASM (`500 Hz` physics), authentic
 * zero-readback `256x256` Left/Right onboard pinhole stereo cameras, and lossless
 * FP32 `RoleStudentAC` neural inference completely inside the browser at 50 Hz + 120 FPS!
 */

import loadMujoco from '../vendor/mujoco/mujoco.js';
import { G1WasmEnv } from './sim_env.js?v=fullcol3';
import { RoleStudentPolicy } from './policy.js?v=fullcol3';
import { PinholeStereoCamera } from './stereo_camera.js?v=fullcol3';
import { JugglingStudioRenderer } from './stereo_renderer.js?v=fullcol3';

const PRESETS = {
  med32a: { seed: 4010, medMass: 3.2, autoMed: true, blind: false },  // Full-collision 36 catches, 3 hits (28.5 N·s)
  med32b: { seed: 4011, medMass: 3.2, autoMed: true, blind: false },  // Full-collision 34 catches, 3 hits (41.6 N·s)
  rand32: { seed: null, medMass: 3.2, autoMed: true, blind: false },
  clean0: { seed: 2504, medMass: 0.0, autoMed: false, blind: false }, // Verified 98 catches clean 0 kg
};

const dom = {
  viewport: document.getElementById('viewport'),
  loadingOverlay: document.getElementById('loading-overlay'),
  loadingStatus: document.getElementById('loading-status'),
  loadingBarFill: document.getElementById('loading-bar-fill'),
  connDot: document.getElementById('conn-dot'),
  hzBadge: document.getElementById('hz-badge'),
  fpsBadge: document.getElementById('fps-badge'),
  stepMsBadge: document.getElementById('step-ms-badge'),
  seedBadge: document.getElementById('seed-badge'),
  statCatches: document.getElementById('stat-catches'),
  statBest: document.getElementById('stat-best'),
  statThrows: document.getElementById('stat-throws'),
  statHits: document.getElementById('stat-hits'),
  statImp: document.getElementById('stat-imp'),
  statTime: document.getElementById('stat-time'),
  eventBanner: document.getElementById('event-banner'),
  controlDock: document.getElementById('control-dock'),
  btnToggleDock: document.getElementById('btn-toggle-dock'),
  btnPause: document.getElementById('btn-pause'),
  btnReset: document.getElementById('btn-reset'),
  chkAutoRestart: document.getElementById('chk-autorestart'),
  sliderMass: document.getElementById('slider-mass'),
  massReadout: document.getElementById('mass-readout'),
  chkAutoMed: document.getElementById('chk-automed'),
  btnHurlCam: document.getElementById('btn-hurl-cam'),
  btnBlind: document.getElementById('btn-blind'),
  blindLabel: document.getElementById('blind-label'),
  chkTracker: document.getElementById('chk-tracker'),
  chkTrails: document.getElementById('chk-trails'),
  chkFollow: document.getElementById('chk-follow'),
  stereoCanvas: document.getElementById('stereo-canvas'),
  pipMeta: document.querySelector('.pip-meta'),
  pipBlindMask: document.getElementById('pip-blind-mask'),
};

let env = null;
let policy = null;
let stereoCam = null;
let studio = null;
let stereoCtx = null;
let pipImageData = null;

// Pose interpolation buffers (Float32 copies of MuJoCo Float64 xpos/xquat)
let prevXpos = null;
let currXpos = null;
let prevXquat = null;
let currXquat = null;
const trackerWorldPts = [
  [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
];

// Runtime state
let activePreset = 'med32a';
let paused = false;
let speed = 1.0;
let blind = false;
let autoRestart = true;
let bestCatches = 0;
let doneWaitUntilMs = 0;
let sliderDragging = false;
let lastStereoLockText = '5/5 lock · 0.8cm';

// Timing & telemetry
let lastFrameMs = performance.now();
let accumulator = 0.0;
let simStepMsEma = 5.0;
let simHzEma = 50.0;
let simStepsWindow = 0;
let simHzLastMs = performance.now();
let fpsFrames = 0;
let fpsLastMs = performance.now();

function setLoading(pct, text) {
  dom.loadingBarFill.style.width = `${Math.round(pct)}%`;
  dom.loadingStatus.textContent = text;
}

function snapPosesFromEnv() {
  currXpos.set(env.data.xpos);
  currXquat.set(env.data.xquat);
  prevXpos.set(currXpos);
  prevXquat.set(currXquat);
  studio.resetPelvisAnchor(currXpos);
  studio.clearTrails();
}

function advancePosesFromEnv() {
  prevXpos.set(currXpos);
  prevXquat.set(currXquat);
  currXpos.set(env.data.xpos);
  currXquat.set(env.data.xquat);

  const nb = env.model.nbody;
  for (let bi = 0; bi < nb; bi++) {
    const o = bi * 3;
    const dx = currXpos[o] - prevXpos[o];
    const dy = currXpos[o + 1] - prevXpos[o + 1];
    const dz = currXpos[o + 2] - prevXpos[o + 2];
    if (dx * dx + dy * dy + dz * dz > 0.64) {
      prevXpos[o] = currXpos[o];
      prevXpos[o + 1] = currXpos[o + 1];
      prevXpos[o + 2] = currXpos[o + 2];
      const qo = bi * 4;
      prevXquat[qo] = currXquat[qo];
      prevXquat[qo + 1] = currXquat[qo + 1];
      prevXquat[qo + 2] = currXquat[qo + 2];
      prevXquat[qo + 3] = currXquat[qo + 3];
    }
  }
}

function computeStereoDiagText() {
  if (blind) return '0/5 lock · BLINDED';
  const tb = 3 * env._torsoBid;
  const tx = env.data.xpos[tb], ty = env.data.xpos[tb + 1], tz = env.data.xpos[tb + 2];
  const pm = env.data.xmat;
  const pOff = 9 * env._pelvisBid;
  let validCnt = 0;
  let errSum = 0.0;
  for (let bi = 0; bi < 5; bi++) {
    if (policy.stereo[bi * 10 + 3] > 0.5) {
      const qa = env._ballQposAdr[bi];
      const dx = env.data.qpos[qa] - tx;
      const dy = env.data.qpos[qa + 1] - ty;
      const dz = env.data.qpos[qa + 2] - tz;
      const rpx = pm[pOff] * dx + pm[pOff + 3] * dy + pm[pOff + 6] * dz;
      const rpy = pm[pOff + 1] * dx + pm[pOff + 4] * dy + pm[pOff + 7] * dz;
      const rpz = pm[pOff + 2] * dx + pm[pOff + 5] * dy + pm[pOff + 8] * dz;
      errSum += Math.hypot(
        policy.stereo[bi * 10] - rpx,
        policy.stereo[bi * 10 + 1] - rpy,
        policy.stereo[bi * 10 + 2] - rpz
      ) * 100.0;
      validCnt += 1;
    }
  }
  const meanErr = validCnt > 0 ? (errSum / validCnt).toFixed(1) : '--';
  return `${validCnt}/5 lock · ${meanErr}cm`;
}

function resetEpisode(opts = {}) {
  const seed = 'seed' in opts ? opts.seed : env.seed;
  const medMass = 'medMass' in opts ? opts.medMass : env.medBallMass;
  const autoMed = 'autoMed' in opts ? opts.autoMed : env.autoMed;
  if ('blind' in opts) blind = Boolean(opts.blind);

  env.reset(seed, medMass, autoMed);
  policy.resetHidden();
  paused = false;
  accumulator = 0.0;
  doneWaitUntilMs = 0;

  snapPosesFromEnv();
  studio.setBlindVisuals(blind);
  stereoCam.render(env.data.xpos, env.data.xquat, blind);
  stereoCam.blitToPip(stereoCtx, pipImageData, blind);
  updateHud();
}

function stepSimOnce() {
  const t0 = performance.now();

  // 1. Render authentic 256x256 Left/Right onboard pinhole stereo eyes (zero GPU readback!)
  const { leftRGBA, rightRGBA } = stereoCam.render(env.data.xpos, env.data.xquat, blind);
  if (env.stepCount % 2 === 0) {
    stereoCam.blitToPip(stereoCtx, pipImageData, blind);
  }

  // 2. Read strictly onboard noisy proprioception (joints + IMU + touch + prevAction)
  const proprio = env.getProprio();

  // 3. Strictly onboard RoleStudentAC inference (top-to-bottom RGBA -> flipY = false)
  const action = policy.step(leftRGBA, rightRGBA, proprio, false);

  // Sample true same-step stereo triangulation lock diagnostic every 5 steps
  if (env.stepCount % 5 === 0) {
    lastStereoLockText = computeStereoDiagText();
  }

  // 4. Advance 500 Hz MuJoCo WASM physics (10 substeps = 20 ms)
  env.step(action);
  advancePosesFromEnv();

  // 5. Update trails + optional 3D stereo tracker overlay
  studio.updateTrailsFromXpos(currXpos);
  if (studio.trackerGroup.visible) {
    env.getTrackerWorldPositions(policy.ballP, trackerWorldPts);
    studio.updateTrackerOverlay(trackerWorldPts);
  }

  if (env.done) {
    doneWaitUntilMs = performance.now() + 150;
    stereoCam.render(env.data.xpos, env.data.xquat, blind);
    stereoCam.blitToPip(stereoCtx, pipImageData, blind);
  }

  const dtMs = performance.now() - t0;
  simStepMsEma = 0.9 * simStepMsEma + 0.1 * dtMs;
  simStepsWindow += 1;
}

function updateHud() {
  const catches = env.cascadeCatches;
  if (catches > bestCatches) bestCatches = catches;

  dom.statCatches.textContent = String(catches);
  dom.statBest.textContent = `BEST ${bestCatches}`;
  dom.statThrows.textContent = String(env.throws);
  dom.statHits.textContent = String(env.medHits);
  dom.statImp.textContent = `${env.getTotalImpulse().toFixed(1)} N·s`;
  dom.statTime.textContent = (env.stepCount * env.dt).toFixed(2);
  dom.hzBadge.textContent = `${simHzEma.toFixed(1)} Hz sim`;
  dom.stepMsBadge.textContent = `${simStepMsEma.toFixed(1)} ms/step`;
  dom.seedBadge.textContent = `Seed ${env.seed}`;
  if (dom.pipMeta) {
    dom.pipMeta.textContent = blind ? '0/5 lock · BLINDED' : lastStereoLockText;
  }

  dom.btnPause.textContent = paused ? 'Resume' : 'Pause';
  dom.chkAutoRestart.checked = autoRestart;
  dom.chkAutoMed.checked = env.autoMed;
  if (!sliderDragging) {
    dom.sliderMass.value = String(env.medBallMass);
  }
  dom.massReadout.textContent = env.medBallMass <= 0.05 ? 'OFF' : `${env.medBallMass.toFixed(1)} kg`;

  document.querySelectorAll('.seg-btn').forEach((b) => {
    b.classList.toggle('active', Math.abs(parseFloat(b.dataset.speed) - speed) < 0.05);
  });

  dom.btnBlind.classList.toggle('on', blind);
  dom.blindLabel.textContent = blind ? 'BLIND-EYE ABLATION: ON' : 'BLIND-EYE ABLATION: OFF';
  dom.pipBlindMask.classList.toggle('hidden', !blind);
  studio.setBlindVisuals(blind);

  const b = dom.eventBanner;
  if (env.hitFlashSteps > 0) {
    b.className = 'event-banner hit';
    b.textContent = `SOLID ${env.medBallMass.toFixed(1)} kg HIT · ${env.lastHitDir} · ${env.lastHitImp.toFixed(2)} N·s`;
  } else if (blind) {
    b.className = 'event-banner blind';
    b.textContent = 'BLIND-EYE ABLATION ACTIVE · ROBOT STEREO INPUT ZEROED';
  } else if (env.failed && !env.done) {
    b.className = 'event-banner done';
    const why = env.fell ? 'FELL' : env.termReason.toUpperCase();
    const rem = Math.max(0, (env.postFailLimit - env.postFailSteps) * env.dt).toFixed(1);
    b.textContent = `DROPPED (${why}) · ${catches} CATCHES · ${env.medHits} HITS · ${autoRestart ? `RESTART IN ${rem}s` : `${rem}s`}`;
  } else if (env.done) {
    b.className = 'event-banner done';
    const why = env.fell ? 'FELL' : env.termReason.toUpperCase();
    b.textContent = `EPISODE ENDED (${why}) · ${catches} CATCHES · ${env.medHits} HITS${autoRestart ? ' · RESTARTING…' : ''}`;
  } else {
    b.className = 'event-banner hidden';
  }
}

function animate(now) {
  requestAnimationFrame(animate);
  const dtReal = Math.min(Math.max((now - lastFrameMs) / 1000, 0), 0.08);
  lastFrameMs = now;

  if (!paused) {
    if (env.done) {
      if (autoRestart && now >= doneWaitUntilMs) {
        resetEpisode({ seed: null });
      }
    } else {
      accumulator += dtReal * speed;
      const stepDt = env.dt;
      let ran = 0;
      while (accumulator >= stepDt && ran < 2 && !env.done) {
        stepSimOnce();
        accumulator -= stepDt;
        ran += 1;
      }
      if (accumulator > stepDt * 2) {
        accumulator = stepDt;
      }
    }
  }

  const alpha = paused || env.done ? 1.0 : Math.min(1.0, Math.max(0.0, accumulator / env.dt));
  studio.renderStudio(prevXpos, currXpos, prevXquat, currXquat, alpha);

  fpsFrames += 1;
  if (now - fpsLastMs >= 500) {
    const fps = (fpsFrames * 1000) / (now - fpsLastMs);
    dom.fpsBadge.textContent = `${Math.round(fps)} FPS`;
    fpsFrames = 0;
    fpsLastMs = now;
  }

  if (now - simHzLastMs >= 500) {
    const measHz = (simStepsWindow * 1000) / (now - simHzLastMs);
    simHzEma = paused || env.done ? 0.0 : (0.65 * simHzEma + 0.35 * measHz);
    simStepsWindow = 0;
    simHzLastMs = now;
  }

  updateHud();
}

function hurlFromCamera() {
  if (!env || env.done) return;
  const cam = studio.camera.position;
  env.manualThrow('RANDOM', [cam.x, cam.y, cam.z]);
  advancePosesFromEnv();
  updateHud();
}

function bindUI() {
  dom.btnToggleDock.addEventListener('click', () => {
    dom.controlDock.classList.toggle('collapsed');
  });

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activePreset = btn.dataset.preset;
      document.querySelectorAll('.preset-btn').forEach((b) => b.classList.toggle('active', b === btn));
      const p = PRESETS[activePreset];
      if (p) resetEpisode(p);
    });
  });

  dom.btnPause.addEventListener('click', () => {
    paused = !paused;
    updateHud();
  });

  dom.btnReset.addEventListener('click', () => {
    const p = PRESETS[activePreset] || PRESETS.rand32;
    resetEpisode(p);
  });

  document.querySelectorAll('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      speed = parseFloat(btn.dataset.speed) || 1.0;
      updateHud();
    });
  });

  dom.chkAutoRestart.addEventListener('change', () => {
    autoRestart = dom.chkAutoRestart.checked;
  });

  dom.sliderMass.addEventListener('pointerdown', () => { sliderDragging = true; });
  dom.sliderMass.addEventListener('pointerup', () => { sliderDragging = false; });
  dom.sliderMass.addEventListener('input', () => {
    const m = parseFloat(dom.sliderMass.value);
    env.setMedMass(m);
    if (m <= 0.05) {
      env._medNextLaunchT = 1e9;
    } else if (env.autoMed && env._medNextLaunchT > 1e6) {
      env._medNextLaunchT = env.stepCount * env.dt + 0.6;
    }
    dom.massReadout.textContent = m <= 0.05 ? 'OFF' : `${m.toFixed(1)} kg`;
  });

  dom.chkAutoMed.addEventListener('change', () => {
    env.autoMed = dom.chkAutoMed.checked;
    if (!env.autoMed) {
      env._medNextLaunchT = 1e9;
    } else if (env.medBallMass > 0.0) {
      env._medNextLaunchT = env.stepCount * env.dt + 0.5;
    }
  });

  document.querySelectorAll('.throw-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (!env.done) {
        env.manualThrow(btn.dataset.dir, null);
        advancePosesFromEnv();
        updateHud();
      }
    });
  });

  dom.btnHurlCam.addEventListener('click', hurlFromCamera);

  dom.btnBlind.addEventListener('click', () => {
    blind = !blind;
    studio.setBlindVisuals(blind);
    if (blind) stereoCam.blitToPip(stereoCtx, pipImageData, true);
    updateHud();
  });

  dom.chkTracker.addEventListener('change', () => {
    studio.trackerGroup.visible = dom.chkTracker.checked;
  });

  dom.chkTrails.addEventListener('change', () => {
    studio.trailGroup.visible = dom.chkTrails.checked;
  });

  dom.chkFollow.addEventListener('change', () => {
    studio.followPelvis = dom.chkFollow.checked;
  });

  document.querySelectorAll('.cam-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      studio.setCameraPreset(btn.dataset.cam);
      document.querySelectorAll('.cam-btn').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    const k = e.key.toLowerCase();
    if (k === 'w') { env.manualThrow('FRONT', null); advancePosesFromEnv(); }
    else if (k === 'a') { env.manualThrow('LEFT', null); advancePosesFromEnv(); }
    else if (k === 's') { env.manualThrow('BACK', null); advancePosesFromEnv(); }
    else if (k === 'd') { env.manualThrow('RIGHT', null); advancePosesFromEnv(); }
    else if (e.code === 'Space') {
      e.preventDefault();
      hurlFromCamera();
    } else if (k === 'p') {
      paused = !paused;
      updateHud();
    } else if (k === 'r') {
      const p = PRESETS[activePreset] || PRESETS.rand32;
      resetEpisode(p);
    } else if (k === 'b') {
      blind = !blind;
      studio.setBlindVisuals(blind);
      if (blind) stereoCam.blitToPip(stereoCtx, pipImageData, true);
      updateHud();
    } else if (k === 't') {
      dom.chkTracker.checked = !dom.chkTracker.checked;
      studio.trackerGroup.visible = dom.chkTracker.checked;
    } else if (k === 'm') {
      dom.chkTrails.checked = !dom.chkTrails.checked;
      studio.trailGroup.visible = dom.chkTrails.checked;
    }
  });
}

async function main() {
  try {
    setLoading(6, 'Fetching manifest, MuJoCo 4.0.1 WASM, and neural weights…');

    const manifestResp = await fetch('./assets/policy_manifest.json?v=fullcol3', { cache: 'no-store' });
    if (!manifestResp.ok) throw new Error(`HTTP ${manifestResp.status} loading policy_manifest.json`);
    const manifest = await manifestResp.json();

    const totalAssets = manifest.stlFiles.length + 3;
    let doneAssets = 0;
    const bump = (label) => {
      doneAssets += 1;
      const pct = 8 + (84 * doneAssets) / totalAssets;
      setLoading(pct, label);
    };

    const stlBytesMap = new Map();
    const [mj, xmlText, weightsAb] = await Promise.all([
      loadMujoco().then((m) => { bump('MuJoCo 4.0.1 WASM ready'); return m; }),
      fetch('./assets/scene.xml?v=fullcol3', { cache: 'no-store' }).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading scene.xml`);
        return r.text();
      }).then((t) => { bump('Loaded Unitree G1 scene XML'); return t; }),
      fetch('./assets/policy_fp32.bin').then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading policy_fp32.bin`);
        return r.arrayBuffer();
      }).then((ab) => { bump('Loaded RoleStudentAC neural weights (13 MB)'); return ab; }),
      ...manifest.stlFiles.map(async (fname) => {
        const r = await fetch(`./assets/meshes/${encodeURIComponent(fname)}`);
        if (!r.ok) throw new Error(`HTTP ${r.status} loading ${fname}`);
        const ab = await r.arrayBuffer();
        stlBytesMap.set(fname, new Uint8Array(ab));
        bump(`Loading Unitree G1 meshes (${stlBytesMap.size}/${manifest.stlFiles.length})…`);
      }),
    ]);

    setLoading(94, 'Compiling MuJoCo WASM model & 3D studio scene…');
    env = new G1WasmEnv(mj, manifest, xmlText, stlBytesMap);
    policy = new RoleStudentPolicy(manifest, weightsAb);
    stereoCam = new PinholeStereoCamera(manifest.imgSize, manifest.fovyDeg, env);
    studio = new JugglingStudioRenderer(dom.viewport);

    stereoCtx = dom.stereoCanvas.getContext('2d');
    pipImageData = stereoCtx.createImageData(256, 128);

    const sceneManifest = env.buildSceneManifest();
    studio.buildFromManifest(sceneManifest, stlBytesMap);

    prevXpos = new Float32Array(env.model.nbody * 3);
    currXpos = new Float32Array(env.model.nbody * 3);
    prevXquat = new Float32Array(env.model.nbody * 4);
    currXquat = new Float32Array(env.model.nbody * 4);

    bindUI();
    resetEpisode(PRESETS.med32a);

    dom.connDot.className = 'status-dot live';
    setLoading(100, 'Ready!');
    dom.loadingOverlay.classList.add('hidden');
    lastFrameMs = performance.now();
    simHzLastMs = lastFrameMs;
    fpsLastMs = lastFrameMs;
    requestAnimationFrame(animate);
  } catch (err) {
    console.error(err);
    dom.connDot.className = 'status-dot error';
    dom.loadingStatus.textContent = `Boot error: ${err.message}`;
  }
}

main();
