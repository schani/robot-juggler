/**
 * 100% Client-Side Unitree G1 5-Ball Stereo Juggling Controller.
 * Zero backend: runs official MuJoCo 4.0.1 WASM (`500 Hz` physics), authentic
 * zero-readback `256x256` Left/Right onboard pinhole stereo cameras, lossless
 * FP32 `RoleStudentAC` neural inference, and Web Audio foley & servo sound synthesis
 * completely inside the browser at 50 Hz + 120 FPS.
 */

import loadMujoco from '../vendor/mujoco/mujoco.js';
import { G1WasmEnv } from './sim_env.js?v=mb2';
import { RoleStudentPolicy } from './policy.js?v=mob13';
import { PinholeStereoCamera } from './stereo_camera.js?v=mob13';
import { JugglingStudioRenderer } from './stereo_renderer.js?v=perf1';
import { JugglingSoundEngine } from './sound_engine.js?v=mb1';

const BEST_STORAGE_KEY = 'g1_juggler_best_catches_v2';

function loadBestCatches() {
  try {
    // Clear legacy key that may hold pre-release test runs from development
    window.localStorage.removeItem('g1_juggler_best_catches_v1');
    const raw = window.localStorage.getItem(BEST_STORAGE_KEY);
    const val = parseInt(raw, 10);
    return Number.isFinite(val) && val > 0 ? val : 0;
  } catch (_) {
    return 0;
  }
}

function saveBestCatches(val) {
  try {
    window.localStorage.setItem(BEST_STORAGE_KEY, String(val));
  } catch (_) {}
}

const dom = {
  viewport: document.getElementById('viewport'),
  loadingOverlay: document.getElementById('loading-overlay'),
  loadingStatus: document.getElementById('loading-status'),
  loadingBarFill: document.getElementById('loading-bar-fill'),
  connDot: document.getElementById('conn-dot'),
  hzBadge: document.getElementById('hz-badge'),
  fpsBadge: document.getElementById('fps-badge'),
  stepMsBadge: document.getElementById('step-ms-badge'),
  statCatches: document.getElementById('stat-catches'),
  statBest: document.getElementById('stat-best'),
  statHits: document.getElementById('stat-hits'),
  statImp: document.getElementById('stat-imp'),
  statTime: document.getElementById('stat-time'),
  btnAudioUnlock: document.getElementById('btn-audio-unlock'),
  audioUnlockLabel: document.getElementById('audio-unlock-label'),
  eventBanner: document.getElementById('event-banner'),
  btnPause: document.getElementById('btn-pause'),
  btnReset: document.getElementById('btn-reset'),
  sliderMass: document.getElementById('slider-mass'),
  massReadout: document.getElementById('mass-readout'),
  chkAutoMed: document.getElementById('chk-automed'),
  btnHurlCam: document.getElementById('btn-hurl-cam'),
  controlDock: document.getElementById('control-dock'),
  btnCloseDock: document.getElementById('btn-close-dock'),
  btnMobileHurl: document.getElementById('btn-mobile-hurl'),
  btnMobileEyes: document.getElementById('btn-mobile-eyes'),
  btnMobileControls: document.getElementById('btn-mobile-controls'),
  stereoPip: document.getElementById('stereo-pip'),
  stereoCanvas: document.getElementById('stereo-canvas'),
  pipMeta: document.querySelector('.pip-meta'),
};

let env = null;
let policy = null;
let stereoCam = null;
let studio = null;
let sound = null;
let stereoCtx = null;
let pipImageData = null;

// Pose interpolation buffers (Float32 copies of MuJoCo Float64 xpos/xquat)
let prevXpos = null;
let currXpos = null;
let prevXquat = null;
let currXquat = null;

// Runtime state
let paused = false;
let speed = 1.0;
let bestCatches = loadBestCatches();
let episodeTargetRecord = bestCatches;
let recordBrokenSpoken = false;
let soCloseSpoken = false;
let doneWaitUntilMs = 0;
let sliderDragging = false;
let lastStereoLockText = '5/5 lock · 0.8cm';

// Timing & telemetry
let lastFrameMs = performance.now();
let accumulator = 0.0;
let simStepMsEma = 5.0;
let renderMsEma = 4.0;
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
  studio.clearSparks();
  studio.clearExplosion();
  studio.resetTelemetry();
}

function drawStereoStaticSnow() {
  const data = pipImageData.data;
  for (let i = 0; i < data.length; i += 4) {
    const v = 18 + ((Math.random() * 72) | 0);
    data[i] = v;
    data[i + 1] = v + 6;
    data[i + 2] = v + 14;
    data[i + 3] = 255;
  }
  stereoCtx.putImageData(pipImageData, 0, 0);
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

function resetEpisode(medMass = env.medBallMass, autoMed = env.autoMed) {
  // Always start from a fresh random seed
  env.reset(null, medMass, autoMed);
  policy.resetHidden();
  if (sound) sound.onReset();
  episodeTargetRecord = bestCatches;
  recordBrokenSpoken = false;
  soCloseSpoken = false;
  paused = false;
  accumulator = 0.0;
  doneWaitUntilMs = 0;

  snapPosesFromEnv();
  stereoCam.render(env.data.xpos, env.data.xquat, false);
  stereoCam.blitToPip(stereoCtx, pipImageData, false);
  updateHud();
}

let zeroAction = null;

function stepSimOnce() {
  const t0 = performance.now();

  let action;
  let proprio = null;
  if (env._exploded) {
    // Head & stereo cameras have detonated: show static snow on onboard eyes & coast balls
    if (env.stepCount % 2 === 0) {
      drawStereoStaticSnow();
    }
    lastStereoLockText = 'NO SIGNAL';
    if (!zeroAction || zeroAction.length !== env.actionDim) {
      zeroAction = new Float32Array(env.actionDim);
    }
    action = zeroAction;
  } else {
    // 1. Render authentic 256x256 Left/Right onboard pinhole stereo eyes (zero GPU readback)
    const { leftRGBA, rightRGBA } = stereoCam.render(env.data.xpos, env.data.xquat, false);
    if (env.stepCount % 2 === 0) {
      stereoCam.blitToPip(stereoCtx, pipImageData, false);
    }

    // 2. Read strictly onboard noisy proprioception (joints + IMU + touch + prevAction)
    proprio = env.getProprio();

    // 3. Strictly onboard RoleStudentAC inference (top-to-bottom RGBA -> flipY = false)
    action = policy.step(leftRGBA, rightRGBA, proprio, false);

    if (env.stepCount % 5 === 0) {
      lastStereoLockText = computeStereoDiagText();
    }
  }

  // 4. Advance 500 Hz MuJoCo WASM physics (10 substeps = 20 ms)
  env.step(action);
  advancePosesFromEnv();

  // 5. Dispatch real physical audio + 3D joint spark bursts & explosion VFX synced 1:1 with MuJoCo events
  const evs = env.consumeAudioEvents();
  const hasExplode = env._exploded || evs.some((e) => e.type === 'explode');
  if (hasExplode) {
    // Once exploded, immediately kill all speech and block any voice events for the rest of the episode
    if (sound) sound.stopSpeechImmediate();
    for (const ev of evs) {
      if (ev.type.startsWith('voice_')) ev.type = 'noop';
    }
  }
  const hasMilestone = evs.some((e) => e.type === 'voice_milestone');

  // If the robot was mid number/record call-out and drops, immediately cut it off into the fall yell!
  if (
    env.failed &&
    !env._exploded &&
    !env._fallVoiceEmitted &&
    sound &&
    sound.isCalloutSpeechPlaying()
  ) {
    env._fallVoiceEmitted = true;
    for (const ev of evs) {
      if (ev.type === 'voice_milestone' || ev.type === 'voice_record') ev.type = 'noop';
    }
    evs.push({ type: 'voice_fall', pos: env.getJointMotionMetrics().headPos });
  }

  const hasFallVoice = evs.some((e) => e.type === 'voice_fall');
  if (hasFallVoice) {
    // Fall yell always overrides any simultaneous number/record call-out on the same tick
    for (const ev of evs) {
      if (ev.type === 'voice_milestone' || ev.type === 'voice_record') ev.type = 'noop';
    }
  }

  // Celebrate when breaking the saved personal record above 64 catches ("Yes!", "Boom!", "There!", "Oh yeah!")
  if (
    !env.failed &&
    !hasFallVoice &&
    !recordBrokenSpoken &&
    !hasMilestone &&
    env.cascadeCatches > 64 &&
    env.cascadeCatches > episodeTargetRecord
  ) {
    recordBrokenSpoken = true;
    evs.push({ type: 'voice_record', pos: env.getJointMotionMetrics().headPos });
  }

  // Special "So close..." fall yell when close to a saved record (>= 64 catches) without beating it
  const rec = episodeTargetRecord;
  const c = env.cascadeCatches;
  const closeMargin = Math.max(8, Math.round(rec * 0.15));
  const isCloseToRecord = rec >= 64 && c <= rec && rec - c <= closeMargin;

  if (isCloseToRecord) {
    for (const ev of evs) {
      if (ev.type === 'voice_fall') {
        if (!soCloseSpoken) {
          ev.type = 'voice_so_close';
          soCloseSpoken = true;
        } else {
          ev.type = 'noop';
        }
      }
    }
  }

  if (evs.length) {
    for (const ev of evs) {
      if (ev.type === 'spark' && ev.pos) {
        studio.emitSparkBurst(ev.pos, ev.count, ev.intensity, Boolean(ev.compact), ev.dir || null);
      } else if ((ev.type === 'medhit' || ev.type === 'medbounce' || ev.type === 'crash') && ev.pos) {
        studio.emitDustPuff(ev.pos, ev.intensity || 0.7, false);
      } else if (ev.type === 'explode' && ev.pos) {
        studio.triggerExplosion(ev.pos);
        drawStereoStaticSnow();
        lastStereoLockText = 'NO SIGNAL';
      }
    }
    if (sound) {
      sound.processEvents(evs, speed, studio.camera);
    }
  }

  // Always let a fall yell play completely to the end — keep simulation live and delay auto-reset!
  if (env.failed && sound && sound.isFallSpeechPlaying()) {
    const remRealSec = sound.getFallSpeechRemainingSec();
    const neededSteps = Math.max(2, Math.ceil(((remRealSec + 0.14) * speed) / env.dt));
    env.postFailLimit = Math.max(env.postFailLimit, env.postFailSteps + neededSteps);
    if (env.done && env.postFailSteps < env.postFailLimit) {
      env.done = false;
    }
  }

  // 6. Update motion trails & live robotics-bay telemetry monitors (actual IMU, touch, GRU-384 & 35-DoF policy!)
  studio.updateTrailsFromXpos(currXpos);
  const hasMedHit = evs.some((e) => e.type === 'medhit');
  studio.updateTelemetry({
    proprio,
    h1: policy.h1,
    action: policy.action,
    ballP: policy.ballP,
    stereo: policy.stereo,
    catches: env.cascadeCatches,
    medHits: env.medHits,
    fell: env.fell,
    exploded: hasExplode,
    medHitNow: hasMedHit,
  });

  if (env.done) {
    doneWaitUntilMs = performance.now() + 150;
    if (!env._exploded) {
      stereoCam.render(env.data.xpos, env.data.xquat, false);
      stereoCam.blitToPip(stereoCtx, pipImageData, false);
    }
  }

  const dtMs = performance.now() - t0;
  simStepMsEma = 0.9 * simStepMsEma + 0.1 * dtMs;
  simStepsWindow += 1;
}

const _hudCache = {
  catches: -1,
  best: -1,
  hits: -1,
  pipMeta: '',
  paused: null,
  autoMed: null,
  mass: '',
  speed: -1,
  bannerClass: '',
  bannerText: '',
  segBtns: null,
};

function updateHud() {
  const catches = env.cascadeCatches;
  if (catches > bestCatches) {
    bestCatches = catches;
    saveBestCatches(bestCatches);
  }

  if (_hudCache.catches !== catches) {
    _hudCache.catches = catches;
    dom.statCatches.textContent = String(catches);
  }
  if (_hudCache.best !== bestCatches) {
    _hudCache.best = bestCatches;
    dom.statBest.textContent = `BEST ${bestCatches}`;
  }
  if (dom.statHits && _hudCache.hits !== env.medHits) {
    _hudCache.hits = env.medHits;
    dom.statHits.textContent = String(env.medHits);
  }
  if (dom.statImp) dom.statImp.textContent = `${env.getTotalImpulse().toFixed(1)} N·s`;
  if (dom.statTime) dom.statTime.textContent = (env.stepCount * env.dt).toFixed(2);
  if (dom.hzBadge) dom.hzBadge.textContent = `${simHzEma.toFixed(1)} Hz sim`;
  if (dom.stepMsBadge) dom.stepMsBadge.textContent = `${simStepMsEma.toFixed(1)} ms/step`;
  if (dom.pipMeta && _hudCache.pipMeta !== lastStereoLockText) {
    _hudCache.pipMeta = lastStereoLockText;
    dom.pipMeta.textContent = lastStereoLockText;
  }

  if (_hudCache.paused !== paused) {
    _hudCache.paused = paused;
    dom.btnPause.textContent = paused ? 'Resume' : 'Pause';
  }
  if (_hudCache.autoMed !== env.autoMed) {
    _hudCache.autoMed = env.autoMed;
    dom.chkAutoMed.checked = env.autoMed;
  }
  const massStr = env.medBallMass <= 0.05 ? 'OFF' : `${env.medBallMass.toFixed(1)} kg`;
  if (_hudCache.mass !== massStr) {
    _hudCache.mass = massStr;
    if (!sliderDragging) {
      dom.sliderMass.value = String(env.medBallMass);
    }
    dom.massReadout.textContent = massStr;
  }

  if (_hudCache.speed !== speed) {
    _hudCache.speed = speed;
    if (!_hudCache.segBtns) {
      _hudCache.segBtns = Array.from(document.querySelectorAll('.seg-btn'));
    }
    for (const btn of _hudCache.segBtns) {
      btn.classList.toggle('active', Math.abs(parseFloat(btn.dataset.speed) - speed) < 0.05);
    }
  }

  let nextClass = 'event-banner hidden';
  let nextText = _hudCache.bannerText;
  if (env.hitFlashSteps > 0) {
    nextClass = 'event-banner hit';
    nextText = `SOLID ${env.medBallMass.toFixed(1)} kg HIT · ${env.lastHitDir} · ${env.lastHitImp.toFixed(2)} N·s`;
  } else if (env.failed && !env.done) {
    nextClass = 'event-banner done';
    const label = env._exploded
      ? 'ROBOT EXPLODED'
      : env.fell
        ? 'ROBOT FELL'
        : env.termReason === 'stalled'
          ? 'STALLED'
          : 'BALL DROPPED';
    const rem = Math.max(0, (env.postFailLimit - env.postFailSteps) * env.dt).toFixed(1);
    nextText = `${label} · ${catches} CATCHES · ${env.medHits} HITS · RESTART IN ${rem}s`;
  } else if (env.done) {
    nextClass = 'event-banner done';
    const label = env._exploded
      ? 'ROBOT EXPLODED'
      : env.fell
        ? 'ROBOT FELL'
        : env.termReason === 'stalled'
          ? 'STALLED'
          : 'BALL DROPPED';
    nextText = `${label} · ${catches} CATCHES · ${env.medHits} HITS · RESTARTING…`;
  }
  const b = dom.eventBanner;
  if (_hudCache.bannerClass !== nextClass) {
    _hudCache.bannerClass = nextClass;
    b.className = nextClass;
  }
  if (_hudCache.bannerText !== nextText) {
    _hudCache.bannerText = nextText;
    b.textContent = nextText;
  }
  syncAudioUnlockUi();
}

function animate(now) {
  requestAnimationFrame(animate);
  const dtReal = Math.min(Math.max((now - lastFrameMs) / 1000, 0), 0.08);
  lastFrameMs = now;

  if (!paused) {
    if (env.done) {
      if (now >= doneWaitUntilMs && !(sound && sound.isFallSpeechPlaying())) {
        resetEpisode();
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

  // Smoothly modulate continuous sci-fi joint servos only when audio is actually live & unmuted
  if (sound && !sound.muted && sound.ctx && sound.ctx.state === 'running') {
    sound.updateServos(env.getJointMotionMetrics(), speed, paused, !env.done && !env.fell && !env._exploded, studio.camera);
  }

  const alpha = paused || env.done ? 1.0 : Math.min(1.0, Math.max(0.0, accumulator / env.dt));
  const tr0 = performance.now();
  studio.renderStudio(prevXpos, currXpos, prevXquat, currXquat, alpha, paused ? 0.0 : speed);
  renderMsEma = 0.9 * renderMsEma + 0.1 * (performance.now() - tr0);

  fpsFrames += 1;
  if (now - fpsLastMs >= 500) {
    const fps = (fpsFrames * 1000) / (now - fpsLastMs);
    if (dom.fpsBadge) dom.fpsBadge.textContent = `${Math.round(fps)} FPS`;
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

function flushImmediateAudio() {
  if (sound) {
    sound.processEvents(env.consumeAudioEvents(), speed, studio.camera);
  }
}

function hurlFromCamera() {
  if (!env || env.done) return;
  const cam = studio.camera;
  cam.updateMatrixWorld();
  const m = cam.matrixWorld.elements;
  // Camera forward vector (-Z axis in Three.js camera space)
  const dir = [-m[8], -m[9], -m[10]];
  env.manualThrow('RANDOM', [cam.position.x, cam.position.y, cam.position.z], dir);
  advancePosesFromEnv();
  flushImmediateAudio();
  updateHud();
}

let earlyAudioUnlockBound = false;

function syncAudioUnlockUi() {
  if (!dom.btnAudioUnlock || !sound) return;
  const show = sound.needsUnlock();
  dom.btnAudioUnlock.classList.toggle('hidden', !show);
  if (dom.audioUnlockLabel) {
    const isTouch = sound.isIOS || Boolean(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
    dom.audioUnlockLabel.textContent = isTouch ? 'Tap for Sound' : 'Click for Sound';
  }
}

function installEarlyAudioUnlock() {
  if (earlyAudioUnlockBound || !sound) return;
  earlyAudioUnlockBound = true;

  sound.onStateChange = () => {
    syncAudioUnlockUi();
  };

  const onUserGesture = () => {
    if (!sound) return;
    if (sound.needsGestureKick()) {
      sound.unlockFromGesture();
      syncAudioUnlockUi();
    }
  };

  // Capture-phase listeners run immediately from page boot (even during asset download)
  // and synchronously before child click/pointer handlers. On iOS WebKit, touchend/pointerup/click
  // are guaranteed valid user activation gestures; on desktop, pointerdown unlocks right on press.
  const gestureEvents = sound.isIOS
    ? ['touchend', 'pointerup', 'click', 'keydown']
    : ['pointerdown', 'pointerup', 'mousedown', 'touchend', 'click', 'keydown'];
  for (const evt of gestureEvents) {
    window.addEventListener(evt, onUserGesture, { capture: true, passive: true });
  }

  if (dom.btnAudioUnlock) {
    dom.btnAudioUnlock.addEventListener('click', () => {
      if (!sound) return;
      if (sound.muted) sound.setMuted(false);
      sound.unlockFromGesture();
      syncAudioUnlockUi();
    });
  }

  window.addEventListener('focus', () => {
    if (sound && sound.needsUnlock() && !sound.isIOS) {
      sound.tryAutoUnlock();
      syncAudioUnlockUi();
    }
  }, { passive: true });

  document.addEventListener('visibilitychange', () => {
    if (sound) {
      sound.handleVisibilityChange(!document.hidden);
      syncAudioUnlockUi();
    }
  });
}

function bindUI() {
  installEarlyAudioUnlock();

  // Mobile slide-up control drawer & compact Eyes toggle
  const setMobileDockOpen = (open) => {
    if (!dom.controlDock) return;
    dom.controlDock.classList.toggle('mobile-open', open);
    if (dom.btnMobileControls) {
      dom.btnMobileControls.classList.toggle('active', open);
      dom.btnMobileControls.setAttribute('aria-expanded', String(open));
      dom.btnMobileControls.textContent = open ? 'Close' : 'Controls';
    }
  };

  if (dom.btnMobileControls) {
    dom.btnMobileControls.addEventListener('click', () => {
      const next = !dom.controlDock.classList.contains('mobile-open');
      setMobileDockOpen(next);
    });
  }
  if (dom.btnCloseDock) {
    dom.btnCloseDock.addEventListener('click', () => setMobileDockOpen(false));
  }
  if (dom.btnMobileHurl) {
    dom.btnMobileHurl.addEventListener('click', () => {
      if (sound && sound.needsUnlock()) {
        sound.unlockFromGesture();
        syncAudioUnlockUi();
      }
      hurlFromCamera();
    });
  }
  if (dom.btnMobileEyes && dom.stereoPip) {
    dom.btnMobileEyes.addEventListener('click', () => {
      const hidden = dom.stereoPip.classList.toggle('mobile-hidden');
      dom.btnMobileEyes.classList.toggle('active', !hidden);
      dom.btnMobileEyes.setAttribute('aria-pressed', String(!hidden));
    });
  }
  // Tap/drag on the 3D canvas dismisses an open mobile controls drawer cleanly
  dom.viewport.addEventListener('pointerdown', () => {
    if (dom.controlDock && dom.controlDock.classList.contains('mobile-open')) {
      setMobileDockOpen(false);
    }
  }, { passive: true });

  dom.btnPause.addEventListener('click', () => {
    paused = !paused;
    updateHud();
  });

  dom.btnReset.addEventListener('click', () => {
    resetEpisode();
  });

  document.querySelectorAll('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      speed = parseFloat(btn.dataset.speed) || 1.0;
      updateHud();
    });
  });

  let massStampTimer = 0;
  dom.sliderMass.addEventListener('pointerdown', () => { sliderDragging = true; });
  dom.sliderMass.addEventListener('pointerup', () => { sliderDragging = false; });
  dom.sliderMass.addEventListener('pointercancel', () => { sliderDragging = false; });
  dom.sliderMass.addEventListener('change', () => {
    sliderDragging = false;
    clearTimeout(massStampTimer);
    const m = parseFloat(dom.sliderMass.value);
    if (studio && m > 0.05) studio.setMedBallMass(m);
  });
  dom.sliderMass.addEventListener('input', () => {
    const m = parseFloat(dom.sliderMass.value);
    env.setMedMass(m);
    if (m <= 0.05) {
      env._medNextLaunchT = 1e9;
    } else if (env.autoMed && env._medNextLaunchT > 1e6) {
      env._medNextLaunchT = env.stepCount * env.dt + 0.6;
    }
    dom.massReadout.textContent = m <= 0.05 ? 'OFF' : `${m.toFixed(1)} kg`;
    clearTimeout(massStampTimer);
    if (studio && m > 0.05) {
      massStampTimer = setTimeout(() => studio.setMedBallMass(m), 140);
    }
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
        flushImmediateAudio();
        updateHud();
      }
    });
  });

  dom.btnHurlCam.addEventListener('click', hurlFromCamera);

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    const k = e.key.toLowerCase();
    if (k === 'w') { env.manualThrow('FRONT', null); advancePosesFromEnv(); flushImmediateAudio(); }
    else if (k === 'a') { env.manualThrow('LEFT', null); advancePosesFromEnv(); flushImmediateAudio(); }
    else if (k === 's') { env.manualThrow('BACK', null); advancePosesFromEnv(); flushImmediateAudio(); }
    else if (k === 'd') { env.manualThrow('RIGHT', null); advancePosesFromEnv(); flushImmediateAudio(); }
    else if (e.code === 'Space') {
      e.preventDefault();
      hurlFromCamera();
    } else if (k === 'p') {
      paused = !paused;
      updateHud();
    } else if (k === 'm') {
      if (sound) {
        sound.unlockFromGesture();
        sound.setMuted(!sound.muted);
        syncAudioUnlockUi();
      }
    } else if (k === 'r') {
      resetEpisode();
    }
  });
}

async function main() {
  try {
    // Initialize sound engine & early capture-phase gesture unlock BEFORE heavy asset downloads
    sound = new JugglingSoundEngine();
    installEarlyAudioUnlock();
    if (!sound.isIOS) {
      sound.tryAutoUnlock();
    }

    setLoading(6, 'Fetching manifest, MuJoCo 4.0.1 WASM & neural weights…');

    const manifestResp = await fetch('./assets/policy_manifest.json?v=medv3', { cache: 'no-store' });
    if (!manifestResp.ok) throw new Error(`HTTP ${manifestResp.status} loading policy_manifest.json`);
    const manifest = await manifestResp.json();

    const totalAssets = manifest.stlFiles.length + 5;
    let doneAssets = 0;
    const bump = (label) => {
      doneAssets += 1;
      const pct = 8 + (84 * doneAssets) / totalAssets;
      setLoading(pct, label);
    };

    const loadRobotLods = async () => {
      try {
        const [jm, bm] = await Promise.all([
          fetch('./assets/robot_lods.json?v=perf1'),
          fetch('./assets/robot_lods.bin?v=perf1'),
        ]);
        if (!jm.ok || !bm.ok) return null;
        const [lodManifest, lodBuffer] = await Promise.all([jm.json(), bm.arrayBuffer()]);
        bump('Loaded optimized robot render LODs');
        return { manifest: lodManifest, buffer: lodBuffer };
      } catch (_) {
        bump('Using full STL meshes');
        return null;
      }
    };

    const stlBytesMap = new Map();
    const [mj, xmlText, weightsAb, robotLods] = await Promise.all([
      loadMujoco().then((m) => { bump('MuJoCo 4.0.1 WASM ready'); return m; }),
      fetch('./assets/scene.xml?v=mb1', { cache: 'no-store' }).then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading scene.xml`);
        return r.text();
      }).then((t) => { bump('Loaded Unitree G1 scene XML'); return t; }),
      fetch('./assets/policy_fp32.bin?v=medv3').then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading policy_fp32.bin`);
        return r.arrayBuffer();
      }).then((ab) => { bump('Loaded RoleStudentAC neural weights (13 MB)'); return ab; }),
      loadRobotLods(),
      sound.preloadVoice('./assets/voice/manifest.json?v=clanko6').then(() => { bump('Loaded Clank-O robot voice pack'); }),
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
    studio.buildFromManifest(sceneManifest, stlBytesMap, robotLods);

    prevXpos = new Float32Array(env.model.nbody * 3);
    currXpos = new Float32Array(env.model.nbody * 3);
    prevXquat = new Float32Array(env.model.nbody * 4);
    currXquat = new Float32Array(env.model.nbody * 4);

    bindUI();
    // Optional URL override for testing (e.g. ?explodeProb=1); defaults to 0.20
    const probParam = new URLSearchParams(window.location.search).get('explodeProb');
    if (probParam !== null) {
      const parsedProb = parseFloat(probParam);
      if (Number.isFinite(parsedProb)) {
        env.explodeProb = Math.min(1.0, Math.max(0.0, parsedProb));
      }
    }
    // Try starting Web Audio immediately on load (succeeds automatically on desktop once browser trusts origin)
    if (!sound.isIOS) {
      sound.tryAutoUnlock();
    }
    syncAudioUnlockUi();
    // Fresh random seed, 1.0 kg with Auto-Fire ON by default
    resetEpisode(1.0, true);

    if (dom.connDot) dom.connDot.className = 'status-dot live';
    window.__jugglerPerf = () => ({
      simStepMs: +simStepMsEma.toFixed(2),
      renderCpuMs: +renderMsEma.toFixed(2),
      simHz: +simHzEma.toFixed(1),
      pixelRatio: studio.renderer.getPixelRatio(),
      calls: studio.renderer.info.render.calls,
      triangles: studio.renderer.info.render.triangles,
      geometries: studio.renderer.info.memory.geometries,
      textures: studio.renderer.info.memory.textures,
      programs: studio.renderer.info.programs ? studio.renderer.info.programs.length : 0,
    });
    setLoading(100, 'Ready!');
    dom.loadingOverlay.classList.add('hidden');
    lastFrameMs = performance.now();
    simHzLastMs = lastFrameMs;
    fpsLastMs = lastFrameMs;
    requestAnimationFrame(animate);
  } catch (err) {
    console.error(err);
    if (dom.connDot) dom.connDot.className = 'status-dot error';
    dom.loadingStatus.textContent = `Boot error: ${err.message}`;
  }
}

main();
