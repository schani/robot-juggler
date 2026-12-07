/**
 * Pure Three.js 3D Studio Scene with a crisp, direct spherical orbit camera locked
 * strictly onto the juggling robot (zero pan drift, zero Z-up gimbal quirks).
 *
 * Uses a SINGLE clean WebGLRenderer with ZERO `gl.readPixels()` stalls (onboard stereo
 * camera rendering runs on CPU via `PinholeStereoCamera` in ~1.0 ms), keeping the 3D
 * viewport locked at 60-120 FPS.
 */

import * as THREE from 'three';
import { STLLoader } from '../vendor/STLLoader.js';
import { XPBDBeanbagMedball } from './medball_prototype.js?v=mb1';
import {
  buildRoboticsLabPMREM,
  buildConcreteFloorTextures,
  buildFloorGeometryWithAO,
  buildJugglingBallMaterial,
  buildContactShadowTexture,
  buildSoftDotTexture,
  buildDustPuffTexture,
  LiveTelemetryDisplay,
  buildRoboticsLabArchitecture,
  createRobotMaterialPalette,
  pickRobotMaterial,
  buildStereoCameraRigMesh,
  smoothCreaseNormals,
} from './realism_assets.js?v=perf1';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const BALL_TRAIL_COLORS = [0xdc3535, 0xeab308, 0x2574eb, 0x1ea84b, 0xd938a8];
const TRAIL_LEN = 22;
const MED_TRAIL_LEN = 16;
const MAX_SPARKS = 1200;
const MAX_ARCS = 14;
const ARC_SEGS = 6;
const MAX_DUST_PUFFS = 72;
const HERO_SMOOTH_MESHES = new Set([
  'head_link.STL',
  'torso_link_rev_1_0.STL',
  'pelvis_contour_link.STL',
  'left_knee_link.STL',
  'right_knee_link.STL',
  'left_hip_yaw_link.STL',
  'right_hip_yaw_link.STL',
  'left_hip_roll_link.STL',
  'right_hip_roll_link.STL',
  'left_shoulder_yaw_link.STL',
  'right_shoulder_yaw_link.STL',
  'left_elbow_link.STL',
  'right_elbow_link.STL',
]);

/**
 * Photorealistic incandescent motion-blur streak texture (u=0 tail -> u=1 hot head, v=0.5 centerline).
 * Bakes a blinding white-hot razor core inside a rich, saturated fiery-orange bloom halo
 * so sparks read as truly incandescent even without full-screen post-process bloom!
 */
function buildSparkStreakTexture() {
  const w = 128;
  const h = 48;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let y = 0; y < h; y++) {
    const dy = (y - (h - 1) * 0.5) / ((h - 1) * 0.5);
    const core = Math.exp(-dy * dy * 42.0);      // razor-thin blinding white filament
    const inner = Math.exp(-dy * dy * 11.0);     // vivid gold-orange hot sheath
    const halo = Math.exp(-dy * dy * 3.4);       // soft incandescent orange optical bloom
    for (let x = 0; x < w; x++) {
      const u = x / (w - 1);
      let longEnv;
      if (u <= 0.88) {
        longEnv = Math.pow(u / 0.88, 1.25);
      } else {
        const t = (u - 0.88) / 0.12;
        longEnv = Math.cos(t * Math.PI * 0.5);
      }
      const coreBoost = core * Math.pow(u, 0.7) * (u <= 0.94 ? 1.0 : Math.cos(((u - 0.94) / 0.06) * Math.PI * 0.5));
      const a = Math.max(0, Math.min(1, longEnv * (core + 0.52 * inner + 0.28 * halo)));
      // Color temperature transitions across the beam cross-section: white core -> vivid amber -> deep fiery orange halo!
      const r = 1.0;
      const g = Math.min(1.0, 0.34 + 0.42 * inner + 0.42 * coreBoost);
      const b = Math.min(1.0, 0.03 + 0.14 * inner + 0.86 * coreBoost);
      const idx = (y * w + x) * 4;
      d[idx] = Math.round(r * 255);
      d[idx + 1] = Math.round(g * 255);
      d[idx + 2] = Math.round(b * 255);
      d[idx + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Tight optical electric-arc plasma flare with subtle diffraction cross (for short-circuit origin). */
function buildArcFlareTexture() {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(size, size);
  const d = img.data;
  const half = (size - 1) * 0.5;
  for (let y = 0; y < size; y++) {
    const ny = (y - half) / half;
    for (let x = 0; x < size; x++) {
      const nx = (x - half) / half;
      const r2 = nx * nx + ny * ny;
      const core = Math.exp(-r2 * 26.0);
      const halo = 0.42 * Math.exp(-r2 * 6.5);
      const spikeH = 0.24 * Math.exp(-Math.abs(ny) * 20.0) * Math.exp(-Math.abs(nx) * 3.4);
      const spikeV = 0.18 * Math.exp(-Math.abs(nx) * 20.0) * Math.exp(-Math.abs(ny) * 3.8);
      const v = Math.min(1.0, core + halo + spikeH + spikeV);
      const idx = (y * size + x) * 4;
      // Blinding white core with electric cyan-blue outer plasma glow
      d[idx] = Math.round((0.78 + 0.22 * core) * 255);
      d[idx + 1] = Math.round((0.94 + 0.06 * core) * 255);
      d[idx + 2] = 255;
      d[idx + 3] = Math.round(v * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Soft symmetrical cross-section glow for jagged electric arc lightning filaments. */
function buildArcBoltTexture() {
  const w = 16;
  const h = 32;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let y = 0; y < h; y++) {
    const dy = (y - (h - 1) * 0.5) / ((h - 1) * 0.5);
    const core = Math.exp(-dy * dy * 18.0);
    const glow = 0.48 * Math.exp(-dy * dy * 4.0);
    const a = Math.min(1.0, core + glow);
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      d[idx] = Math.round((0.72 + 0.28 * core) * 255);
      d[idx + 1] = Math.round((0.92 + 0.08 * core) * 255);
      d[idx + 2] = 255;
      d[idx + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/** Soft longitudinal + cross-sectional alpha-fade texture for silky motion-blur ribbons. */
function buildMotionTrailTexture() {
  const w = 64, h = 16;
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let y = 0; y < h; y++) {
    const dy = (y - (h - 1) * 0.5) / ((h - 1) * 0.5);
    const cross = Math.exp(-dy * dy * 4.5);
    for (let x = 0; x < w; x++) {
      const u = x / (w - 1); // 0 = old tail, 1 = ball head
      const along = Math.pow(u, 1.85) * (u > 0.94 ? Math.cos(((u - 0.94) / 0.06) * Math.PI * 0.5) : 1.0);
      const a = clamp(along * cross, 0, 1);
      const idx = (y * w + x) * 4;
      d[idx] = 255; d[idx + 1] = 255; d[idx + 2] = 255;
      d[idx + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export class JugglingStudioRenderer {
  constructor(containerEl) {
    this.containerEl = containerEl;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x10141c);
    this.scene.fog = new THREE.FogExp2(0x131822, 0.023);

    this.camera = new THREE.PerspectiveCamera(44, window.innerWidth / window.innerHeight, 0.04, 65);
    this.camera.up.set(0, 0, 1);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this._isCoarseMobile = Boolean(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
    const nativeDpr = window.devicePixelRatio || 1;
    const dprParam = parseFloat(new URLSearchParams(window.location.search).get('dpr'));
    const maxAutoDpr = Math.min(nativeDpr, this._isCoarseMobile ? 1.5 : 1.75);
    const initDpr = Number.isFinite(dprParam)
      ? clamp(dprParam, 0.75, 2.0)
      : Math.min(nativeDpr, this._isCoarseMobile ? 1.25 : 1.5);
    this._dprLocked = Number.isFinite(dprParam);
    this._curDpr = initDpr;
    this._minDpr = 1.0;
    this._maxDpr = maxAutoDpr;
    this._frameMsEma = 14.0;
    this._dprAdjustCooldown = 2.5; // let boot & first frames settle before adapting DPR
    this.renderer.setPixelRatio(this._curDpr);
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.AgXToneMapping !== undefined ? THREE.AgXToneMapping : THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.containerEl.appendChild(this.renderer.domElement);

    // Physically-based HDR Z-up Studio / Robotics Bay IBL environment for realistic metal & glass reflections
    this.scene.environment = buildRoboticsLabPMREM(this.renderer);
    this.scene.environmentIntensity = 1.02;

    // Direct spherical orbit state strictly centered around the juggler (+ Shift-drag / 2-finger strafe)
    this.camYaw = -0.56;
    this.camPitch = 0.11;
    this.camDist = 2.82;
    this.camTargetZ = 0.94;
    this._aspectDistScale = 1.0;
    this.tgtYaw = this.camYaw;
    this.tgtPitch = this.camPitch;
    this.tgtDist = this.camDist;
    this.tgtZ = this.camTargetZ;
    this.panX = 0.0;
    this.panY = 0.0;
    this.panZ = 0.0;
    this.tgtPanX = 0.0;
    this.tgtPanY = 0.0;
    this.tgtPanZ = 0.0;
    this.centerX = 0.10;
    this.centerY = 0.0;
    this.followPelvis = true;
    this._lastRenderMs = performance.now();

    this._bindCameraInput(this.renderer.domElement);

    // Physically-balanced Robotics Lab Studio Lighting (paired with HDR PMREM softboxes!)
    const hemi = new THREE.HemisphereLight(0xdce8f8, 0x2c3037, 0.42);
    hemi.position.set(0, 0, 8);
    this.scene.add(hemi);

    // Primary 3/4 cinema cross-key softbox (sweeps diagonally across robot for sculpted shadows & relief!)
    this._keyTarget = new THREE.Object3D();
    this._keyTarget.position.set(0.1, 0.0, 0.85);
    this.scene.add(this._keyTarget);

    this._keyLight = new THREE.DirectionalLight(0xfff6e9, 2.75);
    this._keyLight.position.set(3.0, 2.8, 5.4);
    this._keyLight.target = this._keyTarget;
    this._keyLight.castShadow = true;
    const shadowRes = this._isCoarseMobile ? 1024 : 1536;
    this._keyLight.shadow.mapSize.set(shadowRes, shadowRes);
    this._keyLight.shadow.camera.near = 0.8;
    this._keyLight.shadow.camera.far = 14.5;
    const d = 2.45;
    this._keyLight.shadow.camera.left = -d;
    this._keyLight.shadow.camera.right = d;
    this._keyLight.shadow.camera.top = d;
    this._keyLight.shadow.camera.bottom = -d;
    this._keyLight.shadow.bias = -0.00025;
    this._keyLight.shadow.normalBias = 0.012;
    this._keyLight.shadow.radius = 2.0;
    this.scene.add(this._keyLight);

    // Soft cool bounce fill on shadow side
    const fillLight = new THREE.DirectionalLight(0xbcd8f6, 0.68);
    fillLight.position.set(-3.6, -4.2, 3.6);
    this.scene.add(fillLight);

    // Warm architectural back-rim light separating the robot's dark silhouette from the far bay wall
    const rimLight = new THREE.DirectionalLight(0xf6d2a8, 0.65);
    rimLight.position.set(-4.4, 3.2, 3.2);
    this.scene.add(rimLight);

    // Grounded 24m x 24m Robotics Motion-Capture & Testing Hall + Live Wall & Cart Telemetry Displays
    this._contactShadowTex = buildContactShadowTexture();
    this._telemetryDisplay = new LiveTelemetryDisplay(this._isCoarseMobile);
    this._labGroup = buildRoboticsLabArchitecture(
      this.scene,
      this._contactShadowTex,
      this._isCoarseMobile,
      this._telemetryDisplay.texture
    );

    this._trailTex = buildMotionTrailTexture();
    this.trailGroup = new THREE.Group();
    this.scene.add(this.trailGroup);

    // Real-time Contact Ambient Occlusion Shadows (feet, pelvis, medball, low balls)
    this._initContactShadows();
    // Airborne light-pool dust motes + transient gym-chalk impact dust & electrical scorch smoke
    this._initAtmosphereAndDust();
    // 3D Ballistic Electrical Joint Spark Spray + Dynamic Electric Arc PointLights
    this._initSparkSystem();
    // Dramatic Robot Explosion VFX (fragment physics, sparks, flash light, camera shake)
    this._initExplosionVfx();

    this.nbody = 0;
    this.bodyGroups = [];
    this.robotBodyIds = [];
    this._robotBodySet = new Set();
    this._bodyHull = new Map();
    this._bodySizeClass = new Map(); // 'heavy' | 'med' | 'light'
    this.pelvisBodyId = 1;
    this.headBodyId = -1;
    this.leftFootBodyId = -1;
    this.rightFootBodyId = -1;
    this.ballBodyIds = [];
    this.medBallBodyId = -1;
    this.ballTrails = [];
    this.medTrail = null;
    this.medBallSoft = null;
    this._medMassRendered = 1.0;
    this._medWasActive = false;
    this._medXpbdAccum = 0.0;
    this._medLastCorePos = [30, -30, 0.12];
    this._medCapsuleSpecs = [];
    this._medCapsules = [];
    this._medUpVec = new THREE.Vector3();

    this._tmpV1 = new THREE.Vector3();
    this._tmpV2 = new THREE.Vector3();
    this._tmpQ1 = new THREE.Quaternion();
    this._tmpQ2 = new THREE.Quaternion();
    this._tmpAxis = new THREE.Vector3();

    this._updateProjectionForViewport();
    this._applyCameraPose();

    const onResize = () => {
      this._updateProjectionForViewport();
      this._applyCameraPose();
    };
    window.addEventListener('resize', onResize);
    window.addEventListener('orientationchange', () => setTimeout(onResize, 60));
    if (window.visualViewport) {
      window.visualViewport.addEventListener('resize', onResize);
    }
  }

  /** Adapt camera FoV & framing distance for narrow portrait phones while keeping desktop identical. */
  _updateProjectionForViewport() {
    const w = Math.max(1, window.visualViewport ? Math.round(window.visualViewport.width) : window.innerWidth);
    const h = Math.max(1, window.visualViewport ? Math.round(window.visualViewport.height) : window.innerHeight);
    const aspect = w / h;
    this.camera.aspect = aspect;

    if (aspect < 0.95) {
      // Portrait framing: smoothly widen FoV & pull back gently so robot + 5 balls fill screen cleanly
      const targetHfovRad = (41 * Math.PI) / 180;
      const portraitVfov = (2 * Math.atan(Math.tan(targetHfovRad * 0.5) / Math.max(0.42, aspect)) * 180) / Math.PI;
      this.camera.fov = clamp(Math.max(44, portraitVfov), 44, 58);
      this._aspectDistScale = clamp(0.84 / Math.max(0.46, aspect), 1.0, 1.20);
    } else {
      this.camera.fov = 44;
      this._aspectDistScale = 1.0;
    }

    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _bindCameraInput(canvas) {
    const activePointers = new Map();
    let prevPinchDist = null;
    let prevPinchMid = null;
    let lastTapMs = 0;

    const strafeBy = (dx, dy) => {
      const sy = Math.sin(this.camYaw), cy = Math.cos(this.camYaw);
      const sp = Math.sin(this.camPitch), cp = Math.cos(this.camPitch);
      const rx = -sy, ry = cy;
      const ux = -sp * cy, uy = -sp * sy, uz = cp;
      const scale = this.camDist * this._aspectDistScale * 0.00145;
      this.tgtPanX = clamp(this.tgtPanX + (-rx * dx + ux * dy) * scale, -4.5, 4.5);
      this.tgtPanY = clamp(this.tgtPanY + (-ry * dx + uy * dy) * scale, -4.5, 4.5);
      this.tgtPanZ = clamp(this.tgtPanZ + (uz * dy) * scale, -0.95, 2.0);
    };

    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, moved: false });
      canvas.classList.add('grabbing');
      prevPinchDist = null;
      prevPinchMid = null;
    });

    canvas.addEventListener('pointermove', (e) => {
      if (!activePointers.has(e.pointerId)) return;
      const prev = activePointers.get(e.pointerId);
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      const moved = prev.moved || Math.hypot(e.clientX - prev.sx, e.clientY - prev.sy) > 6;
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, sx: prev.sx, sy: prev.sy, moved });

      if (activePointers.size === 1) {
        if (e.shiftKey || e.buttons === 2 || e.buttons === 4) {
          strafeBy(dx, dy);
        } else {
          // Plain 1-finger drag: direct 1:1 orbit around the juggler!
          const touchSens = e.pointerType === 'touch' ? 1.15 : 1.0;
          this.tgtYaw -= dx * 0.0072 * touchSens;
          this.tgtPitch = clamp(this.tgtPitch + dy * 0.0062 * touchSens, -0.10, 1.38);
        }
      } else if (activePointers.size === 2) {
        // Simultaneous two-finger pinch to zoom + two-finger drag to strafe/pan!
        const pts = [...activePointers.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        const midX = 0.5 * (pts[0].x + pts[1].x);
        const midY = 0.5 * (pts[0].y + pts[1].y);
        if (prevPinchDist !== null && dist > 1) {
          this.tgtDist = clamp(this.tgtDist * (prevPinchDist / dist), 0.75, 9.0);
        }
        if (prevPinchMid !== null) {
          strafeBy(midX - prevPinchMid.x, midY - prevPinchMid.y);
        }
        prevPinchDist = dist;
        prevPinchMid = { x: midX, y: midY };
      }
    });

    const endPointer = (e) => {
      const info = activePointers.get(e.pointerId);
      activePointers.delete(e.pointerId);
      if (activePointers.size < 2) {
        prevPinchDist = null;
        prevPinchMid = null;
      }
      if (activePointers.size === 0) {
        canvas.classList.remove('grabbing');
        // Double-tap on touch resets strafe pan cleanly back onto the juggler
        if (info && !info.moved && e.pointerType === 'touch') {
          const now = performance.now();
          if (now - lastTapMs < 310) {
            this.tgtPanX = 0.0;
            this.tgtPanY = 0.0;
            this.tgtPanZ = 0.0;
            lastTapMs = 0;
          } else {
            lastTapMs = now;
          }
        }
      }
    };
    canvas.addEventListener('pointerup', endPointer);
    canvas.addEventListener('pointercancel', endPointer);

    canvas.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const scale = Math.exp(clamp(e.deltaY, -120, 120) * 0.0014);
        this.tgtDist = clamp(this.tgtDist * scale, 0.75, 9.0);
      },
      { passive: false }
    );
  }

  _applyCameraPose() {
    const cp = Math.cos(this.camPitch);
    const sp = Math.sin(this.camPitch);
    const effDist = this.camDist * this._aspectDistScale;
    let sx = 0, sy = 0, sz = 0;
    if (this._shakeTime > 0 && this._shakeDur > 0) {
      const u = this._shakeTime / this._shakeDur;
      const amp = this._shakeAmp * u * u;
      sx = (Math.random() * 2 - 1) * amp;
      sy = (Math.random() * 2 - 1) * amp;
      sz = (Math.random() * 2 - 1) * amp * 0.8;
    }
    const tx = this.centerX + this.panX + sx * 0.45;
    const ty = this.centerY + this.panY + sy * 0.45;
    const tz = Math.max(0.15, this.camTargetZ + this.panZ + sz * 0.45);
    const x = tx + effDist * cp * Math.cos(this.camYaw) + sx;
    const y = ty + effDist * cp * Math.sin(this.camYaw) + sy;
    const z = Math.max(0.12, tz + effDist * sp + sz);
    this.camera.position.set(x, y, z);
    this.camera.lookAt(tx, ty, tz);
    this.camera.updateMatrixWorld();
  }

  _createTrail(maxPts, colorHex, opacity, headWidth = 0.0046) {
    const maxSegs = Math.max(1, maxPts - 1);
    const positions = new Float32Array(maxSegs * 4 * 3);
    const uvs = new Float32Array(maxSegs * 4 * 2);
    const indices = new Uint16Array(maxSegs * 6);
    for (let i = 0; i < maxSegs; i++) {
      const v0 = i * 4;
      const io = i * 6;
      indices[io] = v0;     indices[io + 1] = v0 + 1; indices[io + 2] = v0 + 2;
      indices[io + 3] = v0 + 2; indices[io + 4] = v0 + 1; indices[io + 5] = v0 + 3;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geo.setIndex(new THREE.BufferAttribute(indices, 1));
    geo.setDrawRange(0, 0);
    const mat = new THREE.MeshBasicMaterial({
      color: colorHex,
      map: this._trailTex,
      transparent: true,
      opacity,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    this.trailGroup.add(mesh);
    return { line: mesh, positions, uvs, maxPts, headWidth, pts: [] };
  }

  _pushTrailPoint(trail, x, y, z, jumpThresh = 0.45) {
    if (trail.pts.length > 0) {
      const last = trail.pts[trail.pts.length - 1];
      const dx = x - last[0], dy = y - last[1], dz = z - last[2];
      if (dx * dx + dy * dy + dz * dz > jumpThresh * jumpThresh) {
        trail.pts.length = 0;
      }
    }
    trail.pts.push([x, y, z]);
    if (trail.pts.length > trail.maxPts) trail.pts.shift();
  }

  _updateRibbonTrail(trail, cx, cy, cz) {
    const n = trail.pts.length;
    if (n < 2) {
      if (trail.line.geometry.drawRange.count > 0) {
        trail.line.geometry.setDrawRange(0, 0);
      }
      return;
    }
    const segs = n - 1;
    const pos = trail.positions;
    const uv = trail.uvs;
    const hwMax = trail.headWidth;
    let qCount = 0;

    for (let i = 0; i < segs; i++) {
      const a = trail.pts[i];
      const b = trail.pts[i + 1];
      const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
      const len = Math.hypot(dx, dy, dz);
      if (len < 1e-5) continue;
      const dnx = dx / len, dny = dy / len, dnz = dz / len;

      const vx = cx - 0.5 * (a[0] + b[0]);
      const vy = cy - 0.5 * (a[1] + b[1]);
      const vz = cz - 0.5 * (a[2] + b[2]);
      let sx = dny * vz - dnz * vy;
      let sy = dnz * vx - dnx * vz;
      let sz = dnx * vy - dny * vx;
      const sLen = Math.hypot(sx, sy, sz);
      if (sLen < 1e-5) { sx = 0; sy = 1; sz = 0; }
      else { sx /= sLen; sy /= sLen; sz /= sLen; }

      const u0 = i / segs;
      const u1 = (i + 1) / segs;
      const w0 = hwMax * (0.12 + 0.88 * u0);
      const w1 = hwMax * (0.12 + 0.88 * u1);

      const po = qCount * 12;
      pos[po]     = a[0] - sx * w0; pos[po + 1]  = a[1] - sy * w0; pos[po + 2]  = a[2] - sz * w0;
      pos[po + 3] = a[0] + sx * w0; pos[po + 4]  = a[1] + sy * w0; pos[po + 5]  = a[2] + sz * w0;
      pos[po + 6] = b[0] - sx * w1; pos[po + 7]  = b[1] - sy * w1; pos[po + 8]  = b[2] - sz * w1;
      pos[po + 9] = b[0] + sx * w1; pos[po + 10] = b[1] + sy * w1; pos[po + 11] = b[2] + sz * w1;

      const uo = qCount * 8;
      uv[uo]     = u0; uv[uo + 1] = 0;
      uv[uo + 2] = u0; uv[uo + 3] = 1;
      uv[uo + 4] = u1; uv[uo + 5] = 0;
      uv[uo + 6] = u1; uv[uo + 7] = 1;
      qCount += 1;
    }

    trail.line.geometry.attributes.position.needsUpdate = true;
    trail.line.geometry.attributes.uv.needsUpdate = true;
    trail.line.geometry.setDrawRange(0, qCount * 6);
  }

  clearTrails() {
    for (const t of this.ballTrails) {
      t.pts.length = 0;
      t.line.geometry.setDrawRange(0, 0);
    }
    if (this.medTrail) {
      this.medTrail.pts.length = 0;
      this.medTrail.line.geometry.setDrawRange(0, 0);
    }
    this._medWasActive = false;
    this._medXpbdAccum = 0.0;
    if (this.medBallSoft) {
      this.medBallSoft.mesh.visible = false;
    }
  }

  _initContactShadows() {
    this._shadowGroup = new THREE.Group();
    this.scene.add(this._shadowGroup);

    const makeBlob = (baseOpacity) => {
      const mat = new THREE.MeshBasicMaterial({
        map: this._contactShadowTex,
        transparent: true,
        opacity: baseOpacity,
        depthWrite: false,
      });
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
      mesh.position.z = 0.0028;
      mesh.visible = false;
      this._shadowGroup.add(mesh);
      return mesh;
    };

    this._aoPelvis = makeBlob(0.32);
    this._aoLeftFoot = makeBlob(0.56);
    this._aoRightFoot = makeBlob(0.56);
    this._aoMedBall = makeBlob(0.62);
    this._aoBalls = Array.from({ length: 5 }, () => makeBlob(0.42));
  }

  _updateContactShadows() {
    if (!this._aoPelvis) return;

    // 1. Broad soft body AO pool under robot pelvis while intact
    const pelGrp = this.bodyGroups[this.pelvisBodyId];
    if (pelGrp && !this._exploded) {
      const pz = Math.max(0, pelGrp.position.z);
      const s = 0.82 + pz * 0.45;
      this._aoPelvis.visible = true;
      this._aoPelvis.position.set(pelGrp.position.x + 0.04, pelGrp.position.y, 0.0026);
      this._aoPelvis.scale.set(s, s * 0.92, 1);
      this._aoPelvis.material.opacity = clamp(0.34 - pz * 0.10, 0.10, 0.34);
    } else {
      this._aoPelvis.visible = false;
    }

    // 2. Crisp contact AO ovals directly beneath Left & Right rubber feet!
    const updateFootAo = (mesh, bid) => {
      const g = bid >= 0 ? this.bodyGroups[bid] : null;
      if (!g || this._exploded) {
        mesh.visible = false;
        return;
      }
      const fz = Math.max(0, g.position.z - 0.032);
      const vis = fz < 0.42;
      mesh.visible = vis;
      if (!vis) return;
      const t = clamp(1.0 - fz / 0.42, 0, 1);
      const spread = 1.0 + fz * 1.9;
      mesh.position.set(g.position.x + 0.03, g.position.y, 0.0030);
      mesh.scale.set(0.31 * spread, 0.16 * spread, 1);
      // Align oval roughly with foot yaw
      const q = g.quaternion;
      const yaw = Math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z));
      mesh.rotation.z = yaw;
      mesh.material.opacity = 0.62 * t * t;
    };
    updateFootAo(this._aoLeftFoot, this.leftFootBodyId);
    updateFootAo(this._aoRightFoot, this.rightFootBodyId);

    // 3. Heavy Wall-Ball contact shadow (grounds the deformable beanbag solidly on concrete!)
    const medGrp = this.medBallBodyId >= 0 ? this.bodyGroups[this.medBallBodyId] : null;
    if (medGrp && Math.abs(medGrp.position.x) < 10 && Math.abs(medGrp.position.y) < 10) {
      const mz = Math.max(0, medGrp.position.z - 0.11);
      if (mz < 2.2) {
        const t = clamp(1.0 - mz / 2.2, 0, 1);
        const r = 0.34 + mz * 0.36;
        this._aoMedBall.visible = true;
        this._aoMedBall.position.set(medGrp.position.x, medGrp.position.y, 0.0032);
        this._aoMedBall.scale.set(r, r, 1);
        this._aoMedBall.material.opacity = 0.68 * t * t;
      } else {
        this._aoMedBall.visible = false;
      }
    } else {
      this._aoMedBall.visible = false;
    }

    // 4. Low juggling ball contact shadows (whenever balls near floor / dropped)
    for (let i = 0; i < this.ballBodyIds.length && i < this._aoBalls.length; i++) {
      const bg = this.bodyGroups[this.ballBodyIds[i]];
      const bm = this._aoBalls[i];
      if (!bg) { bm.visible = false; continue; }
      const bz = Math.max(0, bg.position.z - 0.0335);
      if (bz < 0.72) {
        const t = clamp(1.0 - bz / 0.72, 0, 1);
        const r = 0.11 + bz * 0.24;
        bm.visible = true;
        bm.position.set(bg.position.x, bg.position.y, 0.0034);
        bm.scale.set(r, r, 1);
        bm.material.opacity = 0.54 * t * t;
      } else {
        bm.visible = false;
      }
    }
  }

  _initAtmosphereAndDust() {
    // 1. Subtle floating airborne lab dust motes drifting lazily in the overhead softbox light pool
    const nMotes = this._isCoarseMobile ? 40 : 85;
    this._moteBase = new Float32Array(nMotes * 3);
    this._motePhase = new Float32Array(nMotes);
    this._motePos = new Float32Array(nMotes * 3);
    for (let i = 0; i < nMotes; i++) {
      const x = (Math.random() - 0.5) * 6.8;
      const y = (Math.random() - 0.5) * 6.8;
      const z = 0.35 + Math.random() * 4.4;
      this._moteBase[i * 3] = x;
      this._moteBase[i * 3 + 1] = y;
      this._moteBase[i * 3 + 2] = z;
      this._motePos[i * 3] = x;
      this._motePos[i * 3 + 1] = y;
      this._motePos[i * 3 + 2] = z;
      this._motePhase[i] = Math.random() * Math.PI * 2;
    }
    const moteGeo = new THREE.BufferGeometry();
    moteGeo.setAttribute('position', new THREE.BufferAttribute(this._motePos, 3));
    const moteMat = new THREE.PointsMaterial({
      color: 0xd8e0ec,
      map: buildSoftDotTexture(),
      size: 0.022,
      transparent: true,
      opacity: 0.14,
      depthWrite: false,
      sizeAttenuation: true,
    });
    this._motePoints = new THREE.Points(moteGeo, moteMat);
    this._motePoints.frustumCulled = false;
    this.scene.add(this._motePoints);
    this._moteTime = 0;

    // 2. Transient Chalk-Dust & Electrical Scorch-Smoke Sprite Pool
    this._dustTex = buildDustPuffTexture();
    this._dustPuffs = Array.from({ length: MAX_DUST_PUFFS }, () => {
      const mat = new THREE.SpriteMaterial({
        map: this._dustTex,
        color: 0xe6e1d6,
        transparent: true,
        opacity: 0,
        depthWrite: false,
      });
      const spr = new THREE.Sprite(mat);
      spr.visible = false;
      this.scene.add(spr);
      return {
        sprite: spr,
        mat,
        active: false,
        life: 0,
        maxLife: 0.6,
        x: 0, y: 0, z: 0,
        vx: 0, vy: 0, vz: 0,
        startScale: 0.08,
        endScale: 0.32,
        peakAlpha: 0.24,
        buoyancy: 0.15,
        drag: 2.8,
      };
    });
    this._dustCursor = 0;
  }

  /**
   * Emits a subtle, realistic puff of gym chalk dust (medball hits / floor slams)
   * or dark charcoal electrical scorch smoke (robot explosion).
   */
  emitDustPuff(worldPos, intensity = 0.7, isSmoke = false) {
    if (!worldPos || !this._dustPuffs) return;
    const ox = worldPos[0];
    const oy = worldPos[1];
    const oz = Math.max(0.03, worldPos[2]);
    const inten = clamp(intensity, 0.2, 1.3);
    const count = isSmoke ? 12 : clamp(Math.round(4 + inten * 5), 4, 10);

    for (let k = 0; k < count; k++) {
      const p = this._dustPuffs[this._dustCursor];
      this._dustCursor = (this._dustCursor + 1) % MAX_DUST_PUFFS;
      const az = Math.random() * Math.PI * 2;
      const radSpd = isSmoke
        ? (0.25 + Math.random() * 0.75) * inten
        : (0.35 + Math.random() * 0.85) * inten;

      p.active = true;
      p.maxLife = isSmoke ? (1.05 + Math.random() * 0.95) : (0.36 + Math.random() * 0.34);
      p.life = p.maxLife;
      p.x = ox + (Math.random() - 0.5) * (isSmoke ? 0.22 : 0.10);
      p.y = oy + (Math.random() - 0.5) * (isSmoke ? 0.22 : 0.10);
      p.z = oz + Math.random() * (isSmoke ? 0.14 : 0.06);
      p.vx = Math.cos(az) * radSpd;
      p.vy = Math.sin(az) * radSpd;
      p.vz = isSmoke ? (0.45 + Math.random() * 0.65) : (0.14 + Math.random() * 0.38);
      p.startScale = isSmoke ? (0.16 + Math.random() * 0.12) : (0.08 + Math.random() * 0.07);
      p.endScale = isSmoke ? (0.72 + Math.random() * 0.50) : (0.30 + Math.random() * 0.26) * (0.75 + 0.35 * inten);
      p.peakAlpha = isSmoke ? (0.36 + Math.random() * 0.14) : (0.22 + Math.random() * 0.13) * clamp(inten, 0.45, 1.15);
      p.buoyancy = isSmoke ? 0.48 : -0.18;
      p.drag = isSmoke ? 1.85 : 3.4;

      if (isSmoke) {
        const g = 0.16 + Math.random() * 0.12;
        p.mat.color.setRGB(g, g * 0.98, g * 0.96);
      } else {
        const v = 0.82 + Math.random() * 0.14;
        p.mat.color.setRGB(v, v * 0.97, v * 0.92);
      }
      p.mat.rotation = Math.random() * Math.PI * 2;
      p.mat.opacity = 0;
      p.sprite.position.set(p.x, p.y, p.z);
      p.sprite.scale.set(p.startScale, p.startScale, 1);
      p.sprite.visible = true;
    }
  }

  _updateAtmosphereAndDust(dt) {
    // 1. Gentle Brownian drift of airborne lab motes
    if (this._motePoints) {
      this._moteTime += dt;
      const t = this._moteTime;
      const base = this._moteBase;
      const pos = this._motePos;
      const ph = this._motePhase;
      const n = ph.length;
      for (let i = 0; i < n; i++) {
        const o = i * 3;
        const p = ph[i];
        pos[o] = base[o] + Math.sin(t * 0.28 + p) * 0.18;
        pos[o + 1] = base[o + 1] + Math.cos(t * 0.23 + p * 1.3) * 0.18;
        pos[o + 2] = base[o + 2] + Math.sin(t * 0.19 + p * 0.7) * 0.10;
      }
      this._motePoints.geometry.attributes.position.needsUpdate = true;
    }

    // 2. Update transient chalk dust & electrical scorch smoke sprites
    if (!this._dustPuffs) return;
    for (const p of this._dustPuffs) {
      if (!p.active) continue;
      p.life -= dt;
      if (p.life <= 0) {
        p.active = false;
        p.sprite.visible = false;
        continue;
      }
      const drag = Math.exp(-p.drag * dt);
      p.vx *= drag;
      p.vy *= drag;
      p.vz = p.vz * drag + p.buoyancy * dt;
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.z = Math.max(0.03, p.z + p.vz * dt);

      const age = 1.0 - p.life / p.maxLife; // 0 -> 1
      const fadeIn = Math.min(1.0, age / 0.14);
      const fadeOut = Math.pow(1.0 - age, 1.5);
      const sc = p.startScale + (p.endScale - p.startScale) * Math.pow(age, 0.62);
      p.sprite.position.set(p.x, p.y, p.z);
      p.sprite.scale.set(sc, sc, 1);
      p.mat.opacity = p.peakAlpha * fadeIn * fadeOut;
    }
  }

  clearDust() {
    if (!this._dustPuffs) return;
    for (const p of this._dustPuffs) {
      p.active = false;
      p.life = 0;
      p.sprite.visible = false;
    }
  }

  updateTelemetry(sample) {
    if (this._telemetryDisplay) {
      this._telemetryDisplay.pushSample(sample);
    }
  }

  resetTelemetry() {
    if (this._telemetryDisplay) {
      this._telemetryDisplay.reset();
    }
  }

  _initSparkSystem() {
    this._sparkActive = new Uint8Array(MAX_SPARKS);
    this._sparkPos = new Float32Array(MAX_SPARKS * 3);
    this._sparkVel = new Float32Array(MAX_SPARKS * 3);
    this._sparkLife = new Float32Array(MAX_SPARKS);
    this._sparkMaxLife = new Float32Array(MAX_SPARKS);
    this._sparkDrag = new Float32Array(MAX_SPARKS);
    this._sparkWidth = new Float32Array(MAX_SPARKS);
    this._sparkTemp = new Float32Array(MAX_SPARKS);
    this._sparkPhase = new Float32Array(MAX_SPARKS);
    this._sparkCanFork = new Uint8Array(MAX_SPARKS);
    this._sparkGen = new Uint8Array(MAX_SPARKS);
    this._sparkCursor = 0;

    // 1. Camera-aligned tapered molten-metal spark streak quads (zero polka-dots, zero 1px lines!)
    this._sparkQuadPos = new Float32Array(MAX_SPARKS * 4 * 3);
    this._sparkQuadCol = new Float32Array(MAX_SPARKS * 4 * 3);
    const sparkUv = new Float32Array(MAX_SPARKS * 4 * 2);
    const sparkIdx = new Uint16Array(MAX_SPARKS * 6);
    for (let i = 0; i < MAX_SPARKS; i++) {
      const uo = i * 8;
      sparkUv[uo] = 0; sparkUv[uo + 1] = 0;
      sparkUv[uo + 2] = 0; sparkUv[uo + 3] = 1;
      sparkUv[uo + 4] = 1; sparkUv[uo + 5] = 0;
      sparkUv[uo + 6] = 1; sparkUv[uo + 7] = 1;

      const v0 = i * 4;
      const io = i * 6;
      sparkIdx[io] = v0;     sparkIdx[io + 1] = v0 + 1; sparkIdx[io + 2] = v0 + 2;
      sparkIdx[io + 3] = v0 + 2; sparkIdx[io + 4] = v0 + 1; sparkIdx[io + 5] = v0 + 3;
    }
    const sparkGeo = new THREE.BufferGeometry();
    sparkGeo.setAttribute('position', new THREE.BufferAttribute(this._sparkQuadPos, 3));
    sparkGeo.setAttribute('color', new THREE.BufferAttribute(this._sparkQuadCol, 3));
    sparkGeo.setAttribute('uv', new THREE.BufferAttribute(sparkUv, 2));
    sparkGeo.setIndex(new THREE.BufferAttribute(sparkIdx, 1));
    sparkGeo.setDrawRange(0, 0);

    const sparkMat = new THREE.MeshBasicMaterial({
      map: buildSparkStreakTexture(),
      vertexColors: true,
      transparent: true,
      opacity: 1.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    this._sparkMesh = new THREE.Mesh(sparkGeo, sparkMat);
    this._sparkMesh.frustumCulled = false;
    this.scene.add(this._sparkMesh);

    // 2. Jagged high-voltage electric arc plasma filaments right at the short-circuiting joint!
    this._arcs = Array.from({ length: MAX_ARCS }, () => ({
      active: false,
      life: 0,
      maxLife: 0.08,
      ax: 0, ay: 0, az: 0,
      bx: 0, by: 0, bz: 0,
      width: 0.006,
      jitter: 0.016,
    }));
    this._arcCursor = 0;

    const maxArcQuads = MAX_ARCS * ARC_SEGS;
    this._arcQuadPos = new Float32Array(maxArcQuads * 4 * 3);
    this._arcQuadCol = new Float32Array(maxArcQuads * 4 * 3);
    const arcUv = new Float32Array(maxArcQuads * 4 * 2);
    const arcIdx = new Uint16Array(maxArcQuads * 6);
    for (let i = 0; i < maxArcQuads; i++) {
      const uo = i * 8;
      arcUv[uo] = 0; arcUv[uo + 1] = 0;
      arcUv[uo + 2] = 0; arcUv[uo + 3] = 1;
      arcUv[uo + 4] = 1; arcUv[uo + 5] = 0;
      arcUv[uo + 6] = 1; arcUv[uo + 7] = 1;

      const v0 = i * 4;
      const io = i * 6;
      arcIdx[io] = v0;     arcIdx[io + 1] = v0 + 1; arcIdx[io + 2] = v0 + 2;
      arcIdx[io + 3] = v0 + 2; arcIdx[io + 4] = v0 + 1; arcIdx[io + 5] = v0 + 3;
    }
    const arcGeo = new THREE.BufferGeometry();
    arcGeo.setAttribute('position', new THREE.BufferAttribute(this._arcQuadPos, 3));
    arcGeo.setAttribute('color', new THREE.BufferAttribute(this._arcQuadCol, 3));
    arcGeo.setAttribute('uv', new THREE.BufferAttribute(arcUv, 2));
    arcGeo.setIndex(new THREE.BufferAttribute(arcIdx, 1));
    arcGeo.setDrawRange(0, 0);

    const arcMat = new THREE.MeshBasicMaterial({
      map: buildArcBoltTexture(),
      vertexColors: true,
      transparent: true,
      opacity: 1.0,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
      toneMapped: false,
    });
    this._arcMesh = new THREE.Mesh(arcGeo, arcMat);
    this._arcMesh.frustumCulled = false;
    this.scene.add(this._arcMesh);

    // 3. Tight brief optical arc-flash sprites right at the short-circuit contact point
    const flareTex = buildArcFlareTexture();
    this._arcFlares = Array.from({ length: 3 }, () => {
      const mat = new THREE.SpriteMaterial({
        map: flareTex,
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const spr = new THREE.Sprite(mat);
      spr.visible = false;
      this.scene.add(spr);
      return { sprite: spr, mat, life: 0, maxLife: 0.06, peakScale: 0.14 };
    });
    this._arcFlareIdx = 0;

    // 4. Single shared dynamic FX PointLight for both electric arcs & explosion flash
    // (cuts idle per-pixel point-light BRDF evaluations across fullscreen pixels by 67%!)
    this._fxLight = new THREE.PointLight(0xa8ecff, 0, 6.5, 1.8);
    this.scene.add(this._fxLight);
    this._fxLightState = { life: 0, maxLife: 0.09, peak: 0, isBlast: false };
    this._fxLightColorToggle = 0;
  }

  _spawnSingleSpark(x, y, z, vx, vy, vz, maxLife, drag, width, temp, canFork, gen) {
    const idx = this._sparkCursor;
    this._sparkCursor = (this._sparkCursor + 1) % MAX_SPARKS;
    this._sparkActive[idx] = 1;
    const p3 = idx * 3;
    this._sparkPos[p3] = x;
    this._sparkPos[p3 + 1] = y;
    this._sparkPos[p3 + 2] = z;
    this._sparkVel[p3] = vx;
    this._sparkVel[p3 + 1] = vy;
    this._sparkVel[p3 + 2] = vz;
    this._sparkLife[idx] = maxLife;
    this._sparkMaxLife[idx] = maxLife;
    this._sparkDrag[idx] = drag;
    this._sparkWidth[idx] = width;
    this._sparkTemp[idx] = temp;
    this._sparkPhase[idx] = Math.random() * Math.PI * 2;
    this._sparkCanFork[idx] = canFork;
    this._sparkGen[idx] = gen;
  }

  emitSparkBurst(worldPos, count = 26, intensity = 0.85, compact = false, outDir = null) {
    if (!worldPos) return;
    const ox = worldPos[0];
    const oy = worldPos[1];
    const oz = Math.max(0.025, worldPos[2]);

    // Primary high-velocity directional welding/short-circuit jet (tight realistic spray cone!)
    let jx, jy, jz;
    if (outDir && outDir.length === 3) {
      const dLen = Math.hypot(outDir[0], outDir[1], outDir[2]) || 1.0;
      jx = outDir[0] / dLen + (Math.random() - 0.5) * 0.45;
      jy = outDir[1] / dLen + (Math.random() - 0.5) * 0.45;
      jz = Math.max(0.15, outDir[2] / dLen + (Math.random() - 0.35) * 0.45);
      const jLen = Math.hypot(jx, jy, jz) || 1.0;
      jx /= jLen; jy /= jLen; jz /= jLen;
    } else {
      const jetAz = Math.random() * Math.PI * 2;
      const jetEl = 0.25 + Math.random() * 0.85;
      jx = Math.cos(jetEl) * Math.cos(jetAz);
      jy = Math.cos(jetEl) * Math.sin(jetAz);
      jz = Math.sin(jetEl);
    }

    const n = compact
      ? clamp(Math.round(count), 4, 12)
      : Math.min(84, Math.max(16, Math.round(count * 1.45)));
    for (let k = 0; k < n; k++) {
      // Mix: 55% tight fast directional jet, 30% medium spray, 15% heavier slower glowing embers
      const r = Math.random();
      let vx, vy, vz, speed, drag, maxLife, width, temp, canFork;
      if (r < 0.55) {
        // Fast incandescent shower streaks
        const spread = compact ? 0.52 : 0.42;
        vx = jx + (Math.random() * 2 - 1) * spread;
        vy = jy + (Math.random() * 2 - 1) * spread;
        vz = jz + (Math.random() * 2 - 0.65) * spread;
        speed = compact
          ? (1.7 + Math.random() * 2.4) * (0.75 + 0.35 * intensity)
          : (2.6 + Math.random() * 4.4) * (0.70 + 0.45 * intensity);
        drag = compact ? (3.2 + Math.random() * 2.0) : (2.8 + Math.random() * 2.2);
        maxLife = compact ? (0.14 + Math.random() * 0.22) : (0.18 + Math.random() * 0.36);
        width = compact ? (0.0075 + Math.random() * 0.005) : (0.0085 + Math.random() * 0.0065);
        temp = 0.94 + Math.random() * 0.22;
        canFork = Math.random() < (compact ? 0.14 : 0.26) ? 1 : 0;
      } else if (r < 0.85) {
        // Wide chaotic short-circuit splash droplets
        vx = (compact ? jx * 0.45 : 0) + (Math.random() * 2 - 1) * 1.05;
        vy = (compact ? jy * 0.45 : 0) + (Math.random() * 2 - 1) * 1.05;
        vz = 0.22 + Math.random() * 1.05;
        speed = compact
          ? (1.2 + Math.random() * 1.9) * (0.75 + 0.35 * intensity)
          : (1.6 + Math.random() * 3.4) * (0.65 + 0.45 * intensity);
        drag = compact ? (2.8 + Math.random() * 1.8) : (2.4 + Math.random() * 1.9);
        maxLife = compact ? (0.18 + Math.random() * 0.26) : (0.24 + Math.random() * 0.44);
        width = compact ? (0.008 + Math.random() * 0.0055) : (0.0095 + Math.random() * 0.0070);
        temp = 0.90 + Math.random() * 0.22;
        canFork = Math.random() < (compact ? 0.12 : 0.22) ? 1 : 0;
      } else {
        // Heavier, longer-burning molten globs that bounce & skitter across the concrete floor
        vx = jx * 0.55 + (Math.random() * 2 - 1) * 0.80;
        vy = jy * 0.55 + (Math.random() * 2 - 1) * 0.80;
        vz = 0.38 + Math.random() * 0.85;
        speed = compact
          ? (0.9 + Math.random() * 1.5) * (0.75 + 0.30 * intensity)
          : (1.1 + Math.random() * 2.2) * (0.70 + 0.40 * intensity);
        drag = compact ? (2.0 + Math.random() * 1.1) : (1.6 + Math.random() * 1.1);
        maxLife = compact ? (0.28 + Math.random() * 0.26) : (0.50 + Math.random() * 0.54);
        width = compact ? (0.0095 + Math.random() * 0.005) : (0.012 + Math.random() * 0.0065);
        temp = 0.84 + Math.random() * 0.20;
        canFork = Math.random() < (compact ? 0.08 : 0.14) ? 1 : 0;
      }
      const vLen = Math.hypot(vx, vy, vz) + 1e-4;
      this._spawnSingleSpark(
        ox + (Math.random() - 0.5) * 0.022,
        oy + (Math.random() - 0.5) * 0.022,
        oz + Math.random() * 0.022,
        (vx / vLen) * speed,
        (vy / vLen) * speed,
        Math.max(0.18, (vz / vLen) * speed),
        maxLife,
        drag,
        width,
        temp,
        canFork,
        0
      );
    }

    // Spawn 1-2 jagged blue-white electric arc filaments right across the short-circuiting joint!
    const nArcs = compact ? 1 : (intensity > 0.78 ? 2 : 1);
    for (let a = 0; a < nArcs; a++) {
      const arc = this._arcs[this._arcCursor];
      this._arcCursor = (this._arcCursor + 1) % MAX_ARCS;
      const len = compact
        ? (0.045 + Math.random() * 0.055)
        : (0.07 + Math.random() * 0.13 * clamp(intensity, 0.5, 1.3));
      const az = Math.random() * Math.PI * 2;
      const el = (Math.random() - 0.25) * 1.2;
      arc.active = true;
      arc.maxLife = compact ? (0.055 + Math.random() * 0.045) : (0.075 + Math.random() * 0.085);
      arc.life = arc.maxLife;
      arc.ax = ox + (Math.random() - 0.5) * 0.018;
      arc.ay = oy + (Math.random() - 0.5) * 0.018;
      arc.az = oz + Math.random() * 0.018;
      arc.bx = arc.ax + Math.cos(el) * Math.cos(az) * len;
      arc.by = arc.ay + Math.cos(el) * Math.sin(az) * len;
      arc.bz = Math.max(0.015, arc.az + Math.sin(el) * len);
      arc.width = compact ? (0.0045 + Math.random() * 0.0035) : (0.006 + Math.random() * 0.005);
      arc.jitter = compact ? (0.009 + Math.random() * 0.010) : (0.014 + Math.random() * 0.016);
    }

    // Brief optical plasma core flare right at the arc contact point
    const fl = this._arcFlares[this._arcFlareIdx];
    this._arcFlareIdx = (this._arcFlareIdx + 1) % this._arcFlares.length;
    fl.sprite.position.set(ox, oy, oz + 0.012);
    fl.maxLife = compact ? (0.035 + Math.random() * 0.028) : (0.045 + Math.random() * 0.040);
    fl.life = fl.maxLife;
    fl.peakScale = compact
      ? (0.062 + Math.random() * 0.038) * clamp(intensity, 0.65, 1.15)
      : (0.095 + Math.random() * 0.085) * clamp(intensity, 0.6, 1.25);
    fl.sprite.scale.set(fl.peakScale, fl.peakScale, 1);
    fl.mat.opacity = compact ? 0.85 : 0.95;
    fl.sprite.visible = true;

    // Trigger shared dynamic electric-arc PointLight flash (unless blast flash is currently active)
    if (!this._fxLightState.isBlast || this._fxLightState.life <= 0) {
      this._fxLight.position.set(ox, oy, oz + 0.04);
      this._fxLight.color.setHex((this._fxLightColorToggle++ & 1) === 0 ? 0xa8ecff : 0xffb84d);
      this._fxLightState.maxLife = compact ? (0.055 + Math.random() * 0.035) : (0.075 + Math.random() * 0.065);
      this._fxLightState.life = this._fxLightState.maxLife;
      this._fxLightState.peak = compact
        ? (2.4 + Math.random() * 1.6) * (0.70 + 0.45 * intensity)
        : (5.2 + Math.random() * 3.8) * (0.65 + 0.55 * intensity);
      this._fxLightState.isBlast = false;
      this._fxLight.intensity = this._fxLightState.peak;
    }
  }

  clearSparks() {
    if (!this._sparkActive) return;
    this._sparkActive.fill(0);
    this._sparkMesh.geometry.setDrawRange(0, 0);
    for (const arc of this._arcs) arc.active = false;
    this._arcMesh.geometry.setDrawRange(0, 0);
    for (const fl of this._arcFlares) {
      fl.life = 0;
      fl.sprite.visible = false;
    }
    if (this._fxLight) {
      this._fxLightState.life = 0;
      this._fxLightState.isBlast = false;
      this._fxLight.intensity = 0;
    }
  }

  /** Write one camera-facing tapered glowing ribbon quad into posArr/colArr. */
  _writeRibbonQuad(posArr, colArr, qIdx, tx, ty, tz, hx, hy, hz, wTail, wHead, tr, tg, tb, hr, hg, hb, cx, cy, cz) {
    const dx = hx - tx;
    const dy = hy - ty;
    const dz = hz - tz;
    const dLen = Math.hypot(dx, dy, dz);
    if (dLen < 1e-5) return false;
    const dnx = dx / dLen, dny = dy / dLen, dnz = dz / dLen;

    // Vector from ribbon midpoint to camera
    const vx = cx - 0.5 * (tx + hx);
    const vy = cy - 0.5 * (ty + hy);
    const vz = cz - 0.5 * (tz + hz);

    // Screen-space perpendicular side vector = normalize(D x V)
    let sx = dny * vz - dnz * vy;
    let sy = dnz * vx - dnx * vz;
    let sz = dnx * vy - dny * vx;
    const sLen = Math.hypot(sx, sy, sz);
    if (sLen < 1e-5) {
      sx = 0; sy = 1; sz = 0;
    } else {
      sx /= sLen; sy /= sLen; sz /= sLen;
    }

    const po = qIdx * 12;
    // v0: tail -side, v1: tail +side, v2: head -side, v3: head +side
    posArr[po]      = tx - sx * wTail; posArr[po + 1]  = ty - sy * wTail; posArr[po + 2]  = tz - sz * wTail;
    posArr[po + 3]  = tx + sx * wTail; posArr[po + 4]  = ty + sy * wTail; posArr[po + 5]  = tz + sz * wTail;
    posArr[po + 6]  = hx - sx * wHead; posArr[po + 7]  = hy - sy * wHead; posArr[po + 8]  = hz - sz * wHead;
    posArr[po + 9]  = hx + sx * wHead; posArr[po + 10] = hy + sy * wHead; posArr[po + 11] = hz + sz * wHead;

    colArr[po]     = tr; colArr[po + 1]  = tg; colArr[po + 2]  = tb;
    colArr[po + 3] = tr; colArr[po + 4]  = tg; colArr[po + 5]  = tb;
    colArr[po + 6] = hr; colArr[po + 7]  = hg; colArr[po + 8]  = hb;
    colArr[po + 9] = hr; colArr[po + 10] = hg; colArr[po + 11] = hb;
    return true;
  }

  _updateSparks(dt) {
    if (!this._sparkActive) return;
    const cx = this.camera.position.x;
    const cy = this.camera.position.y;
    const cz = this.camera.position.z;
    const qPos = this._sparkQuadPos;
    const qCol = this._sparkQuadCol;

    // Defer secondary spawns (mid-air carbon starbursts & concrete floor splashes) until after loop
    const pendingSpawns = [];

    let aliveQuads = 0;
    for (let i = 0; i < MAX_SPARKS; i++) {
      if (!this._sparkActive[i]) continue;
      const life = this._sparkLife[i] - dt;
      if (life <= 0) {
        this._sparkActive[i] = 0;
        continue;
      }
      this._sparkLife[i] = life;

      const o = i * 3;
      const drag = Math.exp(-this._sparkDrag[i] * dt);
      // Burning molten metal droplets experience high aerodynamic drag + slight chaotic flutter
      let vx = (this._sparkVel[o] + (Math.random() - 0.5) * 2.2 * dt) * drag;
      let vy = (this._sparkVel[o + 1] + (Math.random() - 0.5) * 2.2 * dt) * drag;
      let vz = (this._sparkVel[o + 2] - 9.81 * dt + (Math.random() - 0.5) * 1.2 * dt) * drag;

      let x = this._sparkPos[o] + vx * dt;
      let y = this._sparkPos[o + 1] + vy * dt;
      let z = this._sparkPos[o + 2] + vz * dt;

      // Realistic concrete studio floor bounce + molten micro-splash!
      if (z < 0.007) {
        z = 0.007;
        if (vz < -0.35) {
          const hitSpd = -vz;
          vz = hitSpd * (0.26 + Math.random() * 0.28);
          vx = vx * 0.62 + (Math.random() - 0.5) * 1.05;
          vy = vy * 0.62 + (Math.random() - 0.5) * 1.05;
          if (this._sparkGen[i] === 0 && hitSpd > 1.1 && Math.random() < 0.36 && pendingSpawns.length < 64) {
            for (let s = 0; s < 2; s++) {
              const ang = Math.random() * Math.PI * 2;
              const spd = 0.7 + Math.random() * 1.7;
              pendingSpawns.push([
                x, y, 0.012,
                Math.cos(ang) * spd + vx * 0.3,
                Math.sin(ang) * spd + vy * 0.3,
                0.35 + Math.random() * 1.0,
                0.08 + Math.random() * 0.14,
                4.2,
                0.0042,
                0.98,
                0,
                1,
              ]);
            }
          }
        } else {
          vz = 0;
          vx *= 0.80;
          vy *= 0.80;
        }
      }

      this._sparkPos[o] = x;
      this._sparkPos[o + 1] = y;
      this._sparkPos[o + 2] = z;
      this._sparkVel[o] = vx;
      this._sparkVel[o + 1] = vy;
      this._sparkVel[o + 2] = vz;

      const u = clamp(life / this._sparkMaxLife[i], 0, 1);

      // Authentic carbon-steel / short-circuit mid-air starburst forking!
      if (this._sparkCanFork[i] && u < 0.34 && pendingSpawns.length < 64) {
        this._sparkCanFork[i] = 0;
        const nForks = 2 + (Math.random() < 0.45 ? 1 : 0);
        for (let f = 0; f < nForks; f++) {
          const az = Math.random() * Math.PI * 2;
          const el = (Math.random() - 0.3) * 1.4;
          const sp = 1.2 + Math.random() * 1.8;
          pendingSpawns.push([
            x, y, z,
            vx * 0.45 + Math.cos(el) * Math.cos(az) * sp,
            vy * 0.45 + Math.cos(el) * Math.sin(az) * sp,
            vz * 0.45 + Math.sin(el) * sp,
            0.055 + Math.random() * 0.095,
            5.0,
            0.0044,
            1.10,
            0,
            1,
          ]);
        }
      }

      // True shutter-exposure motion-blur streak length (collapses smoothly to glowing cinder when slow!)
      const spd = Math.hypot(vx, vy, vz);
      const streak = clamp(spd * 0.036, 0.016, 0.27);
      let tx, ty, tz;
      if (spd > 0.08) {
        const invS = streak / spd;
        tx = x - vx * invS;
        ty = y - vy * invS;
        tz = Math.max(0.004, z - vz * invS);
      } else {
        tx = x; ty = y; tz = z - 0.014;
      }

      // Physical blackbody cooling curve (texture already supplies white-core -> fiery-orange cross-section!)
      const temp = clamp(u * this._sparkTemp[i], 0.0, 1.15);
      const flick = 0.76 + 0.24 * Math.sin(this._sparkPhase[i] + life * 52.0);
      const fade = Math.min(1.0, u * 2.8) * flick;

      const hr = 1.0 * fade;
      const hg = clamp(0.45 + 0.55 * Math.pow(temp, 0.65), 0.18, 1.0) * fade;
      const hb = clamp(Math.pow(temp, 1.4) * 0.92, 0.04, 1.0) * fade;

      const tr = clamp(0.96 * Math.pow(temp, 0.42), 0.0, 1.0) * fade * 0.85;
      const tg = clamp(0.55 * temp * temp, 0.0, 0.78) * fade * 0.85;
      const tb = clamp((temp - 0.68) * 1.4, 0.0, 0.35) * fade * 0.85;

      const wHead = this._sparkWidth[i] * (0.62 + 0.38 * Math.sqrt(u));
      const wTail = wHead * 0.32;

      if (this._writeRibbonQuad(qPos, qCol, aliveQuads, tx, ty, tz, x, y, z, wTail, wHead, tr, tg, tb, hr, hg, hb, cx, cy, cz)) {
        aliveQuads += 1;
      }
    }

    for (let s = 0; s < pendingSpawns.length; s++) {
      this._spawnSingleSpark(...pendingSpawns[s]);
    }

    if (aliveQuads > 0 || this._sparkMesh.geometry.drawRange.count > 0) {
      this._sparkMesh.geometry.attributes.position.needsUpdate = true;
      this._sparkMesh.geometry.attributes.color.needsUpdate = true;
      this._sparkMesh.geometry.setDrawRange(0, aliveQuads * 6);
    }

    // Update jagged flickering electric arc filaments right at the short-circuiting joints!
    const aPos = this._arcQuadPos;
    const aCol = this._arcQuadCol;
    let arcQuads = 0;
    for (const arc of this._arcs) {
      if (!arc.active) continue;
      arc.life -= dt;
      if (arc.life <= 0) {
        arc.active = false;
        continue;
      }
      const u = clamp(arc.life / arc.maxLife, 0, 1);
      // Violent high-frequency arc flicker
      const flick = Math.random() < 0.18 ? 0.15 : (0.65 + 0.35 * Math.random());
      const br = u * flick;
      const r = 0.78 * br;
      const g = 0.95 * br;
      const b = 1.00 * br;
      const w = arc.width * (0.5 + 0.65 * u);

      let px = arc.ax, py = arc.ay, pz = arc.az;
      for (let seg = 1; seg <= ARC_SEGS; seg++) {
        const frac = seg / ARC_SEGS;
        const env = Math.sin(frac * Math.PI); // pinned at endpoints, jagged in middle
        const nx = arc.ax + (arc.bx - arc.ax) * frac + (Math.random() * 2 - 1) * arc.jitter * env;
        const ny = arc.ay + (arc.by - arc.ay) * frac + (Math.random() * 2 - 1) * arc.jitter * env;
        const nz = Math.max(0.01, arc.az + (arc.bz - arc.az) * frac + (Math.random() * 2 - 1) * arc.jitter * env);
        if (this._writeRibbonQuad(aPos, aCol, arcQuads, px, py, pz, nx, ny, nz, w, w, r, g, b, r, g, b, cx, cy, cz)) {
          arcQuads += 1;
        }
        px = nx; py = ny; pz = nz;
      }
    }
    if (arcQuads > 0 || this._arcMesh.geometry.drawRange.count > 0) {
      this._arcMesh.geometry.attributes.position.needsUpdate = true;
      this._arcMesh.geometry.attributes.color.needsUpdate = true;
      this._arcMesh.geometry.setDrawRange(0, arcQuads * 6);
    }

    // Update tight optical arc-flash core sprites
    for (const fl of this._arcFlares) {
      if (fl.life > 0) {
        fl.life = Math.max(0, fl.life - dt);
        const u = fl.life / fl.maxLife;
        const flick = 0.65 + 0.35 * Math.random();
        const sc = fl.peakScale * (0.35 + 0.65 * Math.sqrt(u));
        fl.sprite.scale.set(sc, sc, 1);
        fl.mat.opacity = 0.95 * u * u * flick;
      } else if (fl.sprite.visible) {
        fl.sprite.visible = false;
      }
    }

    // Flickering dynamic electric arc point lights
    // Flickering shared dynamic electric arc / blast point light
    const fxs = this._fxLightState;
    if (fxs && fxs.life > 0) {
      fxs.life = Math.max(0, fxs.life - dt);
      const u = fxs.life / fxs.maxLife;
      const flicker = fxs.isBlast ? 1.0 : (0.50 + 0.50 * Math.random());
      this._fxLight.intensity = fxs.peak * u * u * flicker;
      if (fxs.life <= 0) {
        fxs.isBlast = false;
        this._fxLight.intensity = 0;
      }
    } else if (this._fxLight && this._fxLight.intensity > 0) {
      this._fxLight.intensity = 0;
    }
  }

  _initExplosionVfx() {
    this._exploded = false;
    this._explodeElapsed = 0;
    this._debris = [];
    this._shakeTime = 0;
    this._shakeDur = 0.22;
    this._shakeAmp = 0.032;
  }

  triggerExplosion(originPos) {
    if (!originPos || this._exploded) return;
    const ox = originPos[0];
    const oy = originPos[1];
    const oz = Math.max(0.10, originPos[2]);

    this._exploded = true;
    this._explodeElapsed = 0;
    this._debris = [];
    this._debrisSparkCd = 0.055;
    this._shakeDur = 0.22;
    this._shakeTime = this._shakeDur;
    this._shakeAmp = 0.032;

    if (this._fxLight) {
      this._fxLight.position.set(ox, oy, oz + 0.22);
      this._fxLight.color.setHex(0xffbe66);
      this._fxLightState.maxLife = 0.26;
      this._fxLightState.life = 0.26;
      this._fxLightState.peak = 15.0;
      this._fxLightState.isBlast = true;
      this._fxLight.intensity = 15.0;
    }

    // Brief dark electrical-scorch smoke plume rising from the short-circuited chassis
    this.emitDustPuff([ox, oy, oz + 0.08], 1.15, true);

    // Massive multi-jet incandescent spark eruption + crackling electric arcs across the chassis!
    for (let j = 0; j < 5; j++) {
      this.emitSparkBurst(
        [ox + (Math.random() - 0.5) * 0.24, oy + (Math.random() - 0.5) * 0.24, oz + 0.04 + Math.random() * 0.12],
        60,
        1.15
      );
    }
    // Dense 360-degree hot molten shower with extra long-burning embers & starburst forks
    for (let k = 0; k < 180; k++) {
      const az = Math.random() * Math.PI * 2;
      const el = 0.08 + Math.random() * 1.25;
      const isHeavy = Math.random() < 0.24;
      const spd = isHeavy ? (1.4 + Math.random() * 2.8) : (2.6 + Math.random() * 5.2);
      const drag = isHeavy ? (1.4 + Math.random() * 1.0) : (2.3 + Math.random() * 2.1);
      const maxLife = isHeavy ? (0.55 + Math.random() * 0.65) : (0.24 + Math.random() * 0.46);
      const width = isHeavy ? (0.011 + Math.random() * 0.006) : (0.008 + Math.random() * 0.006);
      this._spawnSingleSpark(
        ox + (Math.random() - 0.5) * 0.16,
        oy + (Math.random() - 0.5) * 0.16,
        oz + 0.03 + Math.random() * 0.12,
        Math.cos(el) * Math.cos(az) * spd,
        Math.cos(el) * Math.sin(az) * spd,
        Math.max(0.35, Math.sin(el) * spd),
        maxLife,
        drag,
        width,
        0.92 + Math.random() * 0.24,
        Math.random() < 0.34 ? 1 : 0,
        0
      );
    }

    // Pop EVERY constituent robot part cleanly apart from its true center of mass!
    for (const bi of this.robotBodyIds) {
      const grp = this.bodyGroups[bi];
      const hull = this._bodyHull.get(bi);
      if (!grp || !hull) continue;

      // Compute exact world Center-of-Mass from current body origin + rotated localCom
      const q = grp.quaternion;
      const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
      const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
      const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
      const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);
      const [cx, cy, cz] = hull.com;
      const comX = grp.position.x + r00 * cx + r01 * cy + r02 * cz;
      const comY = grp.position.y + r10 * cx + r11 * cy + r12 * cz;
      const comZ = Math.max(0.06, grp.position.z + r20 * cx + r21 * cy + r22 * cz);

      let dx = comX - ox;
      let dy = comY - oy;
      let dz = comZ - oz;
      const horiz = Math.hypot(dx, dy);
      if (horiz < 0.07) {
        const ang = Math.random() * Math.PI * 2;
        dx = Math.cos(ang);
        dy = Math.sin(ang);
      } else {
        dx /= horiz;
        dy /= horiz;
      }

      const cls = this._bodySizeClass.get(bi) || 'med';
      const radialSpeed =
        cls === 'heavy'
          ? 0.42 + Math.random() * 0.55
          : cls === 'med'
            ? 0.72 + Math.random() * 0.78
            : 0.95 + Math.random() * 0.95;
      const upSpeed =
        cls === 'heavy'
          ? 0.95 + Math.random() * 0.65
          : cls === 'med'
            ? 1.15 + Math.random() * 0.85
            : 1.30 + Math.random() * 1.00;

      // Mild tangential spread so adjacent joints separate cleanly
      const spreadAng = (Math.random() - 0.5) * 0.55;
      const ca = Math.cos(spreadAng), sa = Math.sin(spreadAng);
      const rdx = dx * ca - dy * sa;
      const rdy = dx * sa + dy * ca;

      const spinMax = cls === 'heavy' ? 4.2 : cls === 'med' ? 7.2 : 10.5;

      this._debris.push({
        bi,
        grp,
        hull,
        cls,
        comX,
        comY,
        comZ,
        restitution: cls === 'heavy' ? 0.24 : cls === 'med' ? 0.30 : 0.36,
        vx: rdx * radialSpeed + (Math.random() - 0.5) * 0.35,
        vy: rdy * radialSpeed + (Math.random() - 0.5) * 0.35,
        vz: upSpeed + Math.max(0, dz) * 0.55,
        wx: (Math.random() * 2 - 1) * spinMax,
        wy: (Math.random() * 2 - 1) * spinMax,
        wz: (Math.random() * 2 - 1) * spinMax,
        sleepTimer: 0,
        asleep: false,
      });
    }
  }

  clearExplosion() {
    this._exploded = false;
    this._explodeElapsed = 0;
    this._debris = [];
    this._shakeTime = 0;
    if (this._fxLight) {
      this._fxLightState.life = 0;
      this._fxLightState.isBlast = false;
      this._fxLight.intensity = 0;
    }
    this.clearDust();
  }

  _updateExplosion(dt) {
    if (this._shakeTime > 0) {
      this._shakeTime = Math.max(0, this._shakeTime - dt);
    }
    if (!this._exploded) return;

    this._explodeElapsed += dt;
    const t = this._explodeElapsed;

    // Secondary short-circuit spark sprays popping off flying severed joints during the first 0.52s
    if (t < 0.52 && this._debris.length > 0) {
      this._debrisSparkCd -= dt;
      if (this._debrisSparkCd <= 0) {
        const d = this._debris[Math.floor(Math.random() * this._debris.length)];
        this.emitSparkBurst([d.comX, d.comY, Math.max(0.04, d.comZ)], 28, 0.90);
        this._debrisSparkCd = 0.075 + Math.random() * 0.065;
      }
    }

    // Passive multi-point sequential-impulse rigid-body physics (zero floor clipping, zero dancing!)
    const nSub = 4;
    const subDt = dt / nSub;
    const airDrag = Math.exp(-0.24 * subDt);
    const linDampContact = Math.exp(-3.2 * subDt);
    const angDampContact = Math.exp(-4.2 * subDt);
    const FLOOR_Z = 0.002;
    const MU = 0.58;

    for (const d of this._debris) {
      if (d.asleep) continue;

      const pts = d.hull.pts;
      const nPts = pts.length;
      const inertia = d.hull.inertia;
      const invI = 1.0 / inertia;
      const q = d.grp.quaternion;

      for (let sub = 0; sub < nSub; sub++) {
        if (d.asleep) break;

        d.vx *= airDrag;
        d.vy *= airDrag;
        d.vz = (d.vz - 9.81 * subDt) * airDrag;

        d.comX += d.vx * subDt;
        d.comY += d.vy * subDt;
        d.comZ += d.vz * subDt;

        // Integrate 3D tumble rotation around COM
        const wMag = Math.hypot(d.wx, d.wy, d.wz);
        if (wMag > 1e-4) {
          this._tmpAxis.set(d.wx / wMag, d.wy / wMag, d.wz / wMag);
          this._tmpQ1.setFromAxisAngle(this._tmpAxis, wMag * subDt);
          q.premultiply(this._tmpQ1).normalize();
        }

        // Exact 3x3 rotation matrix R(q)
        const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
        const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
        const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
        const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

        // Find lowest STL hull vertex
        let minZ = Infinity;
        for (let k = 0; k < nPts; k += 3) {
          const wz = d.comZ + r20 * pts[k] + r21 * pts[k + 1] + r22 * pts[k + 2];
          if (wz < minZ) minZ = wz;
        }

        if (minZ < FLOOR_Z + 0.001) {
          // Exact positional projection out of floor (zero penetration)
          if (minZ < FLOOR_Z) {
            d.comZ += FLOOR_Z - minZ;
          }

          // Collect all hull vertices currently touching the floor (within 6 mm of floor)
          const contactTol = FLOOR_Z + 0.006;
          // Run 2 passive sequential-impulse passes over all floor-contacting hull vertices
          // (naturally tips overhanging corners flat & balances multi-point flat faces with ZERO energy injection!)
          let nContacts = 0;
          let minRx = Infinity, maxRx = -Infinity, minRy = Infinity, maxRy = -Infinity;
          for (let pass = 0; pass < 2; pass++) {
            for (let k = 0; k < nPts; k += 3) {
              const px = pts[k], py = pts[k + 1], pz = pts[k + 2];
              const rz = r20 * px + r21 * py + r22 * pz;
              if (d.comZ + rz > contactTol) continue;

              const rx = r00 * px + r01 * py + r02 * pz;
              const ry = r10 * px + r11 * py + r12 * pz;
              if (pass === 0) {
                nContacts += 1;
                if (rx < minRx) minRx = rx;
                if (rx > maxRx) maxRx = rx;
                if (ry < minRy) minRy = ry;
                if (ry > maxRy) maxRy = ry;
              }

              // Contact vertical velocity vn = vz + (w x r)_z
              const vn = d.vz + (d.wx * ry - d.wy * rx);
              if (vn < 0) {
                // Only apply elastic bounce on genuine fast impacts; slow contacts are strictly inelastic (e=0)
                const e = (pass === 0 && vn < -0.75 && d.vz < -0.45) ? d.restitution : 0.0;
                const denomN = 1.0 + (rx * rx + ry * ry) * invI;
                const jn = (-(1.0 + e) * vn) / denomN;
                d.vz += jn;
                d.wx += ry * jn * invI;
                d.wy -= rx * jn * invI;

                // Passive Coulomb sliding friction at this exact floor contact point
                const vcx = d.vx + (d.wy * rz - d.wz * ry);
                const vcy = d.vy + (d.wz * rx - d.wx * rz);
                const vt = Math.hypot(vcx, vcy);
                if (vt > 1e-4) {
                  const tx = vcx / vt;
                  const ty = vcy / vt;
                  const crx = -rz * ty;
                  const cry = rz * tx;
                  const crz = rx * ty - ry * tx;
                  const denomT = 1.0 + (crx * crx + cry * cry + crz * crz) * invI;
                  const jt = Math.min(MU * jn, vt / denomT);
                  const fx = -tx * jt;
                  const fy = -ty * jt;
                  d.vx += fx;
                  d.vy += fy;
                  d.wx += (-rz * fy) * invI;
                  d.wy += (rz * fx) * invI;
                  d.wz += (rx * fy - ry * fx) * invI;
                }
              }
            }
          }

          // Rolling & sliding energy dissipation on concrete floor
          d.vx *= linDampContact;
          d.vy *= linDampContact;
          d.wx *= angDampContact;
          d.wy *= angDampContact;
          d.wz *= angDampContact;

          // Clean physical sleep lock once part has settled flat & low-energy (zero jitter/dancing!)
          const linSpd = Math.hypot(d.vx, d.vy, d.vz);
          const angSpd = Math.hypot(d.wx, d.wy, d.wz);
          const stableBase = nContacts >= 2 && minRx <= 0.015 && maxRx >= -0.015 && minRy <= 0.015 && maxRy >= -0.015;
          if (linSpd < 0.14 && angSpd < 0.55 && (stableBase || (linSpd < 0.06 && angSpd < 0.25))) {
            d.sleepTimer += subDt;
            if (d.sleepTimer >= 0.12) {
              d.vx = d.vy = d.vz = 0;
              d.wx = d.wy = d.wz = 0;
              d.asleep = true;
            }
          } else {
            d.sleepTimer = Math.max(0, d.sleepTimer - subDt * 0.5);
          }
        } else {
          d.sleepTimer = 0;
        }
      }

      // Final exact safety clamp + reconstruct Three.js body origin from world COM and quaternion
      const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
      const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
      const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
      const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

      let finalMinZ = Infinity;
      for (let k = 0; k < nPts; k += 3) {
        const wz = d.comZ + r20 * pts[k] + r21 * pts[k + 1] + r22 * pts[k + 2];
        if (wz < finalMinZ) finalMinZ = wz;
      }
      if (finalMinZ < FLOOR_Z) {
        d.comZ += FLOOR_Z - finalMinZ;
      }

      const [cx, cy, cz] = d.hull.com;
      d.grp.position.set(
        d.comX - (r00 * cx + r01 * cy + r02 * cz),
        d.comY - (r10 * cx + r11 * cy + r12 * cz),
        d.comZ - (r20 * cx + r21 * cy + r22 * cz)
      );
    }
  }

  buildFromManifest(sceneManifest, stlBuffersMap, robotLods = null) {
    this.nbody = sceneManifest.nbody;
    this.bodyGroups = new Array(this.nbody);
    this.robotBodyIds = [];
    this._robotBodySet.clear();
    this._bodyHull.clear();
    this._bodySizeClass.clear();
    this.ballBodyIds = [];

    for (const b of sceneManifest.bodies) {
      const gStudio = new THREE.Group();
      gStudio.name = b.name;
      this.scene.add(gStudio);
      this.bodyGroups[b.id] = gStudio;

      if (b.name === 'pelvis') this.pelvisBodyId = b.id;
      if (b.name === 'head_link') this.headBodyId = b.id;
      if (b.name === 'left_ankle_roll_link') this.leftFootBodyId = b.id;
      if (b.name === 'right_ankle_roll_link') this.rightFootBodyId = b.id;
      if (b.name.startsWith('ball_')) this.ballBodyIds.push(b.id);
      if (b.name === 'med_ball') this.medBallBodyId = b.id;
      if (b.id >= 1 && b.name !== 'world' && !b.name.startsWith('ball_') && b.name !== 'med_ball') {
        this.robotBodyIds.push(b.id);
        this._robotBodySet.add(b.id);
        const cls =
          b.name === 'pelvis' || b.name.includes('torso') || b.name.includes('waist')
            ? 'heavy'
            : b.name.includes('hand') || b.name.includes('wrist') || b.name.includes('ankle') || b.name.includes('head')
              ? 'light'
              : 'med';
        this._bodySizeClass.set(b.id, cls);
      }
    }

    if (this.headBodyId >= 0) {
      this.bodyGroups[this.headBodyId].add(buildStereoCameraRigMesh());
    }

    // Build combined indexed Render + Shadow-Proxy BufferGeometries from offline QEM LOD bundle!
    // (Cuts robot vertex submissions by ~90% in color pass & ~97% in shadow pass, zero startup smoothing!)
    const geomCache = new Map();
    const shadowRangeByMesh = new Map();
    const lodMeshes = robotLods && robotLods.manifest && robotLods.manifest.meshes ? robotLods.manifest.meshes : null;
    const lodBuf = robotLods && robotLods.buffer ? robotLods.buffer : null;
    let stlLoader = null;

    for (const [fname, u8] of stlBuffersMap.entries()) {
      const entry = lodMeshes && lodBuf ? lodMeshes[fname] : null;
      if (entry && entry.renderVertCount > 0 && entry.renderIdxCount > 0) {
        const rv = entry.renderVertCount;
        const ri = entry.renderIdxCount;
        const sv = entry.shadowVertCount || 0;
        const si = entry.shadowIdxCount || 0;
        const totalV = rv + sv;

        const rPos = new Float32Array(lodBuf, entry.renderPosOff, rv * 3);
        const rNorm = new Float32Array(lodBuf, entry.renderNormOff, rv * 3);
        const rIdx = new Uint16Array(lodBuf, entry.renderIdxOff, ri);

        const posAll = new Float32Array(totalV * 3);
        const normAll = new Float32Array(totalV * 3);
        posAll.set(rPos, 0);
        normAll.set(rNorm, 0);

        const idxAll = totalV > 65535 ? new Uint32Array(ri + si) : new Uint16Array(ri + si);
        idxAll.set(rIdx, 0);

        if (sv > 0 && si > 0) {
          const sPos = new Float32Array(lodBuf, entry.shadowPosOff, sv * 3);
          const sIdx = new Uint16Array(lodBuf, entry.shadowIdxOff, si);
          posAll.set(sPos, rv * 3);
          for (let k = 0; k < sv; k++) {
            normAll[(rv + k) * 3 + 2] = 1.0; // dummy unit normal for shadow-only vertices
          }
          for (let k = 0; k < si; k++) {
            idxAll[ri + k] = sIdx[k] + rv;
          }
          shadowRangeByMesh.set(fname, { renderCount: ri, shadowStart: ri, shadowCount: si });
        }

        const geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(posAll, 3));
        geo.setAttribute('normal', new THREE.BufferAttribute(normAll, 3));
        geo.setIndex(new THREE.BufferAttribute(idxAll, 1));
        geo.setDrawRange(0, ri);
        geo.computeBoundingBox();
        geo.computeBoundingSphere();
        geomCache.set(fname, geo);
      } else {
        if (!stlLoader) stlLoader = new STLLoader();
        const ab = u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
        const geo = stlLoader.parse(ab);
        if (HERO_SMOOTH_MESHES.has(fname)) {
          smoothCreaseNormals(geo, 42);
        }
        geomCache.set(fname, geo);
      }
    }

    const robotPalette = createRobotMaterialPalette(this._isCoarseMobile);
    const floorTex = buildConcreteFloorTextures(this._isCoarseMobile);
    const floorMat = new THREE.MeshStandardMaterial({
      map: floorTex.map,
      roughnessMap: floorTex.roughnessMap,
      normalMap: floorTex.normalMap,
      normalScale: new THREE.Vector2(0.52, 0.52),
      roughness: 1.0,
      metalness: 0.07,
      envMapIntensity: 0.92,
      vertexColors: true, // baked perimeter baseboard Ambient Occlusion!
    });

    for (const g of sceneManifest.geoms) {
      // CrossFit Wall Ball XPBD soft-body replaces the legacy rigid purple sphere & white stripe!
      if (g.name === 'med_ball_geom' || g.name === 'med_ball_stripe') continue;
      let geo = null;
      if (g.type === 'mesh') {
        geo = geomCache.get(g.meshFile) || null;
      } else if (g.type === 'plane') {
        geo = buildFloorGeometryWithAO();
      } else if (g.type === 'sphere') {
        geo = new THREE.SphereGeometry(g.size[0], 24, 18);
      } else if (g.type === 'cylinder') {
        geo = new THREE.CylinderGeometry(g.size[0], g.size[0], g.size[1] * 2, 24);
        geo.rotateX(Math.PI / 2);
      } else if (g.type === 'capsule') {
        geo = new THREE.CapsuleGeometry(g.size[0], g.size[1] * 2, 10, 16);
        geo.rotateX(Math.PI / 2);
      } else if (g.type === 'box') {
        geo = new THREE.BoxGeometry(g.size[0] * 2, g.size[1] * 2, g.size[2] * 2);
      }
      if (!geo) continue;

      let mat;
      if (g.name === 'floor') {
        mat = floorMat;
      } else if (g.name.startsWith('ball_')) {
        const mIdx = parseInt(g.name.slice(5), 10);
        mat = buildJugglingBallMaterial(g.rgba, Number.isFinite(mIdx) ? mIdx : 0);
      } else {
        mat = pickRobotMaterial(g, robotPalette);
      }

      const mStudio = new THREE.Mesh(geo, mat);
      mStudio.position.set(g.pos[0], g.pos[1], g.pos[2]);
      mStudio.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      if (g.type === 'plane') {
        mStudio.receiveShadow = true;
      } else {
        mStudio.castShadow = true;
        mStudio.receiveShadow = true;
        // Switch draw range to ultra-compact Shadow Proxy LOD (~16k tris total!) during key-light shadow pass
        const sRange = g.meshFile ? shadowRangeByMesh.get(g.meshFile) : null;
        if (sRange) {
          mStudio.onBeforeShadow = (_r, _o, _c, _sc, geom) => {
            geom.setDrawRange(sRange.shadowStart, sRange.shadowCount);
          };
          mStudio.onAfterShadow = (_r, _o, _c, _sc, geom) => {
            geom.setDrawRange(0, sRange.renderCount);
          };
        }
      }
      this.bodyGroups[g.bodyId].add(mStudio);
    }

    // Compute exact STL support-vertex hull & local COM for every robot part so nothing EVER clips through z=0!
    const hullDirs = [];
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          if (dx === 0 && dy === 0 && dz === 0) continue;
          const inv = 1.0 / Math.hypot(dx, dy, dz);
          hullDirs.push([dx * inv, dy * inv, dz * inv]);
        }
      }
    }
    const tmpBox = new THREE.Box3();
    const tmpCenter = new THREE.Vector3();
    const tmpSize = new THREE.Vector3();
    const tmpV = new THREE.Vector3();

    for (const bi of this.robotBodyIds) {
      const grp = this.bodyGroups[bi];
      if (!grp || grp.children.length === 0) continue;
      grp.position.set(0, 0, 0);
      grp.quaternion.identity();
      grp.updateMatrixWorld(true);

      tmpBox.setFromObject(grp);
      if (tmpBox.isEmpty()) continue;
      tmpBox.getCenter(tmpCenter);
      tmpBox.getSize(tmpSize);
      const cx = tmpCenter.x, cy = tmpCenter.y, cz = tmpCenter.z;

      const bestDot = new Float32Array(hullDirs.length).fill(-Infinity);
      const bestX = new Float32Array(hullDirs.length);
      const bestY = new Float32Array(hullDirs.length);
      const bestZ = new Float32Array(hullDirs.length);
      let foundVerts = false;

      for (const child of grp.children) {
        if (!child.isMesh || !child.geometry || !child.geometry.attributes.position) continue;
        child.updateMatrix();
        const posAttr = child.geometry.attributes.position;
        const count = posAttr.count;
        const step = count > 2400 ? Math.floor(count / 1200) : 1;
        for (let vi = 0; vi < count; vi += step) {
          tmpV.fromBufferAttribute(posAttr, vi).applyMatrix4(child.matrix);
          const rx = tmpV.x - cx;
          const ry = tmpV.y - cy;
          const rz = tmpV.z - cz;
          foundVerts = true;
          for (let di = 0; di < hullDirs.length; di++) {
            const dir = hullDirs[di];
            const dot = rx * dir[0] + ry * dir[1] + rz * dir[2];
            if (dot > bestDot[di]) {
              bestDot[di] = dot;
              bestX[di] = rx;
              bestY[di] = ry;
              bestZ[di] = rz;
            }
          }
        }
      }

      const uniquePts = [];
      if (foundVerts) {
        for (let di = 0; di < hullDirs.length; di++) {
          const px = bestX[di], py = bestY[di], pz = bestZ[di];
          let dup = false;
          for (let j = 0; j < uniquePts.length; j += 3) {
            if (Math.hypot(px - uniquePts[j], py - uniquePts[j + 1], pz - uniquePts[j + 2]) < 0.004) {
              dup = true;
              break;
            }
          }
          if (!dup) uniquePts.push(px, py, pz);
        }
      } else {
        // Fallback to 8 exact AABB corners relative to COM
        const hx = tmpSize.x * 0.5, hy = tmpSize.y * 0.5, hz = tmpSize.z * 0.5;
        for (const sx of [-hx, hx]) {
          for (const sy of [-hy, hy]) {
            for (const sz of [-hz, hz]) uniquePts.push(sx, sy, sz);
          }
        }
      }

      // Realistic radius-of-gyration^2 for rotational bounce & flat tipping physics
      const inertia = clamp((tmpSize.x * tmpSize.x + tmpSize.y * tmpSize.y + tmpSize.z * tmpSize.z) / 14.0, 0.0008, 0.045);
      this._bodyHull.set(bi, {
        com: [cx, cy, cz],
        pts: new Float32Array(uniquePts),
        inertia,
      });
    }

    this.ballTrails = this.ballBodyIds.map((_, idx) =>
      this._createTrail(TRAIL_LEN, BALL_TRAIL_COLORS[idx % BALL_TRAIL_COLORS.length], 0.42, 0.0052)
    );
    this.medTrail = this._createTrail(MED_TRAIL_LEN, 0xd18a5c, 0.30, 0.011);

    // Hybrid MuJoCo + XPBD CrossFit Wall Ball (charcoal & terracotta stitched vinyl, 24 cm dia)
    if (this.medBallSoft) {
      this.scene.remove(this.medBallSoft.mesh);
    }
    const medSubdiv = this._isCoarseMobile ? 8 : 10;
    this.medBallSoft = new XPBDBeanbagMedball(0.12, 'wallball_rust', medSubdiv);
    this.medBallSoft.squishiness = 0.82;
    this.medBallSoft.slumpAmount = 0.72;
    this.medBallSoft.memory = 0.76;
    this.medBallSoft.bounciness = 0.05;
    this.medBallSoft.seamScale = 0.70;
    this.medBallSoft.lumpScale = 0.70 * 0.85;
    this.medBallSoft.rebuildRestShape();
    this.medBallSoft.mesh.visible = false;
    this.medBallSoft.mesh.frustumCulled = false;
    this.scene.add(this.medBallSoft.mesh);
    this._medMassRendered = 1.0;
    this._medWasActive = false;
    this._medXpbdAccum = 0.0;

    // Index live Unitree G1 limb capsules so the stitched leather skin wraps around moving knees, shins, torso & arms!
    const bidByName = new Map();
    for (const b of sceneManifest.bodies) bidByName.set(b.name, b.id);
    const segDefs = [
      ['pelvis', 'torso_link', 0.125, true],
      ['left_hip_roll_link', 'left_knee_link', 0.068, false],
      ['left_knee_link', 'left_ankle_pitch_link', 0.055, false],
      ['right_hip_roll_link', 'right_knee_link', 0.068, false],
      ['right_knee_link', 'right_ankle_pitch_link', 0.055, false],
      ['left_elbow_link', 'left_wrist_yaw_link', 0.042, false],
      ['right_elbow_link', 'right_wrist_yaw_link', 0.042, false],
      ['head_link', 'head_link', 0.095, false],
    ];
    this._medCapsuleSpecs = [];
    this._medCapsules = [];
    for (const [na, nb, r, extendTorso] of segDefs) {
      const a = bidByName.get(na);
      const b = bidByName.get(nb);
      if (a !== undefined && b !== undefined) {
        this._medCapsuleSpecs.push({ a, b, r, extendTorso });
        this._medCapsules.push({ ax: 0, ay: 0, az: 0, bx: 0, by: 0, bz: 0, r });
      }
    }

    // Pre-compile all WebGL shaders (medball, sparks, arcs, dust, contact AO) ONCE during boot
    // so the first medball launch / first impact NEVER triggers a ~180 ms Metal PSO compile hitch!
    this.prewarmShaders();
  }

  prewarmShaders() {
    const saved = [];
    const showTmp = (obj) => {
      if (!obj) return;
      saved.push([obj, obj.visible]);
      obj.visible = true;
    };
    showTmp(this.medBallSoft && this.medBallSoft.mesh);
    showTmp(this._aoPelvis);
    showTmp(this._aoLeftFoot);
    showTmp(this._aoRightFoot);
    showTmp(this._aoMedBall);
    if (this._aoBalls && this._aoBalls[0]) showTmp(this._aoBalls[0]);
    if (this._arcFlares && this._arcFlares[0]) showTmp(this._arcFlares[0].sprite);
    if (this._dustPuffs && this._dustPuffs[0]) showTmp(this._dustPuffs[0].sprite);
    const prevSparkCnt = this._sparkMesh ? this._sparkMesh.geometry.drawRange.count : 0;
    const prevArcCnt = this._arcMesh ? this._arcMesh.geometry.drawRange.count : 0;
    if (this._sparkMesh) this._sparkMesh.geometry.setDrawRange(0, 6);
    if (this._arcMesh) this._arcMesh.geometry.setDrawRange(0, 6);
    try {
      this.renderer.compile(this.scene, this.camera);
    } catch (_) {}
    if (this._sparkMesh) this._sparkMesh.geometry.setDrawRange(0, prevSparkCnt);
    if (this._arcMesh) this._arcMesh.geometry.setDrawRange(0, prevArcCnt);
    for (const [obj, vis] of saved) obj.visible = vis;
  }

  setMedBallMass(massKg) {
    if (!this.medBallSoft) return;
    const m = Math.max(0.2, Math.round((Number(massKg) || 1.0) * 5) / 5);
    if (Math.abs(m - this._medMassRendered) < 0.05) return;
    this._medMassRendered = m;
    this.medBallSoft.setSkin('wallball_rust', m, false, false);
  }

  _updateMedBallSoft(prevXpos, currXpos, dt, fxSpeed) {
    if (!this.medBallSoft || this.medBallBodyId < 0) return;
    const grp = this.bodyGroups[this.medBallBodyId];
    if (!grp) return;

    const px = grp.position.x, py = grp.position.y, pz = grp.position.z;
    if (Math.abs(px) >= 10.0 || Math.abs(py) >= 10.0) {
      this.medBallSoft.mesh.visible = false;
      this._medWasActive = false;
      this._medXpbdAccum = 0.0;
      return;
    }

    const q = grp.quaternion;
    const corePos = [px, py, pz];
    const coreQuatWxyz = [q.w, q.x, q.y, q.z];
    const po = this.medBallBodyId * 3;
    const estVel = [
      (currXpos[po] - prevXpos[po]) * 50.0,
      (currXpos[po + 1] - prevXpos[po + 1]) * 50.0,
      (currXpos[po + 2] - prevXpos[po + 2]) * 50.0,
    ];

    const jumpDist = Math.hypot(
      px - this._medLastCorePos[0],
      py - this._medLastCorePos[1],
      pz - this._medLastCorePos[2]
    );

    if (!this._medWasActive || jumpDist > 0.55) {
      this.medBallSoft.resetAt(corePos, estVel, [0, 0, 0], coreQuatWxyz);
      this.medBallSoft.mesh.visible = true;
      this._medLastCorePos[0] = px;
      this._medLastCorePos[1] = py;
      this._medLastCorePos[2] = pz;
      this._medWasActive = true;
      this._medXpbdAccum = 0.0;
      return;
    }

    this.medBallSoft.mesh.visible = true;
    if (fxSpeed <= 0) return;

    // Frame-rate & slow-mo invariant fixed 60 Hz XPBD skin coupled to MuJoCo's dead-blow core!
    const FIXED_DT = 1.0 / 60.0;
    this._medXpbdAccum += dt * fxSpeed;
    if (this._medXpbdAccum >= FIXED_DT) {
      let caps = [];
      if (!this._exploded) {
        caps = this._medCapsules;
        for (let i = 0; i < this._medCapsuleSpecs.length; i++) {
          const sp = this._medCapsuleSpecs[i];
          const ga = this.bodyGroups[sp.a];
          const gb = this.bodyGroups[sp.b];
          const c = caps[i];
          c.ax = ga.position.x; c.ay = ga.position.y; c.az = ga.position.z;
          if (sp.extendTorso) {
            this._medUpVec.set(0, 0, 0.30).applyQuaternion(gb.quaternion);
            c.bx = gb.position.x + this._medUpVec.x;
            c.by = gb.position.y + this._medUpVec.y;
            c.bz = gb.position.z + this._medUpVec.z;
          } else {
            c.bx = gb.position.x; c.by = gb.position.y; c.bz = gb.position.z;
          }
        }
      }

      const hybridCore = { pos: corePos, quatWxyz: coreQuatWxyz, vel: estVel };
      let steps = 0;
      while (this._medXpbdAccum >= FIXED_DT && steps < 2) {
        this.medBallSoft.step(FIXED_DT, caps, hybridCore);
        this._medXpbdAccum -= FIXED_DT;
        steps += 1;
      }
      if (this._medXpbdAccum > FIXED_DT) this._medXpbdAccum = FIXED_DT;
      this._medLastCorePos[0] = px;
      this._medLastCorePos[1] = py;
      this._medLastCorePos[2] = pz;
    } else {
      // Smooth 120 FPS / slow-mo sub-step translation between 60 Hz XPBD deformation ticks
      this.medBallSoft.mesh.position.set(
        px - this._medLastCorePos[0],
        py - this._medLastCorePos[1],
        pz - this._medLastCorePos[2]
      );
    }
  }

  updateTrailsFromXpos(xpos) {
    for (let i = 0; i < this.ballBodyIds.length; i++) {
      const bi = this.ballBodyIds[i];
      this._pushTrailPoint(this.ballTrails[i], xpos[3 * bi], xpos[3 * bi + 1], xpos[3 * bi + 2], 0.45);
    }
    if (this.medBallBodyId >= 0 && this.medTrail) {
      const mx = xpos[3 * this.medBallBodyId];
      const my = xpos[3 * this.medBallBodyId + 1];
      const mz = xpos[3 * this.medBallBodyId + 2];
      if (Math.abs(mx) < 10 && Math.abs(my) < 10) {
        this._pushTrailPoint(this.medTrail, mx, my, mz, 0.8);
      } else if (this.medTrail.pts.length > 0) {
        this.medTrail.pts.length = 0;
        this.medTrail.line.geometry.setDrawRange(0, 0);
      }
    }
  }

  renderStudio(prevXpos, currXpos, prevXquat, currXquat, alpha, fxSpeed = 1.0) {
    const now = performance.now();
    const rawDtMs = now - this._lastRenderMs;
    const dt = Math.min(Math.max(rawDtMs / 1000, 0.001), 0.05);
    this._lastRenderMs = now;

    // Gentle adaptive DPR controller (outlier-clamped so a single tab-switch/GC pause never resizes!)
    if (!this._dprLocked && rawDtMs > 1 && rawDtMs < 120) {
      const clampedMs = Math.min(rawDtMs, 36.0);
      this._frameMsEma = 0.94 * this._frameMsEma + 0.06 * clampedMs;
      this._dprAdjustCooldown -= dt;
      if (this._dprAdjustCooldown <= 0) {
        if (this._frameMsEma > 19.5 && this._curDpr > this._minDpr + 0.01) {
          this._curDpr = Math.max(this._minDpr, Math.round((this._curDpr - 0.125) * 8) / 8);
          this.renderer.setPixelRatio(this._curDpr);
          this._dprAdjustCooldown = 2.0;
        } else if (this._frameMsEma < 11.5 && this._curDpr < this._maxDpr - 0.01) {
          this._curDpr = Math.min(this._maxDpr, Math.round((this._curDpr + 0.125) * 8) / 8);
          this.renderer.setPixelRatio(this._curDpr);
          this._dprAdjustCooldown = 4.0;
        }
      }
    }

    for (let bi = 0; bi < this.nbody; bi++) {
      // Once blown apart, severed robot parts follow independent ballistic debris physics!
      if (this._exploded && this._robotBodySet.has(bi)) continue;
      const grp = this.bodyGroups[bi];
      if (!grp) continue;
      const po = bi * 3, qo = bi * 4;
      this._tmpV1.set(prevXpos[po], prevXpos[po + 1], prevXpos[po + 2]);
      this._tmpV2.set(currXpos[po], currXpos[po + 1], currXpos[po + 2]);
      grp.position.lerpVectors(this._tmpV1, this._tmpV2, alpha);

      this._tmpQ1.set(prevXquat[qo + 1], prevXquat[qo + 2], prevXquat[qo + 3], prevXquat[qo]);
      this._tmpQ2.set(currXquat[qo + 1], currXquat[qo + 2], currXquat[qo + 3], currXquat[qo]);
      grp.quaternion.slerpQuaternions(this._tmpQ1, this._tmpQ2, alpha);
    }

    // Smoothly track robot pelvis center while intact (freeze anchor at blast site once exploded!)
    if (!this._exploded && this.followPelvis && this.bodyGroups[this.pelvisBodyId]) {
      const px = this.bodyGroups[this.pelvisBodyId].position.x + 0.08;
      const py = this.bodyGroups[this.pelvisBodyId].position.y;
      const followK = 1.0 - Math.exp(-10.0 * dt);
      this.centerX += (px - this.centerX) * followK;
      this.centerY += (py - this.centerY) * followK;
    }

    // Crisp, responsive exponential smoothing for orbit drag, strafe & preset transitions
    const orbitK = 1.0 - Math.exp(-22.0 * dt);
    this.camYaw += (this.tgtYaw - this.camYaw) * orbitK;
    this.camPitch += (this.tgtPitch - this.camPitch) * orbitK;
    this.camDist += (this.tgtDist - this.camDist) * orbitK;
    this.camTargetZ += (this.tgtZ - this.camTargetZ) * orbitK;
    this.panX += (this.tgtPanX - this.panX) * orbitK;
    this.panY += (this.tgtPanY - this.panY) * orbitK;
    this.panZ += (this.tgtPanZ - this.panZ) * orbitK;

    if (fxSpeed > 0) {
      this._updateExplosion(dt * fxSpeed);
    }
    this._updateMedBallSoft(prevXpos, currXpos, dt, fxSpeed);
    this._applyCameraPose();

    // Keep tight texel-snapped 3/4 cross-key shadow frustum locked onto the juggling robot (zero shadow swimming!)
    if (this._keyLight && this._keyTarget) {
      const snap = 0.02;
      const sx = Math.round(this.centerX / snap) * snap;
      const sy = Math.round(this.centerY / snap) * snap;
      this._keyTarget.position.set(sx, sy, 0.85);
      this._keyLight.position.set(sx + 2.9, sy + 2.8, 5.4);
    }
    this._updateContactShadows();

    // Update silky camera-facing tapered motion ribbons
    const cx = this.camera.position.x;
    const cy = this.camera.position.y;
    const cz = this.camera.position.z;
    for (let i = 0; i < this.ballTrails.length; i++) {
      this._updateRibbonTrail(this.ballTrails[i], cx, cy, cz);
    }
    if (this.medTrail) {
      this._updateRibbonTrail(this.medTrail, cx, cy, cz);
    }

    if (fxSpeed > 0) {
      this._updateSparks(dt * fxSpeed);
      this._updateAtmosphereAndDust(dt * fxSpeed);
    }
    if (this._telemetryDisplay) {
      this._telemetryDisplay.renderIfDue(now);
    }
    this.renderer.render(this.scene, this.camera);
  }

  resetPelvisAnchor(xpos) {
    this.centerX = xpos[3 * this.pelvisBodyId] + 0.08;
    this.centerY = xpos[3 * this.pelvisBodyId + 1];
    this.panX = 0.0;
    this.panY = 0.0;
    this.panZ = 0.0;
    this.tgtPanX = 0.0;
    this.tgtPanY = 0.0;
    this.tgtPanZ = 0.0;
    this._applyCameraPose();
  }

  setCameraPreset(preset) {
    const presets = {
      default: { yaw: -0.56, pitch: 0.11, dist: 2.82, z: 0.94 },
      front:   { yaw:  0.00, pitch: 0.08, dist: 2.60, z: 0.98 },
      side:    { yaw: -1.57, pitch: 0.08, dist: 2.55, z: 0.98 },
      hands:   { yaw: -0.48, pitch: 0.12, dist: 1.32, z: 1.04 },
      top:     { yaw: -0.25, pitch: 1.34, dist: 2.85, z: 1.05 },
    };
    const cfg = presets[preset] || presets.default;
    // Take shortest angular path to preset yaw and smoothly re-center on juggler
    let dYaw = ((cfg.yaw - this.camYaw + Math.PI) % (2 * Math.PI)) - Math.PI;
    if (dYaw < -Math.PI) dYaw += 2 * Math.PI;
    this.tgtYaw = this.camYaw + dYaw;
    this.tgtPitch = cfg.pitch;
    this.tgtDist = cfg.dist;
    this.tgtZ = cfg.z;
    this.tgtPanX = 0.0;
    this.tgtPanY = 0.0;
    this.tgtPanZ = 0.0;
  }
}
