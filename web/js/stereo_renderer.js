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

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const BALL_TRAIL_COLORS = [0xef4444, 0xfacc15, 0x3b82f6, 0x22c55e, 0xec4899];
const TRAIL_LEN = 26;
const MED_TRAIL_LEN = 18;

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function buildStudioFloorTexture() {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');

  ctx.fillStyle = '#182234';
  ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = '#1d293e';
  ctx.fillRect(0, 0, size / 2, size / 2);
  ctx.fillRect(size / 2, size / 2, size / 2, size / 2);

  ctx.strokeStyle = 'rgba(56, 189, 248, 0.11)';
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, size - 2, size - 2);
  ctx.beginPath();
  ctx.moveTo(size / 2, 0); ctx.lineTo(size / 2, size);
  ctx.moveTo(0, size / 2); ctx.lineTo(size, size / 2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(22, 22);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function makeStudioMaterial(g) {
  const [r, gr, b, a] = g.rgba;
  const col = new THREE.Color(r, gr, b);

  if (g.name === 'floor') {
    return new THREE.MeshStandardMaterial({
      map: buildStudioFloorTexture(),
      roughness: 0.78,
      metalness: 0.08,
    });
  }
  if (g.name.startsWith('ball_')) {
    return new THREE.MeshStandardMaterial({
      color: col,
      emissive: col.clone().multiplyScalar(0.14),
      roughness: 0.26,
      metalness: 0.08,
    });
  }
  if (g.name === 'med_ball_geom') {
    return new THREE.MeshStandardMaterial({
      color: new THREE.Color(0x8b2cf5),
      emissive: new THREE.Color(0x3b0764),
      emissiveIntensity: 0.32,
      roughness: 0.38,
      metalness: 0.14,
    });
  }
  if (g.name === 'med_ball_stripe') {
    return new THREE.MeshStandardMaterial({
      color: 0xf8fafc,
      emissive: 0x334155,
      emissiveIntensity: 0.2,
      roughness: 0.32,
      metalness: 0.05,
    });
  }
  const isDark = r < 0.35 && gr < 0.35 && b < 0.35;
  return new THREE.MeshStandardMaterial({
    color: isDark ? new THREE.Color(0x1f2733) : new THREE.Color(0xb8c2d1),
    roughness: isDark ? 0.56 : 0.34,
    metalness: isDark ? 0.24 : 0.50,
    transparent: a < 0.99,
    opacity: a,
  });
}

export class JugglingStudioRenderer {
  constructor(containerEl) {
    this.containerEl = containerEl;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1220);
    this.scene.fog = new THREE.FogExp2(0x0b1220, 0.042);

    this.camera = new THREE.PerspectiveCamera(44, window.innerWidth / window.innerHeight, 0.04, 60);
    this.camera.up.set(0, 0, 1);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    this.containerEl.appendChild(this.renderer.domElement);

    // Direct spherical orbit state strictly centered around the juggler (+ Shift-drag strafe offset)
    this.camYaw = -0.46;
    this.camPitch = 0.14;
    this.camDist = 2.75;
    this.camTargetZ = 1.14;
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

    // Studio 3-point lighting
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95);
    hemi.position.set(0, 0, 8);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.15);
    keyLight.position.set(3.2, -2.4, 5.4);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 16;
    const d = 3.8;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0005;
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.75);
    fillLight.position.set(-2.6, 2.8, 2.6);
    this.scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xc084fc, 0.55);
    rimLight.position.set(-2.5, -1.5, 2.8);
    this.scene.add(rimLight);

    // Concentric distance rings on studio floor
    for (const r of [0.5, 1.0, 1.5, 2.0, 3.0]) {
      const ringGeo = new THREE.RingGeometry(r - 0.006, r + 0.006, 72);
      const ringMat = new THREE.MeshBasicMaterial({
        color: r === 1.0 ? 0x22d3ee : 0x38bdf8,
        transparent: true,
        opacity: r === 1.0 ? 0.28 : 0.13,
        side: THREE.DoubleSide,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.position.z = 0.002;
      this.scene.add(ring);
    }

    // 3D Onboard Stereo Tracker Overlay
    this.trackerGroup = new THREE.Group();
    this.trackerGroup.visible = false;
    this.trackerSpheres = [];
    const trGeo = new THREE.SphereGeometry(0.044, 16, 12);
    for (let i = 0; i < 5; i++) {
      const mat = new THREE.MeshBasicMaterial({
        color: BALL_TRAIL_COLORS[i],
        wireframe: true,
        transparent: true,
        opacity: 0.92,
      });
      const m = new THREE.Mesh(trGeo, mat);
      this.trackerGroup.add(m);
      this.trackerSpheres.push(m);
    }
    this.scene.add(this.trackerGroup);

    this.trailGroup = new THREE.Group();
    this.scene.add(this.trailGroup);

    this.nbody = 0;
    this.bodyGroups = [];
    this.pelvisBodyId = 1;
    this.headBodyId = -1;
    this.ballBodyIds = [];
    this.medBallBodyId = -1;
    this.eyeLedMats = [];
    this.ballTrails = [];
    this.medTrail = null;

    this._tmpV1 = new THREE.Vector3();
    this._tmpV2 = new THREE.Vector3();
    this._tmpQ1 = new THREE.Quaternion();
    this._tmpQ2 = new THREE.Quaternion();

    this._applyCameraPose();

    window.addEventListener('resize', () => {
      this.camera.aspect = window.innerWidth / window.innerHeight;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(window.innerWidth, window.innerHeight);
    });
  }

  _bindCameraInput(canvas) {
    const activePointers = new Map();
    let prevPinchDist = null;

    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      canvas.classList.add('grabbing');
      prevPinchDist = null;
    });

    canvas.addEventListener('pointermove', (e) => {
      if (!activePointers.has(e.pointerId)) return;
      const prev = activePointers.get(e.pointerId);
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activePointers.size === 1) {
        if (e.shiftKey || e.buttons === 2 || e.buttons === 4) {
          // Shift-drag (or right/middle-drag): strafe camera in exact screen right/up plane
          const sy = Math.sin(this.camYaw), cy = Math.cos(this.camYaw);
          const sp = Math.sin(this.camPitch), cp = Math.cos(this.camPitch);
          const rx = -sy, ry = cy;
          const ux = -sp * cy, uy = -sp * sy, uz = cp;
          const scale = this.camDist * 0.00145;
          this.tgtPanX = clamp(this.tgtPanX + (-rx * dx + ux * dy) * scale, -4.5, 4.5);
          this.tgtPanY = clamp(this.tgtPanY + (-ry * dx + uy * dy) * scale, -4.5, 4.5);
          this.tgtPanZ = clamp(this.tgtPanZ + (uz * dy) * scale, -0.95, 2.0);
        } else {
          // Plain drag: direct 1:1 rotation around the juggler!
          this.tgtYaw -= dx * 0.0072;
          this.tgtPitch = clamp(this.tgtPitch + dy * 0.0062, -0.10, 1.38);
        }
      } else if (activePointers.size === 2) {
        // Two-finger pinch to zoom
        const pts = [...activePointers.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (prevPinchDist !== null && dist > 1) {
          this.tgtDist = clamp(this.tgtDist * (prevPinchDist / dist), 0.75, 9.0);
        }
        prevPinchDist = dist;
      }
    });

    const endPointer = (e) => {
      activePointers.delete(e.pointerId);
      if (activePointers.size < 2) prevPinchDist = null;
      if (activePointers.size === 0) canvas.classList.remove('grabbing');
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
    const tx = this.centerX + this.panX;
    const ty = this.centerY + this.panY;
    const tz = Math.max(0.15, this.camTargetZ + this.panZ);
    const x = tx + this.camDist * cp * Math.cos(this.camYaw);
    const y = ty + this.camDist * cp * Math.sin(this.camYaw);
    const z = Math.max(0.12, tz + this.camDist * sp);
    this.camera.position.set(x, y, z);
    this.camera.lookAt(tx, ty, tz);
  }

  _createTrail(maxPts, colorHex, opacity) {
    const positions = new Float32Array(maxPts * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setDrawRange(0, 0);
    const mat = new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity });
    const line = new THREE.Line(geo, mat);
    line.frustumCulled = false;
    this.trailGroup.add(line);
    return { line, positions, maxPts, pts: [] };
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
    const arr = trail.positions;
    for (let i = 0; i < trail.pts.length; i++) {
      arr[3 * i] = trail.pts[i][0];
      arr[3 * i + 1] = trail.pts[i][1];
      arr[3 * i + 2] = trail.pts[i][2];
    }
    trail.line.geometry.attributes.position.needsUpdate = true;
    trail.line.geometry.setDrawRange(0, trail.pts.length);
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
  }

  buildFromManifest(sceneManifest, stlBuffersMap) {
    this.nbody = sceneManifest.nbody;
    this.bodyGroups = new Array(this.nbody);
    this.ballBodyIds = [];

    for (const b of sceneManifest.bodies) {
      const gStudio = new THREE.Group();
      gStudio.name = b.name;
      this.scene.add(gStudio);
      this.bodyGroups[b.id] = gStudio;

      if (b.name === 'pelvis') this.pelvisBodyId = b.id;
      if (b.name === 'head_link') this.headBodyId = b.id;
      if (b.name.startsWith('ball_')) this.ballBodyIds.push(b.id);
      if (b.name === 'med_ball') this.medBallBodyId = b.id;
    }

    if (this.headBodyId >= 0) {
      const barGeo = new THREE.BoxGeometry(0.022, 0.172, 0.020);
      const barMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.4, metalness: 0.6 });
      const bar = new THREE.Mesh(barGeo, barMat);
      bar.position.set(0.058, 0.0, 0.140);
      this.bodyGroups[this.headBodyId].add(bar);

      const lensGeo = new THREE.CylinderGeometry(0.008, 0.008, 0.010, 16);
      lensGeo.rotateZ(Math.PI / 2);
      for (const yOff of [0.078, -0.078]) {
        const ledMat = new THREE.MeshStandardMaterial({
          color: 0x22d3ee,
          emissive: 0x22d3ee,
          emissiveIntensity: 1.4,
          roughness: 0.2,
        });
        this.eyeLedMats.push(ledMat);
        const lens = new THREE.Mesh(lensGeo, ledMat);
        lens.position.set(0.068, yOff, 0.140);
        this.bodyGroups[this.headBodyId].add(lens);
      }
    }

    const stlLoader = new STLLoader();
    const geomCache = new Map();
    for (const [fname, u8] of stlBuffersMap.entries()) {
      const ab = u8.buffer.slice(u8.byteOffset, u8.byteOffset + u8.byteLength);
      geomCache.set(fname, stlLoader.parse(ab));
    }

    for (const g of sceneManifest.geoms) {
      let geo = null;
      if (g.type === 'mesh') {
        geo = geomCache.get(g.meshFile) || null;
      } else if (g.type === 'plane') {
        geo = new THREE.PlaneGeometry(36, 36);
      } else if (g.type === 'sphere') {
        geo = new THREE.SphereGeometry(g.size[0], 28, 22);
      } else if (g.type === 'cylinder') {
        geo = new THREE.CylinderGeometry(g.size[0], g.size[0], g.size[1] * 2, 32);
        geo.rotateX(Math.PI / 2);
      } else if (g.type === 'capsule') {
        geo = new THREE.CapsuleGeometry(g.size[0], g.size[1] * 2, 12, 20);
        geo.rotateX(Math.PI / 2);
      } else if (g.type === 'box') {
        geo = new THREE.BoxGeometry(g.size[0] * 2, g.size[1] * 2, g.size[2] * 2);
      }
      if (!geo) continue;

      const mStudio = new THREE.Mesh(geo, makeStudioMaterial(g));
      mStudio.position.set(g.pos[0], g.pos[1], g.pos[2]);
      mStudio.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
      if (g.type === 'plane') {
        mStudio.receiveShadow = true;
      } else {
        mStudio.castShadow = true;
        mStudio.receiveShadow = true;
      }
      this.bodyGroups[g.bodyId].add(mStudio);
    }

    this.ballTrails = this.ballBodyIds.map((_, idx) =>
      this._createTrail(TRAIL_LEN, BALL_TRAIL_COLORS[idx % BALL_TRAIL_COLORS.length], 0.65)
    );
    this.medTrail = this._createTrail(MED_TRAIL_LEN, 0xc084fc, 0.85);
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

  updateTrackerOverlay(worldPts) {
    for (let i = 0; i < 5; i++) {
      this.trackerSpheres[i].position.set(worldPts[i][0], worldPts[i][1], worldPts[i][2]);
    }
  }

  setBlindVisuals(blind) {
    for (const m of this.eyeLedMats) {
      if (blind) {
        m.color.setHex(0xef4444);
        m.emissive.setHex(0xef4444);
      } else {
        m.color.setHex(0x22d3ee);
        m.emissive.setHex(0x22d3ee);
      }
    }
  }

  renderStudio(prevXpos, currXpos, prevXquat, currXquat, alpha) {
    const now = performance.now();
    const dt = Math.min(Math.max((now - this._lastRenderMs) / 1000, 0.001), 0.05);
    this._lastRenderMs = now;

    for (let bi = 0; bi < this.nbody; bi++) {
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

    // Smoothly track robot pelvis center while keeping orbit strictly around the juggler
    if (this.followPelvis && this.bodyGroups[this.pelvisBodyId]) {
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

    this._applyCameraPose();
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
      default: { yaw: -0.46, pitch: 0.14, dist: 2.75, z: 1.14 },
      front:   { yaw:  0.00, pitch: 0.10, dist: 2.65, z: 1.14 },
      side:    { yaw: -1.57, pitch: 0.10, dist: 2.55, z: 1.14 },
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
