/**
 * Photorealistic Procedural PBR Asset & Robotics Testing Bay Builder
 * for the Unitree G1 5-Ball Stereo Juggling Studio.
 *
 * 100% self-contained procedural assets (zero extra network fetches):
 *  - High-dynamic-range Z-up PMREM studio/robotics-lab IBL environment
 *  - Troweled architectural concrete floor PBR maps (albedo + bump + roughness)
 *  - Worn painted robotics test-zone calibration markings decal
 *  - Board-formed poured concrete wall PBR maps
 *  - Tactile 4-panel stitched soft-touch juggling ball PBR maps
 *  - Architectural Robotics Motion-Capture Bay (columns, clerestory windows,
 *    overhead lighting truss, LED softboxes, OptiTrack/Vicon cameras,
 *    spare medball rack, telemetry workbench & flight case)
 *  - Crease-angle-preserving STL vertex normal smoother + triplanar metal micro-grain
 */

import * as THREE from 'three';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Fast deterministic tileable 2D value noise (period = per)
function hash2Tile(ix, iy, per, seed) {
  const x = ((ix % per) + per) % per;
  const y = ((iy % per) + per) % per;
  let n = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1442695041);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function noise2Tile(u, v, freq, seed) {
  const x = u * freq;
  const y = v * freq;
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const a = hash2Tile(ix, iy, freq, seed);
  const b = hash2Tile(ix + 1, iy, freq, seed);
  const c = hash2Tile(ix, iy + 1, freq, seed);
  const d = hash2Tile(ix + 1, iy + 1, freq, seed);
  return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

function fbm2Tile(u, v, baseFreq, octaves, seed) {
  let sum = 0;
  let amp = 0.5;
  let norm = 0;
  let f = baseFreq;
  for (let o = 0; o < octaves; o++) {
    sum += amp * noise2Tile(u, v, f, seed + o * 31);
    norm += amp;
    amp *= 0.5;
    f *= 2;
  }
  return sum / norm;
}

/**
 * Fast crease-angle-preserving vertex normal smoothing for raw non-indexed STL meshes.
 * Makes curved shells (helmet visor, torso, pelvis) silk-smooth under crisp HDR reflections
 * while preserving sharp machined CAD edges (> creaseDeg).
 */
export function smoothCreaseNormals(geometry, creaseDeg = 42) {
  const posAttr = geometry.attributes.position;
  if (!posAttr) return geometry;
  const pos = posAttr.array;
  const vertCount = posAttr.count;
  const triCount = Math.floor(vertCount / 3);
  if (triCount <= 0) return geometry;

  const faceNormals = new Float32Array(triCount * 3);
  const faceWeights = new Float32Array(triCount);

  for (let t = 0; t < triCount; t++) {
    const i0 = t * 9;
    const ax = pos[i0], ay = pos[i0 + 1], az = pos[i0 + 2];
    const bx = pos[i0 + 3], by = pos[i0 + 4], bz = pos[i0 + 5];
    const cx = pos[i0 + 6], cy = pos[i0 + 7], cz = pos[i0 + 8];
    const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    const area2 = Math.hypot(nx, ny, nz);
    const inv = area2 > 1e-12 ? 1.0 / area2 : 0.0;
    faceNormals[t * 3] = nx * inv;
    faceNormals[t * 3 + 1] = ny * inv;
    faceNormals[t * 3 + 2] = nz * inv;
    faceWeights[t] = Math.max(area2, 1e-10);
  }

  // Bucket vertices by 0.1 mm quantized position using a flat linked-list spatial hash
  const buckets = new Map();
  const nextVert = new Int32Array(vertCount);
  const vertBucketHead = new Int32Array(vertCount);
  const SCALE = 10000;

  for (let v = 0; v < vertCount; v++) {
    const o = v * 3;
    const qx = Math.round(pos[o] * SCALE);
    const qy = Math.round(pos[o + 1] * SCALE);
    const qz = Math.round(pos[o + 2] * SCALE);
    // Pack into unique string only once per vertex (fast in V8 for ~50k verts)
    const key = `${qx},${qy},${qz}`;
    const prevHead = buckets.get(key);
    if (prevHead === undefined) {
      nextVert[v] = -1;
      buckets.set(key, v);
      vertBucketHead[v] = v;
    } else {
      nextVert[v] = prevHead;
      buckets.set(key, v);
      vertBucketHead[v] = v;
    }
  }

  // Propagate final bucket heads into a quick lookup via the map
  const outNormals = new Float32Array(vertCount * 3);
  const cosThresh = Math.cos((creaseDeg * Math.PI) / 180);

  for (const head of buckets.values()) {
    // Fast path: check how many incident vertices share this position
    let count = 0;
    for (let cur = head; cur !== -1; cur = nextVert[cur]) count++;
    if (count === 1) {
      const t = Math.floor(head / 3);
      outNormals[head * 3] = faceNormals[t * 3];
      outNormals[head * 3 + 1] = faceNormals[t * 3 + 1];
      outNormals[head * 3 + 2] = faceNormals[t * 3 + 2];
      continue;
    }

    for (let vi = head; vi !== -1; vi = nextVert[vi]) {
      const ti = Math.floor(vi / 3);
      const bnx = faceNormals[ti * 3];
      const bny = faceNormals[ti * 3 + 1];
      const bnz = faceNormals[ti * 3 + 2];
      let sx = 0, sy = 0, sz = 0;
      for (let vj = head; vj !== -1; vj = nextVert[vj]) {
        const tj = Math.floor(vj / 3);
        const njx = faceNormals[tj * 3];
        const njy = faceNormals[tj * 3 + 1];
        const njz = faceNormals[tj * 3 + 2];
        if (bnx * njx + bny * njy + bnz * njz >= cosThresh) {
          const w = faceWeights[tj];
          sx += njx * w;
          sy += njy * w;
          sz += njz * w;
        }
      }
      const len = Math.hypot(sx, sy, sz);
      if (len > 1e-10) {
        outNormals[vi * 3] = sx / len;
        outNormals[vi * 3 + 1] = sy / len;
        outNormals[vi * 3 + 2] = sz / len;
      } else {
        outNormals[vi * 3] = bnx;
        outNormals[vi * 3 + 1] = bny;
        outNormals[vi * 3 + 2] = bnz;
      }
    }
  }

  geometry.setAttribute('normal', new THREE.BufferAttribute(outNormals, 3));
  return geometry;
}

/**
 * Injects UV-free 3D object-space procedural micro-grain (bead-blasted CNC aluminum /
 * matte composite texture) into a MeshStandardMaterial or MeshPhysicalMaterial.
 */
export function applyMicroGrainShader(material, { scale = 210.0, roughAmp = 0.055, colorAmp = 0.025 } = {}) {
  material.customProgramCacheKey = () => `micrograin_${scale}_${roughAmp}_${colorAmp}`;
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>\nvarying vec3 vMicroPos;`
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>\nvMicroPos = position;`
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
varying vec3 vMicroPos;
float microHash3(vec3 p) {
  p = fract(p * 0.3183099 + vec3(0.11, 0.17, 0.23));
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float microNoise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(microHash3(i + vec3(0,0,0)), microHash3(i + vec3(1,0,0)), f.x),
        mix(microHash3(i + vec3(0,1,0)), microHash3(i + vec3(1,1,0)), f.x), f.y),
    mix(mix(microHash3(i + vec3(0,0,1)), microHash3(i + vec3(1,0,1)), f.x),
        mix(microHash3(i + vec3(0,1,1)), microHash3(i + vec3(1,1,1)), f.x), f.y), f.z);
}`
      )
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
float mg1 = microNoise3(vMicroPos * ${scale.toFixed(1)});
float mg2 = microNoise3(vMicroPos * ${(scale * 0.28).toFixed(1)});
float mg = (mg1 * 0.65 + mg2 * 0.35) - 0.5;
diffuseColor.rgb *= (1.0 + mg * ${colorAmp.toFixed(4)});`
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
roughnessFactor = clamp(roughnessFactor + mg * ${roughAmp.toFixed(4)}, 0.05, 0.98);`
      );
  };
  return material;
}

/**
 * Converts a scalar height buffer (0..1) into a crisp tileable Tangent-Space Normal Map
 * (`CanvasTexture`) ONCE at startup — replaces 3-tap screen-space `dFdx/dFdy` `bumpMap`
 * evaluations per fragment with a single fast normalMap lookup!
 */
function heightFieldToNormalTexture(heightBuf, w, h, strength = 2.2) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  const d = img.data;
  for (let y = 0; y < h; y++) {
    const ym = (y - 1 + h) % h;
    const yp = (y + 1) % h;
    const rowM = ym * w;
    const row0 = y * w;
    const rowP = yp * w;
    for (let x = 0; x < w; x++) {
      const xm = (x - 1 + w) % w;
      const xp = (x + 1) % w;
      const dx = (heightBuf[row0 + xp] - heightBuf[row0 + xm]) * strength;
      const dy = (heightBuf[rowP + x] - heightBuf[rowM + x]) * strength;
      const nx = -dx;
      const ny = dy;
      const nz = 1.0;
      const inv = 1.0 / Math.hypot(nx, ny, nz);
      const idx = (row0 + x) * 4;
      d[idx]     = clamp(Math.round((nx * inv * 0.5 + 0.5) * 255), 0, 255);
      d[idx + 1] = clamp(Math.round((ny * inv * 0.5 + 0.5) * 255), 0, 255);
      d[idx + 2] = clamp(Math.round((nz * inv * 0.5 + 0.5) * 255), 0, 255);
      d[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return new THREE.CanvasTexture(canvas);
}

/**
 * Merges an array of `{ geo, matrix }` static meshes sharing one material into a single
 * indexed BufferGeometry in lab-local coordinates (eliminates ~100 static draw calls!).
 */
function mergeBakedGeometries(items, withColor = false) {
  let totalVerts = 0;
  let totalIndices = 0;
  for (const { geo } of items) {
    totalVerts += geo.attributes.position.count;
    totalIndices += geo.index ? geo.index.count : geo.attributes.position.count;
  }

  const posOut = new Float32Array(totalVerts * 3);
  const normOut = new Float32Array(totalVerts * 3);
  const uvOut = new Float32Array(totalVerts * 2);
  const colOut = withColor ? new Float32Array(totalVerts * 3) : null;
  const idxOut = totalVerts > 65535 ? new Uint32Array(totalIndices) : new Uint16Array(totalIndices);

  const vTmp = new THREE.Vector3();
  const nTmp = new THREE.Vector3();
  const nMat = new THREE.Matrix3();

  let vBase = 0;
  let iBase = 0;

  for (const { geo, matrix } of items) {
    const pos = geo.attributes.position;
    const norm = geo.attributes.normal;
    const uv = geo.attributes.uv;
    const col = geo.attributes.color;
    const count = pos.count;
    nMat.getNormalMatrix(matrix);

    for (let i = 0; i < count; i++) {
      vTmp.fromBufferAttribute(pos, i).applyMatrix4(matrix);
      const o3 = (vBase + i) * 3;
      posOut[o3] = vTmp.x;
      posOut[o3 + 1] = vTmp.y;
      posOut[o3 + 2] = vTmp.z;

      if (norm) {
        nTmp.fromBufferAttribute(norm, i).applyMatrix3(nMat).normalize();
        normOut[o3] = nTmp.x;
        normOut[o3 + 1] = nTmp.y;
        normOut[o3 + 2] = nTmp.z;
      } else {
        normOut[o3] = 0; normOut[o3 + 1] = 0; normOut[o3 + 2] = 1;
      }

      const o2 = (vBase + i) * 2;
      if (uv) {
        uvOut[o2] = uv.getX(i);
        uvOut[o2 + 1] = uv.getY(i);
      }

      if (colOut) {
        if (col) {
          colOut[o3] = col.getX(i);
          colOut[o3 + 1] = col.getY(i);
          colOut[o3 + 2] = col.getZ(i);
        } else {
          colOut[o3] = 1; colOut[o3 + 1] = 1; colOut[o3 + 2] = 1;
        }
      }
    }

    if (geo.index) {
      const idxArr = geo.index.array;
      for (let i = 0; i < idxArr.length; i++) {
        idxOut[iBase + i] = idxArr[i] + vBase;
      }
      iBase += idxArr.length;
    } else {
      for (let i = 0; i < count; i++) {
        idxOut[iBase + i] = vBase + i;
      }
      iBase += count;
    }
    vBase += count;
  }

  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(posOut, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normOut, 3));
  merged.setAttribute('uv', new THREE.BufferAttribute(uvOut, 2));
  if (colOut) {
    merged.setAttribute('color', new THREE.BufferAttribute(colOut, 3));
  }
  merged.setIndex(new THREE.BufferAttribute(idxOut, 1));
  merged.computeBoundingSphere();
  return merged;
}

/**
 * Collapses static child Meshes & InstancedMeshes inside `root` into one merged Mesh
 * per material (preserving any meshes marked `userData.noBatch = true`).
 */
function batchStaticGroupByMaterial(root) {
  root.updateMatrixWorld(true);
  const buckets = new Map();
  const keepDirect = [];
  const disposableGeos = new Set();
  const tmpM = new THREE.Matrix4();
  const instM = new THREE.Matrix4();

  root.traverse((obj) => {
    if (!obj.isMesh) return;
    if (obj.userData && obj.userData.noBatch) {
      keepDirect.push(obj);
      return;
    }
    const mat = obj.material;
    const hasCol = Boolean(obj.geometry.attributes.color);
    let bucket = buckets.get(mat);
    if (!bucket) {
      bucket = { mat, withColor: hasCol, items: [], receiveShadow: false };
      buckets.set(mat, bucket);
    } else if (hasCol) {
      bucket.withColor = true;
    }
    if (obj.receiveShadow) bucket.receiveShadow = true;
    disposableGeos.add(obj.geometry);

    if (obj.isInstancedMesh) {
      for (let i = 0; i < obj.count; i++) {
        obj.getMatrixAt(i, instM);
        tmpM.multiplyMatrices(obj.matrixWorld, instM);
        bucket.items.push({ geo: obj.geometry, matrix: tmpM.clone() });
      }
    } else {
      bucket.items.push({ geo: obj.geometry, matrix: obj.matrixWorld.clone() });
    }
  });

  // Clear hierarchy and re-add only preserved unbatched meshes + 1 merged mesh per material
  while (root.children.length > 0) {
    root.remove(root.children[root.children.length - 1]);
  }
  for (const m of keepDirect) {
    root.add(m);
  }
  for (const bucket of buckets.values()) {
    if (bucket.items.length === 0) continue;
    const mergedGeo = mergeBakedGeometries(bucket.items, bucket.withColor);
    const mesh = new THREE.Mesh(mergedGeo, bucket.mat);
    mesh.receiveShadow = bucket.receiveShadow;
    root.add(mesh);
  }
  for (const g of disposableGeos) {
    g.dispose();
  }
}

/**
 * Generates a physically-based HDR PMREM Image-Based Lighting environment map
 * in our exact Z-up world coordinate system (Boston Dynamics / Figure AI robotics test bay).
 */
export function buildRoboticsLabPMREM(renderer) {
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x0b0e14);

  const addPanel = (w, h, pos, rot, r, g, b) => {
    const geo = new THREE.PlaneGeometry(w, h);
    const mat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
    mat.color.setRGB(r, g, b);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.rotation.set(rot[0], rot[1], rot[2]);
    envScene.add(mesh);
  };

  // Architectural dark charcoal room enclosure (high-contrast dark breaks make metal read as REAL metal!)
  const roomGeo = new THREE.BoxGeometry(26, 26, 12);
  const roomMat = new THREE.MeshBasicMaterial({ side: THREE.BackSide });
  roomMat.color.setRGB(0.085, 0.098, 0.12);
  const roomMesh = new THREE.Mesh(roomGeo, roomMat);
  roomMesh.position.set(0, 0, 3.2);
  envScene.add(roomMesh);

  // Warm-neutral sealed concrete floor bounce so undersides of robot arms/pelvis reflect realistic concrete!
  addPanel(24, 24, [0, 0, -1.6], [0, 0, 0], 0.20, 0.20, 0.205);
  // Subtle brighter concrete light pool directly below center softboxes
  addPanel(7.5, 7.5, [0.3, 0.2, -1.55], [0, 0, 0], 0.34, 0.34, 0.35);

  // 4 Overhead Studio Softbox Light Banks (5400K crisp daylight-balanced strips) at z = +6.6
  for (const sx of [-3.4, 3.4]) {
    for (const sy of [-2.4, 2.4]) {
      addPanel(4.2, 1.35, [sx, sy, 6.6], [Math.PI, 0, 0], 6.4, 6.1, 5.75);
    }
  }
  // Primary Hero 3/4 Cross-Key Softbox (front-left of robot, synced with DirectionalLight key!)
  addPanel(4.6, 2.8, [4.6, 4.4, 5.4], [Math.PI * 0.72, -0.35, 0.65], 9.2, 8.6, 7.8);

  // Cool North-Facing Clerestory Window Bank (frosted daylight skylight wall at -X / +Y)
  for (const wx of [-4.5, 0.0, 4.5]) {
    addPanel(3.4, 2.0, [wx, 10.6, 4.5], [Math.PI * 0.5, 0, 0], 2.7, 3.35, 4.35);
  }
  addPanel(5.2, 2.0, [-9.8, 3.0, 4.2], [Math.PI * 0.5, 0, -Math.PI * 0.5], 2.2, 2.75, 3.65);

  // Subtle Warm Tungsten Architectural Rim Strip (back-right rim glints on titanium edges)
  addPanel(4.8, 1.1, [-7.2, 5.4, 3.1], [Math.PI * 0.5, 0, -Math.PI * 0.25], 2.6, 1.75, 1.12);

  // Soft cool fill bounce on camera-right side
  addPanel(5.6, 1.2, [8.5, -6.8, 2.6], [Math.PI * 0.5, 0, Math.PI * 0.35], 1.55, 1.78, 2.15);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const rt = pmrem.fromScene(envScene, 0.028);

  // Clean up temporary environment scene meshes & generator
  envScene.traverse((obj) => {
    if (obj.isMesh) {
      obj.geometry.dispose();
      obj.material.dispose();
    }
  });
  pmrem.dispose();

  return rt.texture;
}

/**
 * High-resolution (1024x1024) seamless troweled architectural concrete floor PBR maps
 * (albedo + bump + roughness) with realistic 2m x 2m expansion saw-cut joints & burnished wear.
 */
export function buildConcreteFloorTextures(isMobile = false) {
  const size = isMobile ? 512 : 1024;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size;
  colCanvas.height = size;
  const colCtx = colCanvas.getContext('2d');
  const colImg = colCtx.createImageData(size, size);
  const cd = colImg.data;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size;
  roughCanvas.height = size;
  const roughCtx = roughCanvas.getContext('2d');
  const roughImg = roughCtx.createImageData(size, size);
  const rd = roughImg.data;

  const heightBuf = new Float32Array(size * size);

  const inv = 1.0 / size;
  for (let y = 0; y < size; y++) {
    const v = y * inv;
    // Distance to 2x2 sub-slab expansion saw-cut joints (at 0.0 and 0.5)
    const dv0 = Math.min(v, 1 - v);
    const dv1 = Math.abs(v - 0.5);
    const seamY = Math.min(dv0, dv1);

    for (let x = 0; x < size; x++) {
      const u = x * inv;
      const du0 = Math.min(u, 1 - u);
      const du1 = Math.abs(u - 0.5);
      const seamX = Math.min(du0, du1);
      const seamD = Math.min(seamX, seamY);

      // Multi-scale concrete mottling + power-trowel sheen variation + fine aggregate speckle
      const macro = fbm2Tile(u, v, 4, 4, 17);
      const trowel = fbm2Tile(u + macro * 0.12, v - macro * 0.12, 8, 3, 73);
      const fine = fbm2Tile(u, v, 32, 3, 191);
      const micro = hash2Tile(x, y, size, 521);

      // Slight per-slab tonal shift (4 poured slabs per tile)
      const slabId = (u >= 0.5 ? 1 : 0) + (v >= 0.5 ? 2 : 0);
      const slabShift = (slabId === 0 ? -0.012 : slabId === 1 ? 0.010 : slabId === 2 ? 0.008 : -0.008);

      // Subtle dark saw-cut expansion joint with micro edge-wear
      const seamNoise = (fine - 0.5) * 0.0014;
      const jointMask = 1.0 - smoothstep(0.0016, 0.0042, seamD + seamNoise);
      const jointLip = smoothstep(0.003, 0.007, seamD) * (1.0 - smoothstep(0.007, 0.018, seamD));

      // Richer sealed industrial dark-slate troweled architectural concrete (makes silver G1 & sparks pop!)
      let lum = 0.198 + slabShift + (macro - 0.5) * 0.072 + (trowel - 0.5) * 0.052 + (fine - 0.5) * 0.026 + (micro - 0.5) * 0.014;
      // Subtle aggregate salt-and-pepper flecks
      if (micro > 0.965) lum += 0.020;
      else if (micro < 0.035) lum -= 0.018;

      // Slight bright dust lip right beside expansion joints, dark recessed joint interior
      lum += jointLip * 0.010;
      lum *= (1.0 - jointMask * 0.54);
      lum = clamp(lum, 0.04, 0.50);

      // Slight warm-cool natural mineral variation across the concrete
      const warmShift = (trowel - 0.5) * 0.015;
      const r = clamp(Math.round((lum * 0.94 + warmShift) * 255), 0, 255);
      const g = clamp(Math.round((lum * 0.98 + warmShift * 0.35) * 255), 0, 255);
      const b = clamp(Math.round((lum * 1.05 - warmShift * 0.45) * 255), 0, 255);

      // Sealed power-troweled concrete roughness: burnished glossy sheen streaks (0.24) -> matte scuffed patches (0.72)
      let rough = 0.44 + (0.5 - trowel) * 0.28 + (macro - 0.5) * 0.18 + (fine - 0.5) * 0.08;
      rough = clamp(rough + jointMask * 0.42, 0.22, 0.92);
      const rByte = Math.round(rough * 255);

      // Height field -> baked once into tangent-space normalMap (replaces 3-tap bumpMap!)
      let h = 0.54 + (trowel - 0.5) * 0.14 + (fine - 0.5) * 0.16 + (micro - 0.5) * 0.08;
      if (micro < 0.015) h -= 0.16; // tiny concrete air-bubble pinholes
      h -= jointMask * 0.48;
      heightBuf[y * size + x] = clamp(h, 0, 1);

      const idx = (y * size + x) * 4;
      cd[idx] = r; cd[idx + 1] = g; cd[idx + 2] = b; cd[idx + 3] = 255;
      rd[idx] = rByte; rd[idx + 1] = rByte; rd[idx + 2] = rByte; rd[idx + 3] = 255;
    }
  }

  colCtx.putImageData(colImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);

  const map = new THREE.CanvasTexture(colCanvas);
  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  const normalMap = heightFieldToNormalTexture(heightBuf, size, size, 2.4);

  for (const t of [map, roughnessMap, normalMap]) {
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(7, 7); // 28m / 7 = 4m tile -> 2m x 2m poured slabs!
    t.anisotropy = isMobile ? 4 : 8;
  }
  map.colorSpace = THREE.SRGBColorSpace;
  return { map, roughnessMap, normalMap };
}

/**
 * Painted industrial robotics test-pad floor markings (calibration rings, scale ticks,
 * worn safety stencil paint — replaces glowing cyan wireframe rings).
 */
export function buildTestZoneDecalTexture() {
  const size = 1024;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const cx = size * 0.5;
  const cy = size * 0.5;
  // Decal plane spans 5.0m x 5.0m -> 1.0m = size / 5.0 = 204.8 px
  const pxPerM = size / 5.0;

  ctx.clearRect(0, 0, size, size);

  // Subtle darker rubberized / sealed center test circle stain
  const padGrad = ctx.createRadialGradient(cx, cy, 0.2 * pxPerM, cx, cy, 2.35 * pxPerM);
  padGrad.addColorStop(0.0, 'rgba(15, 19, 26, 0.16)');
  padGrad.addColorStop(0.72, 'rgba(15, 19, 26, 0.10)');
  padGrad.addColorStop(1.0, 'rgba(15, 19, 26, 0.0)');
  ctx.fillStyle = padGrad;
  ctx.beginPath();
  ctx.arc(cx, cy, 2.35 * pxPerM, 0, Math.PI * 2);
  ctx.fill();

  // Outer industrial muted-amber safety perimeter ring (r = 1.95 m)
  ctx.save();
  ctx.strokeStyle = 'rgba(217, 155, 58, 0.42)';
  ctx.lineWidth = 7;
  ctx.setLineDash([34, 18]);
  ctx.beginPath();
  ctx.arc(cx, cy, 1.95 * pxPerM, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Thin crisp outer & inner boundary lines around safety zone
  ctx.strokeStyle = 'rgba(210, 218, 228, 0.18)';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(cx, cy, 2.02 * pxPerM, 0, Math.PI * 2);
  ctx.stroke();

  // 1.0 m calibration ring (crisp muted off-white stencil paint)
  ctx.strokeStyle = 'rgba(220, 228, 238, 0.30)';
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.arc(cx, cy, 1.0 * pxPerM, 0, Math.PI * 2);
  ctx.stroke();

  // 0.5 m inner stance ring (subtle dashed)
  ctx.save();
  ctx.strokeStyle = 'rgba(210, 218, 228, 0.20)';
  ctx.lineWidth = 2.2;
  ctx.setLineDash([12, 12]);
  ctx.beginPath();
  ctx.arc(cx, cy, 0.5 * pxPerM, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Cardinal calibration crosshairs + 10cm scale ticks
  ctx.strokeStyle = 'rgba(215, 223, 232, 0.22)';
  ctx.lineWidth = 2.2;
  for (let a = 0; a < 4; a++) {
    const ang = a * Math.PI * 0.5;
    const dx = Math.cos(ang), dy = Math.sin(ang);
    ctx.beginPath();
    ctx.moveTo(cx + dx * 0.24 * pxPerM, cy + dy * 0.24 * pxPerM);
    ctx.lineTo(cx + dx * 1.86 * pxPerM, cy + dy * 1.86 * pxPerM);
    ctx.stroke();
  }

  // Degree tick marks around 1.0 m circle every 15 degrees
  ctx.strokeStyle = 'rgba(220, 228, 238, 0.28)';
  ctx.lineWidth = 2;
  for (let deg = 0; deg < 360; deg += 15) {
    const rad = (deg * Math.PI) / 180;
    const inner = (deg % 45 === 0 ? 0.92 : 0.96) * pxPerM;
    const outer = 1.0 * pxPerM;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(rad) * inner, cy + Math.sin(rad) * inner);
    ctx.lineTo(cx + Math.cos(rad) * outer, cy + Math.sin(rad) * outer);
    ctx.stroke();
  }

  // Subtle center origin '+'
  ctx.strokeStyle = 'rgba(217, 155, 58, 0.45)';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cx - 18, cy); ctx.lineTo(cx + 18, cy);
  ctx.moveTo(cx, cy - 18); ctx.lineTo(cx, cy + 18);
  ctx.stroke();

  // Authentic industrial stencil markings
  ctx.fillStyle = 'rgba(216, 224, 234, 0.30)';
  ctx.font = '700 18px ui-monospace, "SF Mono", Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('TEST PAD 01 · 1.0m', cx, cy + 1.12 * pxPerM);
  ctx.fillText('G1-DEX3 // MOCAP BAY', cx, cy - 1.12 * pxPerM);

  // Realistic paint scuff/wear modulation so concrete texture shows through worn paint!
  const img = ctx.getImageData(0, 0, size, size);
  const d = img.data;
  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      if (d[idx + 3] === 0) continue;
      const u = x / size;
      const wear = fbm2Tile(u, v, 16, 3, 913);
      const chip = smoothstep(0.28, 0.56, wear);
      d[idx + 3] = Math.round(d[idx + 3] * (0.58 + 0.42 * chip));
    }
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

/**
 * Board-formed architectural concrete wall textures (albedo + bump + roughness)
 * with realistic panel seams & circular formwork tie-rod dimples.
 */
export function buildConcreteWallTextures() {
  const size = 512;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = size; colCanvas.height = size;
  const colCtx = colCanvas.getContext('2d');
  const colImg = colCtx.createImageData(size, size);
  const cd = colImg.data;

  const heightBuf = new Float32Array(size * size);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = size; roughCanvas.height = size;
  const roughCtx = roughCanvas.getContext('2d');
  const roughImg = roughCtx.createImageData(size, size);
  const rd = roughImg.data;

  const tiePoints = [
    [0.14, 0.25], [0.36, 0.25], [0.64, 0.25], [0.86, 0.25],
    [0.14, 0.75], [0.36, 0.75], [0.64, 0.75], [0.86, 0.75],
  ];

  for (let y = 0; y < size; y++) {
    const v = y / size;
    const seamY = Math.min(v, 1 - v, Math.abs(v - 0.5));
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const seamX = Math.min(u, 1 - u, Math.abs(u - 0.5));
      const seam = 1.0 - smoothstep(0.003, 0.008, Math.min(seamX, seamY));

      // Architectural tie-rod cone holes
      let tieHole = 0;
      for (let ti = 0; ti < tiePoints.length; ti++) {
        const dist = Math.hypot(u - tiePoints[ti][0], v - tiePoints[ti][1]);
        if (dist < 0.016) {
          tieHole = Math.max(tieHole, 1.0 - smoothstep(0.007, 0.015, dist));
        }
      }

      const n1 = fbm2Tile(u, v, 4, 4, 307);
      const n2 = fbm2Tile(u, v, 16, 3, 619);
      const grain = hash2Tile(x, y, size, 881);

      let lum = 0.215 + (n1 - 0.5) * 0.06 + (n2 - 0.5) * 0.03 + (grain - 0.5) * 0.014;
      lum *= (1.0 - seam * 0.42 - tieHole * 0.48);
      lum = clamp(lum, 0.04, 0.45);

      const idx = (y * size + x) * 4;
      cd[idx] = Math.round(lum * 0.94 * 255);
      cd[idx + 1] = Math.round(lum * 0.98 * 255);
      cd[idx + 2] = Math.round(lum * 1.05 * 255);
      cd[idx + 3] = 255;

      heightBuf[y * size + x] = clamp(0.55 + (n2 - 0.5) * 0.20 - seam * 0.40 - tieHole * 0.45, 0, 1);

      const rh = clamp(Math.round((0.78 + (0.5 - n1) * 0.14 + seam * 0.12) * 255), 140, 245);
      rd[idx] = rh; rd[idx + 1] = rh; rd[idx + 2] = rh; rd[idx + 3] = 255;
    }
  }

  colCtx.putImageData(colImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);

  const map = new THREE.CanvasTexture(colCanvas);
  const normalMap = heightFieldToNormalTexture(heightBuf, size, size, 2.8);
  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  for (const t of [map, normalMap, roughnessMap]) {
    t.wrapS = THREE.RepeatWrapping;
    t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(6, 2);
    t.anisotropy = 4;
  }
  map.colorSpace = THREE.SRGBColorSpace;
  return { map, normalMap, roughnessMap };
}

/**
 * Tactile 4-panel stitched pro stage juggling ball PBR maps (soft-touch matte leatherette vinyl
 * with recessed panel seams, alternating panel tone nuance, micro-pebble grain & stitched thread).
 * Because balls physically spin in MuJoCo, stitched panels make mid-air spin clearly visible!
 */
export function buildJugglingBallMaterial(baseRgb, ballIdx = 0) {
  const w = 512;
  const h = 256;
  const colCanvas = document.createElement('canvas');
  colCanvas.width = w; colCanvas.height = h;
  const colCtx = colCanvas.getContext('2d');
  const colImg = colCtx.createImageData(w, h);
  const cd = colImg.data;

  const heightBuf = new Float32Array(w * h);

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = w; roughCanvas.height = h;
  const roughCtx = roughCanvas.getContext('2d');
  const roughImg = roughCtx.createImageData(w, h);
  const rd = roughImg.data;

  // Slightly refine raw primary RGB into rich physical leatherette dye tones (vivid yet photoreal!)
  const palettes = [
    [[0.84, 0.14, 0.14], [0.75, 0.11, 0.12]], // ball_0: crimson red
    [[0.93, 0.74, 0.10], [0.85, 0.65, 0.08]], // ball_1: golden yellow
    [[0.12, 0.45, 0.88], [0.09, 0.38, 0.79]], // ball_2: cobalt blue
    [[0.12, 0.74, 0.28], [0.09, 0.65, 0.23]], // ball_3: emerald green
    [[0.84, 0.16, 0.66], [0.75, 0.13, 0.58]], // ball_4: vivid magenta
  ];
  const pal = palettes[ballIdx % palettes.length] || [baseRgb, baseRgb];
  const cA = pal[0];
  const cB = pal[1];

  const seed = 101 + ballIdx * 53;

  for (let py = 0; py < h; py++) {
    const v = (py + 0.5) / h;
    const theta = v * Math.PI; // 0..pi
    const sinT = Math.sin(theta);
    const cosT = Math.cos(theta);

    for (let px = 0; px < w; px++) {
      const u = (px + 0.5) / w;
      const phi = u * Math.PI * 2;
      // Unit 3D sphere direction -> seamless 4-panel stitched baseball/beanbag seams!
      const sx = sinT * Math.cos(phi);
      const sy = sinT * Math.sin(phi);
      const sz = cosT;

      // 4-panel classic pro juggling beanbag: 2 orthogonal great circles (x=0 and y=0) + slight curved meridian
      const dPlane1 = Math.abs(sx);
      const dPlane2 = Math.abs(sy);
      const dSeam = Math.min(dPlane1, dPlane2);

      // Panel alternation (subtle tonal contrast between alternating vinyl panels)
      const isAlt = (sx * sy) >= 0;
      const base = isAlt ? cA : cB;

      // Recessed stitched seam trench
      const seamGroove = 1.0 - smoothstep(0.014, 0.046, dSeam);
      const seamTight = 1.0 - smoothstep(0.004, 0.018, dSeam);

      // Subtle dashed thread stitching running tightly along both sides of the seam
      const arcCoord = dPlane1 < dPlane2 ? Math.atan2(sz, sy) : Math.atan2(sz, sx);
      const stitchWave = Math.sin(arcCoord * 42.0);
      const stitchBand = smoothstep(0.012, 0.022, dSeam) * (1.0 - smoothstep(0.024, 0.036, dSeam));
      const stitchMask = stitchBand * smoothstep(0.25, 0.72, stitchWave);

      // Pebbled matte leatherette grain (evaluated seamlessly in 3D sphere coords!)
      const gu = ((sx * 0.5 + 0.5) * 0.7 + (sz * 0.5 + 0.5) * 0.3);
      const gv = ((sy * 0.5 + 0.5) * 0.7 + (sz * 0.5 + 0.5) * 0.3);
      const pebble = fbm2Tile(gu, gv, 32, 2, seed);
      const wear = fbm2Tile(u, v, 4, 3, seed + 17);

      // Combine albedo: subtle panel lighting + seam crease darkening + crisp dark-cream thread
      const grainShade = 0.94 + pebble * 0.11 + (wear - 0.5) * 0.05;
      const seamAO = 1.0 - seamGroove * 0.24 - seamTight * 0.32;
      let r = base[0] * grainShade * seamAO;
      let g = base[1] * grainShade * seamAO;
      let b = base[2] * grainShade * seamAO;

      // Subtle chalk scuffing on worn areas
      const chalk = smoothstep(0.68, 0.88, wear) * 0.07;
      r = r + (0.86 - r) * chalk;
      g = g + (0.86 - g) * chalk;
      b = b + (0.84 - b) * chalk;

      // Thread stitch tint (slightly darker/desaturated nylon thread)
      r = r * (1.0 - stitchMask * 0.28) + 0.18 * stitchMask * 0.28;
      g = g * (1.0 - stitchMask * 0.28) + 0.18 * stitchMask * 0.28;
      b = b * (1.0 - stitchMask * 0.28) + 0.20 * stitchMask * 0.28;

      const idx = (py * w + px) * 4;
      cd[idx] = clamp(Math.round(r * 255), 0, 255);
      cd[idx + 1] = clamp(Math.round(g * 255), 0, 255);
      cd[idx + 2] = clamp(Math.round(b * 255), 0, 255);
      cd[idx + 3] = 255;

      // Height field -> baked once into tangent-space normalMap
      heightBuf[py * w + px] = clamp(0.58 + (pebble - 0.5) * 0.16 - seamGroove * 0.34 - seamTight * 0.22 + stitchMask * 0.08, 0, 1);

      // Soft-touch matte vinyl roughness (~0.48..0.68; slightly rougher in seams & chalk patches)
      const rough = clamp(0.50 + (0.5 - pebble) * 0.10 + seamGroove * 0.26 + chalk * 1.4, 0.36, 0.88);
      const rh = Math.round(rough * 255);
      rd[idx] = rh; rd[idx + 1] = rh; rd[idx + 2] = rh; rd[idx + 3] = 255;
    }
  }

  colCtx.putImageData(colImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);

  const map = new THREE.CanvasTexture(colCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;
  const normalMap = heightFieldToNormalTexture(heightBuf, w, h, 2.2);
  const roughnessMap = new THREE.CanvasTexture(roughCanvas);

  const sheenCol = new THREE.Color(cA[0], cA[1], cA[2]).lerp(new THREE.Color(0xffffff), 0.55);
  return new THREE.MeshPhysicalMaterial({
    map,
    normalMap,
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughnessMap,
    roughness: 1.0,
    metalness: 0.02,
    sheen: 0.32,
    sheenRoughness: 0.62,
    sheenColor: sheenCol,
    envMapIntensity: 0.90,
  });
}

/**
 * Soft radial contact ambient occlusion shadow texture (for robot feet, pelvis, medball, props).
 */
export function buildContactShadowTexture() {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const half = size * 0.5;
  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, 'rgba(2, 4, 8, 0.92)');
  grad.addColorStop(0.32, 'rgba(2, 4, 8, 0.62)');
  grad.addColorStop(0.68, 'rgba(2, 4, 8, 0.20)');
  grad.addColorStop(1.0, 'rgba(2, 4, 8, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  return tex;
}

/**
 * Soft circular bokeh dot texture for subtle airborne sunlit dust motes (zero sharp square pixels!).
 */
export function buildSoftDotTexture() {
  const size = 32;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const half = size * 0.5;
  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, 'rgba(255, 252, 246, 0.95)');
  grad.addColorStop(0.42, 'rgba(240, 246, 255, 0.42)');
  grad.addColorStop(1.0, 'rgba(240, 246, 255, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Procedural frosted polycarbonate/glass industrial clerestory window texture
 * with daylight sky gradient, fine vertical fluting, and recessed perimeter frame shadow.
 */
function buildClerestoryWindowTexture() {
  const w = 256, h = 256;
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0.0, '#c6daf0'); // soft overcast daylight upper sky
  grad.addColorStop(0.55, '#9ab2cb'); // mid frosted glass diffusion
  grad.addColorStop(1.0, '#6a7d93'); // dimmer horizon/roofline bleed at bottom
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Fine vertical translucent polycarbonate rib fluting
  for (let x = 0; x < w; x += 6) {
    ctx.fillStyle = (x % 12 === 0) ? 'rgba(255,255,255,0.06)' : 'rgba(15,23,42,0.08)';
    ctx.fillRect(x, 0, 2, h);
  }
  // Subtle horizontal transom bar
  ctx.fillStyle = 'rgba(20, 26, 36, 0.55)';
  ctx.fillRect(0, Math.round(h * 0.48), w, 6);

  // Soft perimeter frame AO vignette
  const edgeGradT = ctx.createLinearGradient(0, 0, 0, 28);
  edgeGradT.addColorStop(0, 'rgba(12, 16, 24, 0.65)');
  edgeGradT.addColorStop(1, 'rgba(12, 16, 24, 0)');
  ctx.fillStyle = edgeGradT;
  ctx.fillRect(0, 0, w, 28);

  const edgeGradB = ctx.createLinearGradient(0, h, 0, h - 28);
  edgeGradB.addColorStop(0, 'rgba(12, 16, 24, 0.65)');
  edgeGradB.addColorStop(1, 'rgba(12, 16, 24, 0)');
  ctx.fillStyle = edgeGradB;
  ctx.fillRect(0, h - 28, w, 28);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Stitched CrossFit-style wall-ball canvas map for the spare medicine balls on the background rack.
 */
function buildSpareWallballTexture(panelHex) {
  const w = 128, h = 64;
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#252a32';
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = panelHex;
  ctx.fillRect(0, Math.round(h * 0.24), w, Math.round(h * 0.52));
  ctx.strokeStyle = 'rgba(235, 224, 206, 0.45)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(0, Math.round(h * 0.24)); ctx.lineTo(w, Math.round(h * 0.24));
  ctx.moveTo(0, Math.round(h * 0.76)); ctx.lineTo(w, Math.round(h * 0.76));
  ctx.stroke();
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Builds a subdivided 28m x 28m concrete floor PlaneGeometry with subtle baked
 * perimeter/wall-baseboard Ambient Occlusion vertex colors (zero runtime GPU cost!).
 */
export function buildFloorGeometryWithAO() {
  const geo = new THREE.PlaneGeometry(28, 28, 28, 28);
  const pos = geo.attributes.position;
  const cols = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const edgeD = Math.max(Math.abs(x), Math.abs(y)); // walls at +/-12.0
    const wallAO = 1.0 - smoothstep(8.2, 12.2, edgeD) * 0.52;
    const cornerD = Math.hypot(Math.max(0, Math.abs(x) - 8.0), Math.max(0, Math.abs(y) - 8.0));
    const cornerAO = 1.0 - smoothstep(0.5, 5.2, cornerD) * 0.22;
    const v = clamp(wallAO * cornerAO, 0.36, 1.0);
    cols[i * 3] = v;
    cols[i * 3 + 1] = v;
    cols[i * 3 + 2] = v;
  }
  geo.setAttribute('color', new THREE.BufferAttribute(cols, 3));
  return geo;
}

/**
 * Soft organic puff texture for gym chalk dust (medball hits/bounces) and electrical scorch smoke.
 */
export function buildDustPuffTexture() {
  const size = 96;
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
      const r = Math.hypot(nx, ny);
      if (r >= 1.0) continue;
      const n = fbm2Tile(x / size, y / size, 4, 3, 443);
      const edge = Math.pow(1.0 - r, 1.85);
      const a = clamp(edge * (0.62 + 0.55 * n), 0, 1);
      const idx = (y * size + x) * 4;
      d[idx] = 255;
      d[idx + 1] = 252;
      d[idx + 2] = 248;
      d[idx + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/**
 * Real-time Robotics Engineering Telemetry Display (`512x288` live CanvasTexture)
 * driven 100% by actual live MuJoCo sensors (`proprio`: 500 Hz Torso IMU gyro/accel,
 * Left/Right Dex3-1 palm tactile forces) and the live neural network (`policy.h1` 384-dim
 * GRU-2 recurrent brain state, `policy.action` 35-DoF motor commands, `policy.ballP`
 * neural stereo ball tracker trajectories & lock states).
 */
export class LiveTelemetryDisplay {
  constructor(isMobile = false) {
    this.w = 512;
    this.h = 288;
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.w;
    this.canvas.height = this.h;
    this.ctx = this.canvas.getContext('2d');

    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    // Disable mipmap regeneration on dynamic CanvasTexture (kills synchronous gl.generateMipmap GPU stalls!)
    this.texture.generateMipmaps = false;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;

    this.histLen = 120; // 2.4 s rolling history at 50 Hz
    this.gyroY = new Float32Array(this.histLen);
    this.gyroX = new Float32Array(this.histLen);
    this.gLoad = new Float32Array(this.histLen);
    this.touchL = new Float32Array(this.histLen);
    this.touchR = new Float32Array(this.histLen);
    this.hitMark = new Uint8Array(this.histLen);

    this.head = 0;
    this.filled = 0;
    this._dirty = true;
    this._urgent = true;
    this._lastDrawMs = 0;
    this._minIntervalMs = isMobile ? 140 : 100; // 10 Hz desktop, ~7 Hz mobile (silky graphs, zero upload stutter!)

    // Pre-allocated 64x6 ImageData canvas for zero-GC 384-unit GRU-2 neuron raster blitting
    this._gruCanvas = document.createElement('canvas');
    this._gruCanvas.width = 64;
    this._gruCanvas.height = 6;
    this._gruCtx = this._gruCanvas.getContext('2d');
    this._gruImg = this._gruCtx.createImageData(64, 6);

    this.lastGLoad = 1.0;
    this.lastPeakG = 1.0;
    this.lastCatches = 0;
    this.lastHits = 0;
    this.lastLocked = 5;
    this.lastFell = false;
    this.lastExploded = false;
    this.lastH1 = null;
    this.lastAction = null;
    this.lastBallP = null;
    this.lastStereo = null;

    this._render();
  }

  reset() {
    this.gyroY.fill(0);
    this.gyroX.fill(0);
    this.gLoad.fill(1.0);
    this.touchL.fill(0);
    this.touchR.fill(0);
    this.hitMark.fill(0);
    this.head = 0;
    this.filled = 0;
    this._dirty = true;
    this._urgent = true;
    this._lastDrawMs = 0;
    this.lastGLoad = 1.0;
    this.lastPeakG = 1.0;
    this.lastCatches = 0;
    this.lastHits = 0;
    this.lastLocked = 5;
    this.lastFell = false;
    this.lastExploded = false;
    this._render();
  }

  /**
   * O(1) pure-data push inside 50 Hz sim loop (zero Canvas2D work inside stepSimOnce!).
   */
  pushSample({
    proprio,
    h1,
    action,
    ballP,
    stereo,
    catches = 0,
    medHits = 0,
    fell = false,
    exploded = false,
    medHitNow = false,
  }) {
    const prevExploded = this.lastExploded;
    this.lastCatches = catches | 0;
    this.lastHits = medHits | 0;
    this.lastFell = Boolean(fell);
    this.lastExploded = Boolean(exploded);

    if (!exploded && proprio && proprio.length >= 110) {
      // Actual MuJoCo Torso IMU gyro (rad/s) & linear acceleration (m/s^2 -> G)
      const wx = proprio[90];
      const wy = proprio[91];
      const ax = proprio[93] * 10.0;
      const ay = proprio[94] * 10.0;
      const az = proprio[95] * 10.0;
      const gMag = Math.hypot(ax, ay, az) / 9.81;

      // Actual MuJoCo Left & Right Dex3-1 tactile palm/finger touch forces (log1p N)
      const tL = proprio[102] + proprio[103] + proprio[104] + proprio[105];
      const tR = proprio[106] + proprio[107] + proprio[108] + proprio[109];

      this.gyroX[this.head] = wx;
      this.gyroY[this.head] = wy;
      this.gLoad[this.head] = gMag;
      this.touchL[this.head] = tL;
      this.touchR[this.head] = tR;
      this.hitMark[this.head] = medHitNow ? 1 : 0;

      this.head = (this.head + 1) % this.histLen;
      if (this.filled < this.histLen) this.filled += 1;

      this.lastGLoad = gMag;
      this.lastPeakG = Math.max(gMag, this.lastPeakG * 0.985);
      this.lastH1 = h1 || null;
      this.lastAction = action || null;
      this.lastBallP = ballP || null;
      this.lastStereo = stereo || null;

      if (stereo && stereo.length >= 50) {
        let lk = 0;
        for (let b = 0; b < 5; b++) {
          if (stereo[b * 10 + 3] > 0.5) lk += 1;
        }
        this.lastLocked = lk;
      }
    }

    this._dirty = true;
    if (medHitNow || this.lastExploded !== prevExploded) {
      this._urgent = true;
    }
  }

  /** Repaints and uploads the shared telemetry screen at most once per `_minIntervalMs` (or immediately on hit/detonation). */
  renderIfDue(nowMs) {
    if (!this._dirty) return;
    if (!this._urgent && (nowMs - this._lastDrawMs) < this._minIntervalMs) return;
    this._dirty = false;
    this._urgent = false;
    this._lastDrawMs = nowMs;
    this._render();
  }

  _drawTrace(x0, y0, w, h, buf, minV, maxV, strokeStyle, lineWidth = 1.5, fillStyle = null) {
    const ctx = this.ctx;
    const n = this.filled;
    if (n < 2) return;
    const invSpan = 1.0 / Math.max(1e-5, maxV - minV);
    const start = (this.head - n + this.histLen) % this.histLen;
    const stepX = w / (this.histLen - 1);
    const xOffset = (this.histLen - n) * stepX;

    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const val = buf[(start + i) % this.histLen];
      const norm = clamp((val - minV) * invSpan, 0, 1);
      const px = x0 + xOffset + i * stepX;
      const py = y0 + h - norm * h;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.stroke();

    if (fillStyle) {
      const lastX = x0 + xOffset + (n - 1) * stepX;
      const firstX = x0 + xOffset;
      ctx.lineTo(lastX, y0 + h);
      ctx.lineTo(firstX, y0 + h);
      ctx.closePath();
      ctx.fillStyle = fillStyle;
      ctx.fill();
    }
  }

  _render() {
    const ctx = this.ctx;
    const W = this.w;
    const H = this.h;

    // Deep calibrated lab-monitor OLED obsidian background
    ctx.fillStyle = '#060c14';
    ctx.fillRect(0, 0, W, H);

    // 1. Top Status Bar
    ctx.fillStyle = this.lastExploded
      ? '#2a0b10'
      : this.lastFell
        ? '#26140d'
        : '#0b1624';
    ctx.fillRect(0, 0, W, 26);
    ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
    ctx.fillRect(0, 26, W, 1);

    // Live status LED dot
    ctx.beginPath();
    ctx.arc(14, 13, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = this.lastExploded
      ? '#ef4444'
      : this.lastFell
        ? '#f59e0b'
        : '#22c55e';
    ctx.fill();

    ctx.font = '700 11px ui-monospace, "SF Mono", Menlo, monospace';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillStyle = this.lastExploded ? '#fca5a5' : '#dbeafe';
    ctx.fillText(
      this.lastExploded
        ? 'G1-DEX3 TELEMETRY // LINK LOST'
        : 'G1-DEX3 LIVE // IMU + GRU-384 + POLICY',
      25,
      13.5
    );

    ctx.textAlign = 'right';
    ctx.fillStyle = '#7dd3fc';
    const catchStr = String(this.lastCatches).padStart(3, '0');
    const hitStr = String(this.lastHits).padStart(2, '0');
    const lockStr = this.lastExploded ? '0/5' : `${this.lastLocked}/5`;
    ctx.fillText(`CATCH ${catchStr}  HITS ${hitStr}  LOCK ${lockStr}`, W - 10, 13.5);
    ctx.textAlign = 'left';

    const drawPanelBox = (x, y, w, h, title, badge = null, badgeCol = '#94a3b8') => {
      ctx.fillStyle = '#09121e';
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.28)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

      // Subtle oscilloscope graticule grid
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.07)';
      ctx.beginPath();
      for (let gx = x + 36; gx < x + w; gx += 36) {
        ctx.moveTo(gx, y + 16); ctx.lineTo(gx, y + h);
      }
      for (let gy = y + 28; gy < y + h; gy += 22) {
        ctx.moveTo(x, gy); ctx.lineTo(x + w, gy);
      }
      ctx.stroke();

      ctx.font = '700 9px ui-monospace, "SF Mono", Menlo, monospace';
      ctx.fillStyle = '#94a3b8';
      ctx.fillText(title, x + 7, y + 9.5);
      if (badge) {
        ctx.textAlign = 'right';
        ctx.fillStyle = badgeCol;
        ctx.fillText(badge, x + w - 7, y + 9.5);
        ctx.textAlign = 'left';
      }
    };

    // 2. Upper-Left: Live Torso IMU Gyro (Roll/Pitch) + Linear G-Load Impact Trace
    const p1x = 8, p1y = 33, p1w = 324, p1h = 92;
    const gCol = this.lastGLoad > 2.2 ? '#fbbf24' : '#38bdf8';
    drawPanelBox(p1x, p1y, p1w, p1h, 'TORSO IMU · GYRO ωx/ωy + ACCEL G', `${this.lastGLoad.toFixed(2)}g`, gCol);
    // Zero-rate centerline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.20)';
    ctx.beginPath();
    ctx.moveTo(p1x + 4, p1y + 16 + (p1h - 20) * 0.5);
    ctx.lineTo(p1x + p1w - 4, p1y + 16 + (p1h - 20) * 0.5);
    ctx.stroke();

    // Medball impact event vertical marker bars
    if (this.filled > 1) {
      const start = (this.head - this.filled + this.histLen) % this.histLen;
      const stepX = (p1w - 8) / (this.histLen - 1);
      const xOff = (this.histLen - this.filled) * stepX;
      ctx.fillStyle = 'rgba(249, 115, 22, 0.35)';
      for (let i = 0; i < this.filled; i++) {
        if (this.hitMark[(start + i) % this.histLen]) {
          ctx.fillRect(p1x + 4 + xOff + i * stepX - 1, p1y + 16, 2.5, p1h - 19);
        }
      }
    }
    this._drawTrace(p1x + 4, p1y + 16, p1w - 8, p1h - 20, this.gyroX, -5.0, 5.0, 'rgba(52, 211, 153, 0.85)', 1.4);
    this._drawTrace(p1x + 4, p1y + 16, p1w - 8, p1h - 20, this.gyroY, -5.0, 5.0, 'rgba(56, 189, 248, 0.95)', 1.7);
    this._drawTrace(p1x + 4, p1y + 16, p1w - 8, p1h - 20, this.gLoad, 0.0, 4.5, 'rgba(251, 191, 36, 0.92)', 1.6);

    // 3. Middle-Left: Live Left / Right Dex3-1 Palm Tactile Catch Pulses
    const p2x = 8, p2y = 131, p2w = 324, p2h = 66;
    drawPanelBox(p2x, p2y, p2w, p2h, 'DEX3 PALM TACTILE FORCE (L / R)', 'L:CYAN  R:ROSE', '#64748b');
    this._drawTrace(
      p2x + 4, p2y + 16, p2w - 8, p2h - 20,
      this.touchL, 0.0, 5.2, 'rgba(56, 189, 248, 0.95)', 1.5, 'rgba(56, 189, 248, 0.14)'
    );
    this._drawTrace(
      p2x + 4, p2y + 16, p2w - 8, p2h - 20,
      this.touchR, 0.0, 5.2, 'rgba(244, 114, 182, 0.95)', 1.5, 'rgba(244, 114, 182, 0.14)'
    );

    // 4. Bottom-Left: Live 384-Neuron Layer-2 GRU Brain Activation Raster (64 x 6 = exact 384!)
    const p3x = 8, p3y = 203, p3w = 324, p3h = 77;
    drawPanelBox(p3x, p3y, p3w, p3h, 'GRU-384 NEURAL BRAIN STATE (h1)', '384 UNITS', '#34d399');
    const h1 = this.lastH1;
    const gd = this._gruImg.data;
    for (let idx = 0; idx < 384; idx++) {
      const v = h1 ? clamp(h1[idx], -1, 1) : 0;
      const po = idx * 4;
      if (v >= 0) {
        const t = Math.pow(v, 0.72);
        gd[po]     = (12 + t * 238) | 0;
        gd[po + 1] = (22 + t * 212) | 0;
        gd[po + 2] = (32 + t * 110) | 0;
      } else {
        const t = Math.pow(-v, 0.72);
        gd[po]     = (12 + t * 26) | 0;
        gd[po + 1] = (22 + t * 158) | 0;
        gd[po + 2] = (36 + t * 215) | 0;
      }
      gd[po + 3] = 255;
    }
    this._gruCtx.putImageData(this._gruImg, 0, 0);
    const gx0 = p3x + 5;
    const gy0 = p3y + 16;
    const gw = p3w - 10;
    const gh = p3h - 21;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this._gruCanvas, gx0, gy0, gw, gh);
    ctx.imageSmoothingEnabled = true;
    // Crisp dark micro-grid lines separating the 6 neuron rows
    ctx.fillStyle = 'rgba(6, 12, 20, 0.55)';
    for (let r = 1; r < 6; r++) {
      ctx.fillRect(gx0, Math.round(gy0 + (gh * r) / 6), gw, 1);
    }

    // 5. Top-Right: Live 35-DoF Motor Actor Command Vector (policy.action)
    const p4x = 338, p4y = 33, p4w = 166, p4h = 110;
    drawPanelBox(p4x, p4y, p4w, p4h, '35-DoF ACTOR OUT', '50Hz');
    const act = this.lastAction;
    const midY = p4y + 16 + (p4h - 22) * 0.5;
    const halfH = (p4h - 26) * 0.5;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
    ctx.beginPath();
    ctx.moveTo(p4x + 5, midY);
    ctx.lineTo(p4x + p4w - 5, midY);
    ctx.stroke();

    const barW = (p4w - 12) / 35;
    for (let i = 0; i < 35; i++) {
      const a = act ? clamp(act[i], -1, 1) : 0;
      // Color-code by anatomical DoF group: legs / waist / left arm / right arm / neck
      ctx.fillStyle =
        i < 12 ? '#38bdf8' :
        i < 15 ? '#fbbf24' :
        i < 24 ? '#60a5fa' :
        i < 33 ? '#34d399' : '#c084fc';
      const bh = Math.abs(a) * halfH;
      const bx = p4x + 6 + i * barW;
      const by = a >= 0 ? midY - bh : midY;
      ctx.fillRect(bx, by, Math.max(1.5, barW - 1.1), Math.max(1.2, bh));
    }

    // 6. Bottom-Right: Live Neural Stereo Ball Tracker Radar (Heading-Aligned Y-Z Plane!)
    const p5x = 338, p5y = 149, p5w = 166, p5h = 131;
    drawPanelBox(p5x, p5y, p5w, p5h, 'NEURAL TRACKER (Y-Z)', `${lockStr}`);
    const rx = p5x + p5w * 0.5;
    const rzBase = p5y + p5h - 14;
    // Scale: Y in [-0.65..+0.65] -> p5w-16, Z_rel_torso in [-0.25..+1.05] -> p5h-34
    const scaleY = (p5w - 20) / 1.25;
    const scaleZ = (p5h - 32) / 1.30;

    // Crosshair + torso reference marker
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.18)';
    ctx.beginPath();
    ctx.moveTo(rx, p5y + 18); ctx.lineTo(rx, p5y + p5h - 6);
    ctx.moveTo(p5x + 8, rzBase - 0.25 * scaleZ); ctx.lineTo(p5x + p5w - 8, rzBase - 0.25 * scaleZ);
    ctx.stroke();

    // Stylized robot torso silhouette marker at origin
    ctx.fillStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.fillRect(rx - 14, rzBase - 0.25 * scaleZ, 28, 12);

    const ballColors = ['#ef4444', '#facc15', '#3b82f6', '#22c55e', '#ec4899'];
    const bp = this.lastBallP;
    const st = this.lastStereo;
    if (bp && bp.length >= 55) {
      for (let bi = 0; bi < 5; bi++) {
        const o = bi * 11;
        // Heading-aligned ball position relative to torso: y (left=+y -> screen left), z (up)
        const by = bp[o + 1];
        const bz = bp[o + 2];
        const vy = bp[o + 4];
        const vz = bp[o + 5];
        const locked = st && st[bi * 10 + 3] > 0.5;

        const sx = clamp(rx - by * scaleY, p5x + 8, p5x + p5w - 8);
        const sy = clamp(rzBase - (bz + 0.25) * scaleZ, p5y + 20, p5y + p5h - 8);

        // Predicted velocity vector arrow
        const vxPx = clamp(-vy * 0.085 * scaleY, -24, 24);
        const vzPx = clamp(-vz * 0.085 * scaleZ, -24, 24);
        ctx.strokeStyle = ballColors[bi];
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(sx + vxPx, sy + vzPx);
        ctx.stroke();

        // Solid dot when directly stereo-locked, hollow dashed ring when GRU-occluded memory coasting!
        ctx.beginPath();
        ctx.arc(sx, sy, locked ? 4.4 : 4.8, 0, Math.PI * 2);
        if (locked) {
          ctx.fillStyle = ballColors[bi];
          ctx.fill();
        } else {
          ctx.strokeStyle = ballColors[bi];
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      }
    }

    // 7. Explosion Link-Lost Overlay
    if (this.lastExploded) {
      ctx.fillStyle = 'rgba(18, 4, 8, 0.62)';
      ctx.fillRect(0, 27, W, H - 27);
      // Subtle diagnostic scanlines
      ctx.fillStyle = 'rgba(239, 68, 68, 0.08)';
      for (let y = 30; y < H; y += 6) {
        ctx.fillRect(0, y, W, 2);
      }
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.78)';
      ctx.lineWidth = 2;
      ctx.strokeRect(116, 112, 280, 74);
      ctx.fillStyle = 'rgba(30, 8, 14, 0.90)';
      ctx.fillRect(117, 113, 278, 72);
      ctx.textAlign = 'center';
      ctx.fillStyle = '#f87171';
      ctx.font = '800 18px ui-monospace, "SF Mono", Menlo, monospace';
      ctx.fillText('TELEMETRY LINK LOST', W * 0.5, 139);
      ctx.fillStyle = '#fca5a5';
      ctx.font = '600 11px ui-monospace, "SF Mono", Menlo, monospace';
      ctx.fillText('CHASSIS DETONATION · IMU / CAN OFFLINE', W * 0.5, 164);
      ctx.textAlign = 'left';
    }

    this.texture.needsUpdate = true;
  }
}

/**
 * Builds the grounded 24m x 24m x 7.0m Robotics Testing & Motion-Capture Bay:
 * board-formed concrete walls, steel columns, frosted clerestory windows,
 * overhead truss + LED softboxes, OptiTrack mocap cameras, spare medball rack,
 * telemetry cart, crash mats & aluminum flight case.
 */
export function buildRoboticsLabArchitecture(scene, contactShadowTex, isMobile = false, telemetryTex = null) {
  const lab = new THREE.Group();
  lab.name = 'robotics_lab_architecture';

  const wallTex = buildConcreteWallTextures();
  const concreteWallMat = new THREE.MeshStandardMaterial({
    map: wallTex.map,
    normalMap: wallTex.normalMap,
    normalScale: new THREE.Vector2(0.55, 0.55),
    roughnessMap: wallTex.roughnessMap,
    roughness: 1.0,
    metalness: 0.04,
    vertexColors: true, // baked vertical + corner indoor architectural GI/AO!
  });

  const steelMat = new THREE.MeshStandardMaterial({
    color: 0x1e232c,
    roughness: 0.42,
    metalness: 0.76,
  });

  const darkTrimMat = new THREE.MeshStandardMaterial({
    color: 0x13171f,
    roughness: 0.64,
    metalness: 0.22,
  });

  const acousticMat = new THREE.MeshStandardMaterial({
    color: 0x151a22,
    roughness: 0.88,
    metalness: 0.06,
  });

  const winTex = buildClerestoryWindowTexture();
  const windowGlassMat = new THREE.MeshStandardMaterial({
    map: winTex,
    emissiveMap: winTex,
    emissive: 0xaac4df,
    emissiveIntensity: 0.44,
    roughness: 0.30,
    metalness: 0.04,
  });

  const softboxEmitMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(1.0, 0.97, 0.92),
  });

  const safetyBandMat = new THREE.MeshStandardMaterial({
    color: 0x8e642b,
    roughness: 0.72,
    metalness: 0.04,
  });

  const HALF = 12.0; // 24m x 24m room so even max zoom-out stays cleanly inside!
  const H = 7.2;

  // 1. Painted worn test-zone calibration decal directly on the concrete floor
  const decalGeo = new THREE.PlaneGeometry(5.0, 5.0);
  const decalMat = new THREE.MeshStandardMaterial({
    map: buildTestZoneDecalTexture(),
    transparent: true,
    roughness: 0.66,
    metalness: 0.02,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  const decalMesh = new THREE.Mesh(decalGeo, decalMat);
  decalMesh.position.set(0, 0, 0.002);
  decalMesh.receiveShadow = true;
  decalMesh.userData.noBatch = true;
  lab.add(decalMesh);

  // 2. Four Architectural Perimeter Walls + Baseboards + Upper Cladding
  // (PlaneGeometry rotated +90 deg around X has inward front-face normal along local -Y!)
  const lowerH = 4.2;
  const upperH = H - lowerH;
  const wallSides = [
    { pos: [0, HALF, 0], rotZ: 0, hasWindows: true },
    { pos: [0, -HALF, 0], rotZ: Math.PI, hasWindows: false },
    { pos: [-HALF, 0, 0], rotZ: Math.PI * 0.5, hasWindows: true },
    { pos: [HALF, 0, 0], rotZ: -Math.PI * 0.5, hasWindows: false },
  ];

  // Subdivided lower wall with baked architectural corner & baseboard Ambient Occlusion!
  const lowerWallGeo = new THREE.PlaneGeometry(HALF * 2, lowerH, 16, 8);
  {
    const wp = lowerWallGeo.attributes.position;
    const wc = new Float32Array(wp.count * 3);
    for (let i = 0; i < wp.count; i++) {
      const wx = wp.getX(i); // -12..+12
      const wy = wp.getY(i); // -2.1..+2.1 (maps to z = 0..4.2 after rotX=+90)
      const hFrac = (wy + lowerH * 0.5) / lowerH; // 0 = floor baseboard, 1 = dado rail
      const floorAO = 0.52 + 0.48 * smoothstep(0.0, 0.34, hFrac);
      const topAO = 1.0 - 0.28 * smoothstep(0.76, 1.0, hFrac);
      const cornerAO = 1.0 - 0.40 * smoothstep(8.2, 12.0, Math.abs(wx));
      const v = clamp(floorAO * topAO * cornerAO, 0.32, 1.0);
      wc[i * 3] = v; wc[i * 3 + 1] = v; wc[i * 3 + 2] = v;
    }
    lowerWallGeo.setAttribute('color', new THREE.BufferAttribute(wc, 3));
  }
  const upperWallGeo = new THREE.PlaneGeometry(HALF * 2, upperH);
  const baseBoardGeo = new THREE.BoxGeometry(HALF * 2, 0.08, 0.24);
  const stripeGeo = new THREE.BoxGeometry(HALF * 2, 0.02, 0.055);
  const conduitGeo = new THREE.CylinderGeometry(0.026, 0.026, HALF * 2, 8);
  conduitGeo.rotateZ(Math.PI * 0.5);

  for (const ws of wallSides) {
    const wg = new THREE.Group();
    wg.position.set(ws.pos[0], ws.pos[1], 0);
    wg.rotation.z = ws.rotZ;

    const lower = new THREE.Mesh(lowerWallGeo, concreteWallMat);
    lower.position.set(0, 0, lowerH * 0.5);
    lower.rotation.x = Math.PI * 0.5;
    wg.add(lower);

    const upper = new THREE.Mesh(upperWallGeo, acousticMat);
    upper.position.set(0, 0, lowerH + upperH * 0.5);
    upper.rotation.x = Math.PI * 0.5;
    wg.add(upper);

    // Rubberized concrete-wall kick baseboard (protruding inward along -Y)
    const base = new THREE.Mesh(baseBoardGeo, darkTrimMat);
    base.position.set(0, -0.04, 0.12);
    wg.add(base);

    // Muted architectural dado divider trim + subtle safety line
    const trim = new THREE.Mesh(new THREE.BoxGeometry(HALF * 2, 0.10, 0.12), steelMat);
    trim.position.set(0, -0.05, lowerH);
    wg.add(trim);

    const stripe = new THREE.Mesh(stripeGeo, safetyBandMat);
    stripe.position.set(0, -0.015, 1.05);
    wg.add(stripe);

    // Subtle galvanized industrial conduit pipe tucked below the dado steel rail
    const conduit = new THREE.Mesh(conduitGeo, steelMat);
    conduit.position.set(0, -0.07, lowerH - 0.16);
    wg.add(conduit);

    // Frosted industrial clerestory daylight windows on two sides
    if (ws.hasWindows) {
      const winGeo = new THREE.PlaneGeometry(3.8, 1.85);
      const mullionGeo = new THREE.BoxGeometry(0.08, 0.10, 1.95);
      for (const wx of [-7.5, -2.5, 2.5, 7.5]) {
        const win = new THREE.Mesh(winGeo, windowGlassMat);
        win.position.set(wx, -0.06, lowerH + 1.45);
        win.rotation.x = Math.PI * 0.5;
        wg.add(win);
        for (const mx of [-1.9, 0, 1.9]) {
          const mul = new THREE.Mesh(mullionGeo, steelMat);
          mul.position.set(wx + mx, -0.09, lowerH + 1.45);
          wg.add(mul);
        }
      }
    }
    lab.add(wg);
  }

  // 3. Dark Acoustic Industrial Ceiling + Structural Steel Columns & Roof Beams
  const ceilGeo = new THREE.PlaneGeometry(HALF * 2, HALF * 2);
  const ceilMesh = new THREE.Mesh(ceilGeo, acousticMat);
  ceilMesh.position.set(0, 0, H);
  ceilMesh.rotation.x = Math.PI;
  lab.add(ceilMesh);

  const colGeo = new THREE.BoxGeometry(0.38, 0.38, H);
  const colPositions = [];
  for (const c of [-HALF + 0.18, HALF - 0.18]) {
    for (const s of [-9, -3, 3, 9]) {
      colPositions.push([c, s], [s, c]);
    }
  }
  const colInst = new THREE.InstancedMesh(colGeo, steelMat, colPositions.length);
  const tmpMat4 = new THREE.Matrix4();
  colPositions.forEach(([x, y], i) => {
    tmpMat4.makeTranslation(x, y, H * 0.5);
    colInst.setMatrixAt(i, tmpMat4);
  });
  colInst.instanceMatrix.needsUpdate = true;
  lab.add(colInst);

  // Structural roof I-beams spanning X
  const beamGeo = new THREE.BoxGeometry(HALF * 2, 0.22, 0.34);
  for (const by of [-9, -3, 3, 9]) {
    const beam = new THREE.Mesh(beamGeo, steelMat);
    beam.position.set(0, by, H - 0.25);
    lab.add(beam);
  }

  // 4. Overhead Motion-Capture Perimeter Truss + 4 Suspended Studio LED Softbox Fixtures
  const trussZ = 5.45;
  const trussR = 6.2;
  const trussBarH = new THREE.BoxGeometry(trussR * 2, 0.14, 0.14);
  const trussBarV = new THREE.BoxGeometry(0.14, trussR * 2, 0.14);
  for (const s of [-trussR, trussR]) {
    const bx = new THREE.Mesh(trussBarH, steelMat);
    bx.position.set(0, s, trussZ);
    lab.add(bx);
    const by = new THREE.Mesh(trussBarV, steelMat);
    by.position.set(s, 0, trussZ);
    lab.add(by);
  }
  // Vertical suspension rods from truss to ceiling
  const rodGeo = new THREE.CylinderGeometry(0.022, 0.022, H - trussZ, 8);
  rodGeo.rotateX(Math.PI * 0.5);
  for (const rx of [-trussR, trussR]) {
    for (const ry of [-trussR, trussR]) {
      const rod = new THREE.Mesh(rodGeo, steelMat);
      rod.position.set(rx, ry, (H + trussZ) * 0.5);
      lab.add(rod);
    }
  }

  // 4 Suspended Rectangular Studio LED Softbox Banks matching our HDR PMREM!
  const sbHousingGeo = new THREE.BoxGeometry(3.4, 1.05, 0.12);
  const sbFaceGeo = new THREE.PlaneGeometry(3.22, 0.88);
  for (const sx of [-2.8, 2.8]) {
    for (const sy of [-2.1, 2.1]) {
      const sb = new THREE.Group();
      sb.position.set(sx, sy, 6.05);
      const housing = new THREE.Mesh(sbHousingGeo, steelMat);
      sb.add(housing);
      const face = new THREE.Mesh(sbFaceGeo, softboxEmitMat);
      face.position.z = -0.065;
      face.rotation.x = Math.PI;
      sb.add(face);
      lab.add(sb);
    }
  }

  // 5. 8 Vicon / OptiTrack Motion-Capture Cameras mounted along perimeter truss aiming at the G1!
  const camBodyGeo = new THREE.BoxGeometry(0.15, 0.12, 0.12);
  const camRingGeo = new THREE.TorusGeometry(0.036, 0.009, 8, 16);
  const camLensGeo = new THREE.CylinderGeometry(0.026, 0.026, 0.025, 12);
  camLensGeo.rotateX(Math.PI * 0.5);
  const irLedMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
  const camLensMat = new THREE.MeshStandardMaterial({
    color: 0x090d14,
    roughness: 0.14,
    metalness: 0.35,
  });

  const mocapAngles = [0.4, 1.2, 2.0, 2.75, -2.75, -2.0, -1.2, -0.4];
  for (const ang of mocapAngles) {
    const mc = new THREE.Group();
    const mx = Math.cos(ang) * trussR;
    const my = Math.sin(ang) * trussR;
    // Clamp onto the square truss ring
    const scale = trussR / Math.max(Math.abs(mx), Math.abs(my));
    mc.position.set(mx * scale, my * scale, trussZ - 0.18);
    mc.lookAt(0, 0, 1.15);

    const body = new THREE.Mesh(camBodyGeo, darkTrimMat);
    mc.add(body);
    const lens = new THREE.Mesh(camLensGeo, camLensMat);
    lens.position.z = 0.075;
    mc.add(lens);
    const ring = new THREE.Mesh(camRingGeo, irLedMat);
    ring.position.z = 0.082;
    mc.add(ring);
    lab.add(mc);
  }

  // Helper: add a baked soft contact shadow under static background props (shared material -> 1 batched draw call!)
  const propShadowMat = new THREE.MeshBasicMaterial({
    map: contactShadowTex,
    transparent: true,
    opacity: 0.60,
    depthWrite: false,
  });
  const addPropShadow = (x, y, sx, sy, rotZ = 0) => {
    const sh = new THREE.Mesh(new THREE.PlaneGeometry(sx, sy), propShadowMat);
    sh.position.set(x, y, 0.0025);
    sh.rotation.z = rotZ;
    lab.add(sh);
  };

  // 6. Grounded Background Robotics Lab Props (r = 6.5m..9.5m — zero interference with gameplay!)

  // 6a. Steel Medicine-Ball Storage Rack positioned neatly toward far right wall (clear of juggling cascade!)
  const rack = new THREE.Group();
  rack.position.set(-1.3, 9.6, 0);
  rack.rotation.z = -0.18;
  const rackPostGeo = new THREE.BoxGeometry(0.055, 0.055, 1.38);
  for (const rx of [-0.72, 0.72]) {
    for (const ry of [-0.22, 0.22]) {
      const p = new THREE.Mesh(rackPostGeo, steelMat);
      p.position.set(rx, ry, 0.69);
      rack.add(p);
    }
  }
  const railGeo = new THREE.BoxGeometry(1.50, 0.04, 0.04);
  for (const rz of [0.34, 0.92]) {
    for (const ry of [-0.15, 0.15]) {
      const r = new THREE.Mesh(railGeo, steelMat);
      r.position.set(0, ry, rz);
      rack.add(r);
    }
  }
  const spareBallGeo = new THREE.SphereGeometry(0.145, 20, 16);
  const spareBallMatA = new THREE.MeshStandardMaterial({
    map: buildSpareWallballTexture('#9e4425'),
    roughness: 0.74,
    metalness: 0.04,
  });
  const spareBallMatB = new THREE.MeshStandardMaterial({
    map: buildSpareWallballTexture('#7b282b'),
    roughness: 0.76,
    metalness: 0.04,
  });
  const spareCoords = [
    [-0.44, 0, 0.48, spareBallMatA, 0.4],
    [0.0,   0, 0.48, spareBallMatB, 1.3],
    [0.44,  0, 0.48, spareBallMatA, 2.2],
    [-0.22, 0, 1.06, spareBallMatB, 0.8],
    [0.26,  0, 1.06, spareBallMatA, 2.7],
  ];
  for (const [bx, by, bz, mat, ry] of spareCoords) {
    const sb = new THREE.Mesh(spareBallGeo, mat);
    sb.position.set(bx, by, bz);
    sb.rotation.set(0.3, ry, 0.2);
    rack.add(sb);
  }
  lab.add(rack);
  addPropShadow(-1.3, 9.6, 2.2, 1.05, -0.18, 0.58);

  // Shared realistic glass backlit OLED screen material (subtle overhead specular sheen + crisp live telemetry!)
  const telemetryScreenMat = new THREE.MeshStandardMaterial({
    map: telemetryTex,
    emissiveMap: telemetryTex,
    emissive: 0xffffff,
    emissiveIntensity: 0.92,
    roughness: 0.16,
    metalness: 0.06,
    envMapIntensity: 0.55,
  });

  // 6b. Matte-Black Robotics Telemetry Workbench / Cart with Live 36" Engineering Monitor
  const cart = new THREE.Group();
  cart.position.set(-7.2, -4.6, 0);
  cart.rotation.z = 2.15; // local -Y faces directly toward the center test pad (0, 0)
  const cartBody = new THREE.Mesh(new THREE.BoxGeometry(1.36, 0.70, 0.88), darkTrimMat);
  cartBody.position.z = 0.50;
  cart.add(cartBody);
  const cartTop = new THREE.Mesh(new THREE.BoxGeometry(1.42, 0.74, 0.05), steelMat);
  cartTop.position.z = 0.96;
  cart.add(cartTop);
  // Monitor stand + slim display bezel + live sensor/brain telemetry screen
  const monStand = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.09, 0.34), steelMat);
  monStand.position.set(0.0, 0.14, 1.15);
  cart.add(monStand);
  const monBezel = new THREE.Mesh(new THREE.BoxGeometry(1.00, 0.045, 0.58), darkTrimMat);
  monBezel.position.set(0.0, 0.11, 1.44);
  monBezel.rotation.x = -0.07;
  cart.add(monBezel);
  const monScreen = new THREE.Mesh(new THREE.PlaneGeometry(0.94, 0.53), telemetryScreenMat);
  monScreen.position.set(0.0, 0.085, 1.44);
  monScreen.rotation.set(Math.PI * 0.5 - 0.07, 0, 0);
  cart.add(monScreen);
  lab.add(cart);
  addPropShadow(-7.2, -4.6, 2.0, 1.35, 2.15, 0.62);

  // 6b-2. Wall-Mounted 85" Robotics Bay Live Telemetry Display (centered in concrete bay x=-9..-3 on +Y wall!)
  const wallDisplay = new THREE.Group();
  wallDisplay.position.set(-6.0, HALF - 0.10, 2.58);
  const wallMount = new THREE.Mesh(new THREE.BoxGeometry(1.6, 0.12, 0.65), steelMat);
  wallMount.position.set(0, 0.04, 0);
  wallDisplay.add(wallMount);
  const wallBezel = new THREE.Mesh(new THREE.BoxGeometry(3.34, 0.08, 1.90), darkTrimMat);
  wallBezel.position.set(0, -0.04, 0);
  wallDisplay.add(wallBezel);
  const wallFrameRim = new THREE.Mesh(new THREE.BoxGeometry(3.38, 0.05, 1.94), steelMat);
  wallFrameRim.position.set(0, -0.02, 0);
  wallDisplay.add(wallFrameRim);
  const wallScreen = new THREE.Mesh(new THREE.PlaneGeometry(3.20, 1.80), telemetryScreenMat);
  wallScreen.position.set(0, -0.085, 0);
  wallScreen.rotation.x = Math.PI * 0.5;
  wallDisplay.add(wallScreen);
  lab.add(wallDisplay);

  // 6c. Stacked High-Density Robotics Test Crash Mats near far right wall
  const matStack = new THREE.Group();
  matStack.position.set(7.6, 5.2, 0);
  matStack.rotation.z = 0.35;
  const gymMatMaterial = new THREE.MeshStandardMaterial({ color: 0x222936, roughness: 0.85, metalness: 0.02 });
  for (let m = 0; m < 3; m++) {
    const pad = new THREE.Mesh(new THREE.BoxGeometry(2.1, 1.25, 0.16), gymMatMaterial);
    pad.position.set((m - 1) * 0.02, (m % 2) * 0.02, 0.08 + m * 0.165);
    matStack.add(pad);
  }
  lab.add(matStack);
  addPropShadow(7.6, 5.2, 2.7, 1.8, 0.35, 0.60);

  // 6d. Industrial Aluminum Robot Transport Flight Case + Charging Dock
  const fcase = new THREE.Group();
  fcase.position.set(7.4, -5.0, 0);
  fcase.rotation.z = -0.42;
  const caseShellMat = new THREE.MeshStandardMaterial({ color: 0x1b2029, roughness: 0.54, metalness: 0.35 });
  const caseAlumMat = new THREE.MeshStandardMaterial({ color: 0x9aa4b2, roughness: 0.36, metalness: 0.82 });
  const caseBody = new THREE.Mesh(new THREE.BoxGeometry(1.45, 0.72, 0.54), caseShellMat);
  caseBody.position.z = 0.29;
  fcase.add(caseBody);
  const caseRim = new THREE.Mesh(new THREE.BoxGeometry(1.47, 0.74, 0.04), caseAlumMat);
  caseRim.position.z = 0.42;
  fcase.add(caseRim);
  const led = new THREE.Mesh(
    new THREE.SphereGeometry(0.014, 8, 8),
    new THREE.MeshBasicMaterial({ color: 0x34d399 })
  );
  led.position.set(-0.55, 0.365, 0.48);
  fcase.add(led);
  lab.add(fcase);
  addPropShadow(7.4, -5.0, 2.0, 1.25, -0.42, 0.62);

  // 7. Subtle Volumetric Overhead Light-Pool Haze Cones (only on desktop for crisp atmosphere)
  if (!isMobile) {
    const beamCanvas = document.createElement('canvas');
    beamCanvas.width = 64;
    beamCanvas.height = 128;
    const bctx = beamCanvas.getContext('2d');
    const bgrad = bctx.createLinearGradient(0, 0, 0, 128);
    bgrad.addColorStop(0.0, 'rgba(226, 236, 248, 0.20)');
    bgrad.addColorStop(0.55, 'rgba(218, 228, 242, 0.07)');
    bgrad.addColorStop(1.0, 'rgba(210, 224, 240, 0.0)');
    bctx.fillStyle = bgrad;
    bctx.fillRect(0, 0, 64, 128);
    const beamTex = new THREE.CanvasTexture(beamCanvas);

    const coneGeo = new THREE.CylinderGeometry(1.35, 3.1, 5.4, 28, 1, true);
    coneGeo.rotateX(Math.PI * 0.5); // align cylinder axis to Z
    const coneMat = new THREE.MeshBasicMaterial({
      map: beamTex,
      transparent: true,
      opacity: 0.095,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    const centerCone = new THREE.Mesh(coneGeo, coneMat);
    centerCone.position.set(0.3, -0.2, 3.25);
    centerCone.userData.noBatch = true;
    lab.add(centerCone);
  }

  // Collapse ~115 static lab meshes & instances into ~13 single-draw-call merged meshes!
  batchStaticGroupByMaterial(lab);

  scene.add(lab);
  return lab;
}

/**
 * Returns authentic Unitree G1 physical hardware materials differentiated per CAD mesh!
 * Keeps glossy MeshPhysicalMaterial+clearcoat ONLY on the smoked polycarbonate helmet;
 * uses fast calibrated MeshStandardMaterial (single PMREM lobe, zero per-pixel 3D noise!)
 * on satin anodized aluminum shells, matte actuators, rubber soles & Dex3-1 hands.
 */
export function createRobotMaterialPalette() {
  // 1. Glossy smoked-black polycarbonate helmet / visor (head_link)
  const helmet = new THREE.MeshPhysicalMaterial({
    color: 0x0f1218,
    roughness: 0.14,
    metalness: 0.10,
    clearcoat: 1.0,
    clearcoatRoughness: 0.07,
    reflectivity: 0.95,
    envMapIntensity: 1.45,
  });

  // 2. Satin CNC bead-blasted silver-titanium aluminum structural shells (torso, limbs, knees)
  const silverShell = new THREE.MeshStandardMaterial({
    color: 0xcbd2dc,
    roughness: 0.32,
    metalness: 0.74,
    envMapIntensity: 1.18,
  });

  // 3. Dark matte anodized aluminum actuator housings & joints (pelvis core, hips, shoulders, wrists)
  const darkActuator = new THREE.MeshStandardMaterial({
    color: 0x222731,
    roughness: 0.40,
    metalness: 0.58,
    envMapIntensity: 1.08,
  });

  // 4. Vulcanized matte dark elastomer rubber foot soles (ankle_roll_link)
  const rubberFoot = new THREE.MeshStandardMaterial({
    color: 0x16191f,
    roughness: 0.86,
    metalness: 0.05,
    envMapIntensity: 0.65,
  });

  // 5. Dex3-1 dexterous hand satin alloy/polymer composite (crisp readability on fingers!)
  const handComposite = new THREE.MeshStandardMaterial({
    color: 0xd4dae2,
    roughness: 0.38,
    metalness: 0.40,
    envMapIntensity: 1.08,
  });

  // 6. Matte obsidian laser-etched UNITREE logo emblem (logo_link)
  const logoMat = new THREE.MeshStandardMaterial({
    color: 0x11151d,
    roughness: 0.46,
    metalness: 0.25,
    envMapIntensity: 0.85,
  });

  return { helmet, silverShell, darkActuator, rubberFoot, handComposite, logoMat };
}

/**
 * Picks the authentic physical material for a Unitree G1 STL geom based on meshFile & rgba.
 */
export function pickRobotMaterial(g, palette) {
  const mf = (g.meshFile || '').toLowerCase();
  if (mf.includes('head_link')) return palette.helmet;
  if (mf.includes('logo_link')) return palette.logoMat;
  if (mf.includes('ankle_roll')) return palette.rubberFoot;
  if (mf.includes('hand_')) return palette.handComposite;
  // Dark mechanical actuator housings & joint collars
  const [r, gr, b] = g.rgba;
  const isDark = r < 0.35 && gr < 0.35 && b < 0.35;
  if (
    isDark ||
    mf.includes('hip_pitch') ||
    mf.includes('waist_') ||
    mf.includes('shoulder_pitch') ||
    mf.includes('wrist_roll') ||
    mf.includes('ankle_pitch')
  ) {
    return palette.darkActuator;
  }
  return palette.silverShell;
}

/**
 * Builds a realistic CNC-anodized onboard stereo camera bar with recessed multi-coated
 * optical glass lenses (exact eye baseline y = ±0.078m, x = 0.068m, z = 0.140m).
 */
export function buildStereoCameraRigMesh() {
  const rig = new THREE.Group();
  rig.name = 'stereo_camera_rig';

  const housingMat = new THREE.MeshPhysicalMaterial({
    color: 0x1a1f28,
    roughness: 0.36,
    metalness: 0.68,
    clearcoat: 0.12,
    envMapIntensity: 1.15,
  });
  const bezelMat = new THREE.MeshStandardMaterial({
    color: 0x3b424f,
    roughness: 0.28,
    metalness: 0.85,
  });
  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0x061322,
    emissive: 0x0a2e45,
    emissiveIntensity: 0.45,
    roughness: 0.04,
    metalness: 0.10,
    clearcoat: 1.0,
    clearcoatRoughness: 0.03,
    reflectivity: 1.0,
    envMapIntensity: 2.0,
  });
  const statusLedMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });

  // Main anodized aluminum brow bar
  const bar = new THREE.Mesh(new THREE.BoxGeometry(0.024, 0.180, 0.022), housingMat);
  bar.position.set(0.056, 0.0, 0.140);
  bar.castShadow = true;
  rig.add(bar);

  // Subtle center mounting bridge clamp
  const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.044, 0.025), bezelMat);
  bridge.position.set(0.052, 0.0, 0.140);
  rig.add(bridge);

  // Tiny authentic status micro-LED in center of rig
  const microLed = new THREE.Mesh(new THREE.SphereGeometry(0.0022, 8, 8), statusLedMat);
  microLed.position.set(0.0685, 0.0, 0.140);
  rig.add(microLed);

  // Left & Right recessed optical lens barrels + anti-reflective coated convex glass elements
  const barrelGeo = new THREE.CylinderGeometry(0.0105, 0.0112, 0.012, 20);
  barrelGeo.rotateZ(Math.PI * 0.5);
  const ringGeo = new THREE.TorusGeometry(0.0092, 0.0012, 10, 20);
  ringGeo.rotateY(Math.PI * 0.5);
  const glassGeo = new THREE.SphereGeometry(0.0086, 16, 12, 0, Math.PI * 2, 0, Math.PI * 0.5);
  glassGeo.rotateZ(-Math.PI * 0.5);

  for (const yOff of [0.078, -0.078]) {
    const barrel = new THREE.Mesh(barrelGeo, housingMat);
    barrel.position.set(0.066, yOff, 0.140);
    rig.add(barrel);

    const ring = new THREE.Mesh(ringGeo, bezelMat);
    ring.position.set(0.0722, yOff, 0.140);
    rig.add(ring);

    const glass = new THREE.Mesh(glassGeo, glassMat);
    glass.position.set(0.0695, yOff, 0.140);
    rig.add(glass);
  }

  return rig;
}
