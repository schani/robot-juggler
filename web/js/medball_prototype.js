/**
 * Medball Prototyping Engine:
 *  - Zero-polar-pinch equiangular Cube-Sphere mesh with welded physical topology
 *  - Procedural 3x2 cube-face atlas PBR generator (albedo + normal + roughness)
 *    with 5 tactile non-purple medball skins (+ legacy purple beachball baseline):
 *      1. CrossFit Wall Ball (Charcoal & Terracotta stitched ballistic vinyl)
 *      2. Vintage Stitched Leather (8-panel cognac & chestnut gym medball)
 *      3. Heavy Canvas & Suede Beanbag (ochre duck-canvas + espresso suede)
 *      4. Dynamax-Style Wall Ball (Charcoal & Oxblood stitched vinyl)
 *      5. Dead-Blow Slam Ball (molded matte tire-rubber tread + amber badge)
 *      0. Legacy Purple Beachball (exact current baseline for A/B comparison)
 *  - 3 real-time deformation architectures:
 *      - 'viscoplastic': MuJoCo-contact-driven multi-lobe viscoplastic dents +
 *                        volume-preserving Poisson bulge + gravity floor slump + inertial lag
 *      - 'xpbd':         Standalone 602-vert XPBD soft-body beanbag solver (anisotropic
 *                        leather stretch/compression + bending + signed-volume preservation
 *                        + viscoplastic granular-fill damping + floor/capsule collisions)
 *      - 'hybrid':       MuJoCo dead-blow rigid core + softly tethered XPBD wrapping skin
 *      - 'rigid':        Undeformed rigid sphere baseline
 */

import * as THREE from 'three';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Fast deterministic 3D value noise for pebbled leather, canvas weave, chalk dust & organic lumpiness
function hash3(ix, iy, iz) {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(iz, 2147483647);
  n = (n ^ (n >>> 13)) | 0;
  n = Math.imul(n, 1274126177);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967295;
}

function noise3(x, y, z) {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uy = fy * fy * (3 - 2 * fy);
  const uz = fz * fz * (3 - 2 * fz);

  const c000 = hash3(ix, iy, iz);
  const c100 = hash3(ix + 1, iy, iz);
  const c010 = hash3(ix, iy + 1, iz);
  const c110 = hash3(ix + 1, iy + 1, iz);
  const c001 = hash3(ix, iy, iz + 1);
  const c101 = hash3(ix + 1, iy, iz + 1);
  const c011 = hash3(ix, iy + 1, iz + 1);
  const c111 = hash3(ix + 1, iy + 1, iz + 1);

  const x00 = c000 + (c100 - c000) * ux;
  const x10 = c010 + (c110 - c010) * ux;
  const x01 = c001 + (c101 - c001) * ux;
  const x11 = c011 + (c111 - c011) * ux;
  const y0 = x00 + (x10 - x00) * uy;
  const y1 = x01 + (x11 - x01) * uy;
  return y0 + (y1 - y0) * uz;
}

function fbm3(x, y, z, octaves = 3) {
  let sum = 0;
  let amp = 0.5;
  let freq = 1.0;
  let norm = 0;
  for (let o = 0; o < octaves; o++) {
    sum += amp * noise3(x * freq, y * freq, z * freq);
    norm += amp;
    amp *= 0.5;
    freq *= 2.07;
  }
  return sum / norm;
}

// 6 cube faces: normal axis, +s axis, +t axis (right-handed outward normal = sAxis x tAxis)
const CUBE_FACES = [
  { id: 0, name: '+X', n: [1, 0, 0],  s: [0, 1, 0],  t: [0, 0, 1]  }, // front
  { id: 1, name: '-X', n: [-1, 0, 0], s: [0, -1, 0], t: [0, 0, 1]  }, // back
  { id: 2, name: '+Y', n: [0, 1, 0],  s: [-1, 0, 0], t: [0, 0, 1]  }, // left
  { id: 3, name: '-Y', n: [0, -1, 0], s: [1, 0, 0],  t: [0, 0, 1]  }, // right
  { id: 4, name: '+Z', n: [0, 0, 1],  s: [0, 1, 0],  t: [-1, 0, 0] }, // top
  { id: 5, name: '-Z', n: [0, 0, -1], s: [0, 1, 0],  t: [1, 0, 0]  }, // bottom
];

// Equiangular cube-face (s, t in [-1, 1]) -> unit 3D sphere normal
function cubeFaceToDir(faceIdx, s, t) {
  const f = CUBE_FACES[faceIdx];
  const a = Math.tan(s * (Math.PI * 0.25));
  const b = Math.tan(t * (Math.PI * 0.25));
  const x = f.n[0] + f.s[0] * a + f.t[0] * b;
  const y = f.n[1] + f.s[1] * a + f.t[1] * b;
  const z = f.n[2] + f.s[2] * a + f.t[2] * b;
  const inv = 1.0 / Math.hypot(x, y, z);
  return [x * inv, y * inv, z * inv];
}

export const MEDBALL_SKINS = [
  {
    id: 'wallball_rust',
    name: 'CrossFit Wall Ball',
    subtitle: 'Charcoal & terracotta stitched vinyl',
    swatch: ['#2d333b', '#b8532e', '#e7dfd0'],
    trailColor: 0xc27a52,
    seamPattern: 'cube6_double',
    defaultSeamDepth: 0.72,
    defaultLumpiness: 0.55,
  },
  {
    id: 'leather_vintage',
    name: 'Vintage Leather',
    subtitle: '8-panel saddle cognac & waxed lace',
    swatch: ['#7c4424', '#4f2814', '#e8d7b8'],
    trailColor: 0xb07346,
    seamPattern: 'meridian8_caps',
    defaultSeamDepth: 0.80,
    defaultLumpiness: 0.65,
  },
  {
    id: 'canvas_beanbag',
    name: 'Canvas & Suede Bag',
    subtitle: 'Heavy duck canvas + espresso suede',
    swatch: ['#a48a62', '#3a2d24', '#dcd0b8'],
    trailColor: 0xa69274,
    seamPattern: 'cube6_piped',
    defaultSeamDepth: 0.88,
    defaultLumpiness: 0.82,
  },
  {
    id: 'wallball_crimson',
    name: 'Gym Wall Ball',
    subtitle: 'Matte slate & oxblood contrast stitch',
    swatch: ['#222730', '#8f292e', '#ece6da'],
    trailColor: 0xa95357,
    seamPattern: 'cube6_band',
    defaultSeamDepth: 0.70,
    defaultLumpiness: 0.50,
  },
  {
    id: 'slam_rubber',
    name: 'Dead-Blow Slam Ball',
    subtitle: 'Chalked vulcanized tire tread',
    swatch: ['#25282e', '#3a3f48', '#d97724'],
    trailColor: 0x7a828f,
    seamPattern: 'equator_tread',
    defaultSeamDepth: 0.45,
    defaultLumpiness: 0.35,
  },
  {
    id: 'purple_legacy',
    name: 'Current Purple Ball',
    subtitle: 'Baseline smooth purple + white stripe',
    swatch: ['#8b2cf5', '#3b0764', '#f8fafc'],
    trailColor: 0xc084fc,
    seamPattern: 'none',
    defaultSeamDepth: 0.0,
    defaultLumpiness: 0.0,
  },
];

/**
 * Evaluate smooth 3D seam groove depth [0..1] and organic pillowing for any skin at unit dir (nx, ny, nz).
 * Used BOTH by geometry rest-shape displacement AND by procedural texture shading so seams align 1:1!
 */
export function evaluateOrganicShape(skinId, nx, ny, nz, seamScale = 1.0, lumpScale = 1.0) {
  if (skinId === 'purple_legacy') {
    return { radiusDelta: 0.0, seamVal: 0.0, creaseVal: 0.0 };
  }

  let seamDist = 1.0;
  let pillow = 0.0;

  if (skinId === 'leather_vintage') {
    // Classic 8-panel meridian seams + 2 circular stitched polar caps (radius ~ 24 deg)
    const az = Math.atan2(ny, nx); // [-pi, pi]
    const rHoriz = Math.hypot(nx, ny);
    const polarCapR = 0.34;
    const dCap = Math.abs(rHoriz - polarCapR);
    // 8 meridian seams (outside polar caps)
    const sector = (az + Math.PI) * (4.0 / Math.PI); // 0..8
    const frac = Math.abs(sector - Math.round(sector));
    const dMeridian = (frac * (Math.PI / 4.0)) * Math.max(0.18, rHoriz);
    const inCap = smoothstep(polarCapR + 0.03, polarCapR - 0.03, rHoriz);
    seamDist = Math.min(dCap, dMeridian + inCap * 0.5);
    pillow = Math.sin(clamp(seamDist * 6.5, 0, Math.PI * 0.5)) * 0.016;
  } else if (skinId === 'slam_rubber') {
    // Equatorial mold seam + subtle polar recessed rings
    const dEq = Math.abs(nz);
    const dRing = Math.abs(Math.abs(nz) - 0.84);
    seamDist = Math.min(dEq, dRing * 1.3);
    pillow = 0.0;
  } else {
    // 6-panel stitched cube-sphere seams (Rogue/Dynamax wall ball / canvas beanbag)
    // Exact angular distance to nearest cube-face boundary where two largest |coord| are equal
    const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
    let m1, m2;
    if (ax >= ay && ax >= az) {
      m1 = ax; m2 = Math.max(ay, az);
    } else if (ay >= ax && ay >= az) {
      m1 = ay; m2 = Math.max(ax, az);
    } else {
      m1 = az; m2 = Math.max(ax, ay);
    }
    seamDist = (m1 - m2) * 0.72;
    // Slight secondary panel cross-stitch on wallball_crimson
    if (skinId === 'wallball_crimson') {
      const dBand = Math.abs(Math.abs(nz) - 0.38) * 0.85;
      seamDist = Math.min(seamDist, dBand);
    }
    pillow = Math.sin(clamp(seamDist * 4.5, 0, Math.PI * 0.5)) * 0.022;
  }

  // Recessed stitched groove (sharp tuck right at seamDist = 0, gentle rounded bevel out to 0.075)
  const seamGroove = Math.exp(-(seamDist * seamDist) / (0.042 * 0.042));
  // Subtle organic hand-stuffed lumpiness (low-frequency asymmetric stuffing irregularities)
  const lumpLow = (fbm3(nx * 2.1 + 3.7, ny * 2.1 - 1.9, nz * 2.1 + 5.3, 3) - 0.5) * 0.048;
  const lumpMid = (noise3(nx * 5.2 - 2.1, ny * 5.2 + 4.4, nz * 5.2 - 0.8) - 0.5) * 0.014;
  // Tiny seam-edge leather pucker waves perpendicular to seam
  const puckerPhase = Math.sin((nx * 19 + ny * 23 + nz * 17) * 1.4);
  const pucker = Math.exp(-Math.pow((seamDist - 0.065) / 0.055, 2)) * puckerPhase * 0.0042;

  const seamIndent = -seamGroove * (skinId === 'slam_rubber' ? 0.011 : 0.036) * seamScale;
  const radiusDelta = seamIndent + (pillow * seamScale) + (lumpLow + lumpMid) * lumpScale + pucker * seamScale;

  return {
    radiusDelta,
    seamVal: seamGroove,
    creaseVal: Math.exp(-Math.pow((seamDist - 0.05) / 0.06, 2)),
  };
}

// Texture cache keyed by `${skinId}_${massLabel}`
const _textureCache = new Map();

/**
 * Generate crisp 3x2 cube-face atlas PBR maps (1536x1024 -> 6 x 512x512 faces, 8px gutter)
 * with ZERO polar distortion: Albedo (sRGB), Bump/Height, and Roughness maps.
 */
export function buildMedballTextures(skinId, massKg = 1.0) {
  const massLabel = massKg <= 0.05 ? '1 KG' : `${massKg.toFixed(1)} KG`;
  const lbLabel = `${Math.max(1, Math.round(massKg * 2.2046))} LB`;
  const cacheKey = `${skinId}_${massLabel}`;
  if (_textureCache.has(cacheKey)) {
    return _textureCache.get(cacheKey);
  }

  const tile = 384; // 3x2 = 1152 x 768 — fast (~35ms) and super crisp!
  const gutter = 8;
  const inner = tile - gutter * 2;
  const W = tile * 3;
  const H = tile * 2;

  const albCanvas = document.createElement('canvas');
  albCanvas.width = W;
  albCanvas.height = H;
  const albCtx = albCanvas.getContext('2d');
  const albImg = albCtx.createImageData(W, H);
  const alb = albImg.data;

  const bumpCanvas = document.createElement('canvas');
  bumpCanvas.width = W;
  bumpCanvas.height = H;
  const bumpCtx = bumpCanvas.getContext('2d');
  const bumpImg = bumpCtx.createImageData(W, H);
  const bmp = bumpImg.data;

  const roughCanvas = document.createElement('canvas');
  roughCanvas.width = W;
  roughCanvas.height = H;
  const roughCtx = roughCanvas.getContext('2d');
  const roughImg = roughCtx.createImageData(W, H);
  const rgh = roughImg.data;

  for (let face = 0; face < 6; face++) {
    const tileX = (face % 3) * tile;
    const tileY = Math.floor(face / 3) * tile;

    for (let py = 0; py < tile; py++) {
      // Map py in [0..tile-1] -> t in [-1..+1] (extending slightly in gutter for seamless filtering)
      const vNorm = (py - gutter + 0.5) / inner;
      const t = 1.0 - 2.0 * vNorm; // top of tile = +t

      for (let px = 0; px < tile; px++) {
        const uNorm = (px - gutter + 0.5) / inner;
        const s = 2.0 * uNorm - 1.0;

        const [nx, ny, nz] = cubeFaceToDir(face, s, t);
        const idx = ((tileY + py) * W + (tileX + px)) * 4;

        if (skinId === 'purple_legacy') {
          // Exact current purple ball + white equatorial stripe
          const isStripe = Math.abs(nz) < 0.132;
          if (isStripe) {
            alb[idx] = 246; alb[idx + 1] = 248; alb[idx + 2] = 252; alb[idx + 3] = 255;
            bmp[idx] = bmp[idx + 1] = bmp[idx + 2] = 148; bmp[idx + 3] = 255;
            rgh[idx] = rgh[idx + 1] = rgh[idx + 2] = 82; rgh[idx + 3] = 255;
          } else {
            alb[idx] = 139; alb[idx + 1] = 44; alb[idx + 2] = 245; alb[idx + 3] = 255;
            bmp[idx] = bmp[idx + 1] = bmp[idx + 2] = 128; bmp[idx + 3] = 255;
            rgh[idx] = rgh[idx + 1] = rgh[idx + 2] = 96; rgh[idx + 3] = 255;
          }
          continue;
        }

        // Shared organic micro-noise fields (3D so completely seamless across cube boundaries!)
        const pebble = noise3(nx * 74 + 11, ny * 74 - 7, nz * 74 + 3);
        const pebble2 = noise3(nx * 148 - 4, ny * 148 + 19, nz * 148 - 13);
        const grain = 0.62 * pebble + 0.38 * pebble2;
        const blotch = fbm3(nx * 5.2 + 2.3, ny * 5.2 - 5.1, nz * 5.2 + 1.7, 3);
        const scuff = smoothstep(0.66, 0.90, fbm3(nx * 11.5 - 8.2, ny * 11.5 + 3.4, nz * 11.5 - 4.1, 3));

        let r = 80, g = 80, b = 80;
        let height = 0.55;
        let rough = 0.82;

        if (skinId === 'wallball_rust') {
          // CrossFit Rogue/Dynamax-style: charcoal + warm terracotta alternating panels, double cream stitching
          const isWarmPanel = face === 0 || face === 1;
          const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
          const sorted = [ax, ay, az].sort((a, c) => c - a);
          const seamDist = (sorted[0] - sorted[1]) * 0.72;
          const groove = Math.exp(-(seamDist * seamDist) / (0.024 * 0.024));
          const lip = Math.exp(-Math.pow((seamDist - 0.032) / 0.022, 2));

          // Double stitch line running parallel to every panel seam at seamDist ~ 0.044
          const stitchBand = Math.exp(-Math.pow((seamDist - 0.044) / 0.0085, 2));
          const edgeCoord = Math.abs(s) > Math.abs(t) ? t : s;
          const dashWave = Math.sin(edgeCoord * 72.0);
          const stitch = stitchBand * smoothstep(0.08, 0.52, dashWave);
          const pinhole = stitchBand * smoothstep(-0.35, -0.78, dashWave);

          // Leather seam puckering wrinkles perpendicular to edge
          const pucker = Math.exp(-Math.pow((seamDist - 0.085) / 0.065, 2))
            * Math.sin(edgeCoord * 26.0 + blotch * 5.0);

          if (isWarmPanel) {
            // Rich burnt terracotta / rust athletic vinyl
            r = 184 + (blotch - 0.5) * 18 + (grain - 0.5) * 16;
            g = 82 + (blotch - 0.5) * 12 + (grain - 0.5) * 10;
            b = 48 + (blotch - 0.5) * 10 + (grain - 0.5) * 8;
          } else {
            // Heavy pebbled charcoal ballistic vinyl (subtle refined wear, zero blotchy camo!)
            r = 54 + (blotch - 0.5) * 11 + (grain - 0.5) * 13;
            g = 58 + (blotch - 0.5) * 11 + (grain - 0.5) * 13;
            b = 66 + (blotch - 0.5) * 12 + (grain - 0.5) * 14;
          }

          // Subtle gym-chalk scuff dust on panel crowns & seams
          const chalk = scuff * 0.14 + groove * 0.07 * pebble;
          r = r * (1 - chalk) + 210 * chalk;
          g = g * (1 - chalk) + 206 * chalk;
          b = b * (1 - chalk) + 198 * chalk;

          // Deepen recessed seam crease (ambient occlusion)
          const ao = 1.0 - groove * 0.62 - pinhole * 0.45;
          r *= ao; g *= ao; b *= ao;

          // Heavy waxed off-white double-stitching
          if (stitch > 0.05) {
            r = r * (1 - stitch) + 234 * stitch;
            g = g * (1 - stitch) + 225 * stitch;
            b = b * (1 - stitch) + 204 * stitch;
          }

          height = 0.55 + (grain - 0.5) * 0.22 + lip * 0.14 - groove * 0.42 + stitch * 0.24 - pinhole * 0.14 + pucker * 0.07;
          rough = 0.78 + (1 - grain) * 0.12 - lip * 0.06 + groove * 0.14 - scuff * 0.04;
        } else if (skinId === 'leather_vintage') {
          // Classic 8-panel stitched saddle-cognac & burnished chestnut leather medball!
          const az = Math.atan2(ny, nx);
          const rHoriz = Math.hypot(nx, ny);
          const polarCapR = 0.34;
          const dCap = Math.abs(rHoriz - polarCapR);
          const sectorIdx = Math.floor(((az + Math.PI) / (Math.PI * 2)) * 8) & 7;
          const sectorF = ((az + Math.PI) * 4.0) / Math.PI;
          const frac = Math.abs(sectorF - Math.round(sectorF));
          const dMeridian = frac * (Math.PI / 4.0) * Math.max(0.18, rHoriz);
          const inCap = rHoriz < polarCapR;
          const seamDist = inCap ? dCap : Math.min(dCap, dMeridian);

          const groove = Math.exp(-(seamDist * seamDist) / (0.020 * 0.020));
          const lip = Math.exp(-Math.pow((seamDist - 0.028) / 0.020, 2));
          const stitchBand = Math.exp(-Math.pow((seamDist - 0.039) / 0.0075, 2));
          const stitchCoord = dCap < dMeridian ? az * 16.0 : nz * 42.0;
          const stitch = stitchBand * smoothstep(0.05, 0.55, Math.sin(stitchCoord * 2.2));

          // Alternate subtly between rich warm saddle cognac & slightly deeper oiled chestnut panels
          const alt = inCap ? 0.5 : (sectorIdx % 2 === 0 ? 1.0 : 0.0);
          const leatherWear = fbm3(nx * 3.2 - 1.4, ny * 3.2 + 6.1, nz * 3.2 - 2.2, 3);
          const crownWarm = smoothstep(0.04, 0.28, seamDist) * 0.18;

          const baseR = alt > 0.6 ? 154 : alt < 0.4 ? 122 : 136;
          const baseG = alt > 0.6 ? 88 : alt < 0.4 ? 64 : 74;
          const baseB = alt > 0.6 ? 46 : alt < 0.4 ? 34 : 39;

          r = baseR * (0.86 + 0.32 * leatherWear + crownWarm) + (grain - 0.5) * 20;
          g = baseG * (0.84 + 0.30 * leatherWear + crownWarm * 0.9) + (grain - 0.5) * 14;
          b = baseB * (0.82 + 0.28 * leatherWear + crownWarm * 0.7) + (grain - 0.5) * 10;

          // Subtle darker burnished oil patina near seams + warm worn scuffs
          r += scuff * 24;
          g += scuff * 18;
          b += scuff * 11;

          // Classic leather lace-up closure patch on +X front panel!
          let laceBoost = 0;
          if (nx > 0.78 && Math.abs(ny) < 0.26 && Math.abs(nz) < 0.36) {
            const slit = Math.exp(-Math.pow(ny / 0.018, 2)) * smoothstep(0.30, 0.24, Math.abs(nz));
            const eyeletY = Math.abs(Math.abs(ny) - 0.075);
            const laceRow = Math.abs(((nz + 0.28) / 0.112) - Math.round((nz + 0.28) / 0.112));
            const eyelet = smoothstep(0.024, 0.012, Math.hypot(eyeletY, laceRow * 0.112)) * smoothstep(0.28, 0.22, Math.abs(nz));
            const cord = smoothstep(0.018, 0.008, laceRow * 0.112) * smoothstep(0.088, 0.068, Math.abs(ny)) * smoothstep(0.28, 0.22, Math.abs(nz));
            r *= (1 - slit * 0.75) * (1 - eyelet * 0.6);
            g *= (1 - slit * 0.75) * (1 - eyelet * 0.6);
            b *= (1 - slit * 0.75) * (1 - eyelet * 0.6);
            if (cord > 0.1) {
              r = r * (1 - cord) + 216 * cord;
              g = g * (1 - cord) + 194 * cord;
              b = b * (1 - cord) + 152 * cord;
              laceBoost = cord * 0.32 - slit * 0.35;
            }
          }

          const ao = 1.0 - groove * 0.66;
          r *= ao; g *= ao; b *= ao;
          if (stitch > 0.05) {
            r = r * (1 - stitch) + 228 * stitch;
            g = g * (1 - stitch) + 206 * stitch;
            b = b * (1 - stitch) + 168 * stitch;
          }

          height = 0.56 + (grain - 0.5) * 0.24 + lip * 0.15 - groove * 0.44 + stitch * 0.22 + laceBoost;
          rough = 0.72 + (1 - grain) * 0.14 - crownWarm * 0.45 + groove * 0.18;
        } else if (skinId === 'canvas_beanbag') {
          // Heavy woven duck-canvas (warm khaki/ochre) + matte espresso suede panels, chunky welt piping!
          const isSuede = face === 2 || face === 3 || face === 5;
          const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
          const sorted = [ax, ay, az].sort((a, c) => c - a);
          const seamDist = (sorted[0] - sorted[1]) * 0.72;
          const weltPipe = Math.exp(-(seamDist * seamDist) / (0.020 * 0.020));
          const groove = Math.exp(-Math.pow((seamDist - 0.024) / 0.015, 2));
          const stitchBand = Math.exp(-Math.pow((seamDist - 0.048) / 0.008, 2));
          const edgeCoord = Math.abs(s) > Math.abs(t) ? t : s;
          const stitch = stitchBand * smoothstep(0.05, 0.55, Math.sin(edgeCoord * 64.0));

          // Crisp woven twill duck-canvas crosshatch pattern on canvas faces!
          const weaveU = Math.sin(s * 180.0);
          const weaveV = Math.sin(t * 180.0);
          const twill = 0.5 + 0.5 * Math.sin((s + t) * 145.0) * (0.55 + 0.45 * weaveU * weaveV);

          if (isSuede) {
            // Soft brushed espresso-brown suede
            r = 76 + (blotch - 0.5) * 20 + (grain - 0.5) * 16;
            g = 58 + (blotch - 0.5) * 16 + (grain - 0.5) * 12;
            b = 46 + (blotch - 0.5) * 13 + (grain - 0.5) * 10;
            height = 0.54 + (grain - 0.5) * 0.18;
            rough = 0.92 + (1 - grain) * 0.06;
          } else {
            // Warm weathered ochre/tan heavy cotton-duck canvas
            r = 176 + (blotch - 0.5) * 26 + (twill - 0.5) * 18;
            g = 152 + (blotch - 0.5) * 22 + (twill - 0.5) * 16;
            b = 114 + (blotch - 0.5) * 18 + (twill - 0.5) * 13;
            height = 0.56 + (twill - 0.5) * 0.20 + (grain - 0.5) * 0.08;
            rough = 0.90 + (1 - twill) * 0.08;
          }

          // Chunky dark leather piped welt along the cube seams!
          r = r * (1 - weltPipe) + 52 * weltPipe;
          g = g * (1 - weltPipe) + 39 * weltPipe;
          b = b * (1 - weltPipe) + 31 * weltPipe;
          const ao = 1.0 - groove * 0.55;
          r *= ao; g *= ao; b *= ao;

          if (stitch > 0.05) {
            r = r * (1 - stitch) + 232 * stitch;
            g = g * (1 - stitch) + 219 * stitch;
            b = b * (1 - stitch) + 190 * stitch;
          }

          height = height + weltPipe * 0.24 - groove * 0.36 + stitch * 0.18;
          rough = clamp(rough - weltPipe * 0.16 + groove * 0.08, 0.55, 0.98);
        } else if (skinId === 'wallball_crimson') {
          // Dynamax-style charcoal + matte oxblood crimson with bold cream contrast piping!
          const isRedBand = Math.abs(nz) < 0.38;
          const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
          const sorted = [ax, ay, az].sort((a, c) => c - a);
          const dCube = (sorted[0] - sorted[1]) * 0.72;
          const dBand = Math.abs(Math.abs(nz) - 0.38) * 0.85;
          const seamDist = Math.min(dCube, dBand);

          const groove = Math.exp(-(seamDist * seamDist) / (0.022 * 0.022));
          const pipe = Math.exp(-Math.pow((seamDist - 0.018) / 0.010, 2));
          const stitchBand = Math.exp(-Math.pow((seamDist - 0.042) / 0.0075, 2));
          const edgeCoord = dBand < dCube ? Math.atan2(ny, nx) * 14.0 : (Math.abs(s) > Math.abs(t) ? t : s) * 22.0;
          const stitch = stitchBand * smoothstep(0.08, 0.52, Math.sin(edgeCoord * 3.2));

          if (isRedBand) {
            r = 148 + (blotch - 0.5) * 22 + (grain - 0.5) * 14;
            g = 42 + (blotch - 0.5) * 10 + (grain - 0.5) * 9;
            b = 46 + (blotch - 0.5) * 10 + (grain - 0.5) * 9;
          } else {
            r = 42 + (blotch - 0.5) * 14 + (grain - 0.5) * 12;
            g = 47 + (blotch - 0.5) * 15 + (grain - 0.5) * 12;
            b = 56 + (blotch - 0.5) * 16 + (grain - 0.5) * 13;
          }

          // Subtle chalk scuffing
          const chalk = scuff * 0.18;
          r = r * (1 - chalk) + 205 * chalk;
          g = g * (1 - chalk) + 202 * chalk;
          b = b * (1 - chalk) + 196 * chalk;

          // Subtle muted off-white contrast welt on horizontal band seams
          const bandPipe = Math.exp(-Math.pow(dBand / 0.014, 2)) * 0.72;
          r = r * (1 - bandPipe) + 216 * bandPipe;
          g = g * (1 - bandPipe) + 208 * bandPipe;
          b = b * (1 - bandPipe) + 196 * bandPipe;

          const ao = 1.0 - groove * 0.55;
          r *= ao; g *= ao; b *= ao;

          if (stitch > 0.05) {
            r = r * (1 - stitch) + 235 * stitch;
            g = g * (1 - stitch) + 228 * stitch;
            b = b * (1 - stitch) + 214 * stitch;
          }

          height = 0.55 + (grain - 0.5) * 0.21 + pipe * 0.10 - groove * 0.36 + stitch * 0.20;
          rough = 0.78 + (1 - grain) * 0.14 + groove * 0.12;
        } else if (skinId === 'slam_rubber') {
          // Dead-blow matte vulcanized rubber slam ball with molded diamond tread & burnt-amber accent ring
          const az = Math.atan2(ny, nx);
          const lat = Math.asin(clamp(nz, -1, 1));
          const treadA = Math.abs(((az * 10 + lat * 10) % 1 + 1) % 1 - 0.5);
          const treadB = Math.abs(((az * 10 - lat * 10) % 1 + 1) % 1 - 0.5);
          const diamond = smoothstep(0.14, 0.26, Math.min(treadA, treadB));
          const inBadge = Math.abs(nx) > 0.86 || Math.abs(nz) > 0.84;
          const treadMask = inBadge ? 0.0 : 1.0;

          const eqMold = Math.exp(-Math.pow(nz / 0.016, 2));
          const accentRing = Math.exp(-Math.pow((Math.abs(nz) - 0.82) / 0.026, 2));

          r = 56 + (blotch - 0.5) * 14 + (grain - 0.5) * 10 - (1 - diamond) * treadMask * 16;
          g = 60 + (blotch - 0.5) * 14 + (grain - 0.5) * 10 - (1 - diamond) * treadMask * 16;
          b = 68 + (blotch - 0.5) * 15 + (grain - 0.5) * 11 - (1 - diamond) * treadMask * 17;

          // Gym-floor rubber chalk dust trapped inside tread grooves
          const dust = (1 - diamond) * treadMask * (0.16 + scuff * 0.28) + scuff * 0.14;
          r = r * (1 - dust) + 186 * dust;
          g = g * (1 - dust) + 184 * dust;
          b = b * (1 - dust) + 178 * dust;

          // Burnt-amber industrial weight ring around poles + subtle equator rim
          const eqAccent = Math.exp(-Math.pow(nz / 0.022, 2)) * 0.45;
          const amberMix = Math.max(accentRing, eqAccent);
          r = r * (1 - amberMix) + 224 * amberMix;
          g = g * (1 - amberMix) + 124 * amberMix;
          b = b * (1 - amberMix) + 42 * amberMix;

          height = 0.52 + diamond * treadMask * 0.30 + eqMold * 0.18 + (grain - 0.5) * 0.12;
          rough = 0.80 + (1 - diamond) * treadMask * 0.12 - amberMix * 0.18;
        }

        alb[idx] = clamp(Math.round(r), 0, 255);
        alb[idx + 1] = clamp(Math.round(g), 0, 255);
        alb[idx + 2] = clamp(Math.round(b), 0, 255);
        alb[idx + 3] = 255;

        const hv = clamp(Math.round(height * 255), 0, 255);
        bmp[idx] = hv; bmp[idx + 1] = hv; bmp[idx + 2] = hv; bmp[idx + 3] = 255;

        const rv = clamp(Math.round(rough * 255), 0, 255);
        rgh[idx] = rv; rgh[idx + 1] = rv; rgh[idx + 2] = rv; rgh[idx + 3] = 255;
      }
    }
  }

  albCtx.putImageData(albImg, 0, 0);
  bumpCtx.putImageData(bumpImg, 0, 0);
  roughCtx.putImageData(roughImg, 0, 0);

  // Stamp crisp worn industrial weight graphics onto 2 opposite faces (skip on purple_legacy)
  if (skinId !== 'purple_legacy') {
    const stampFaces = skinId === 'leather_vintage' ? [2, 3] : [0, 1];
    for (const f of stampFaces) {
      const cx = (f % 3) * tile + tile * 0.5;
      const cy = Math.floor(f / 3) * tile + tile * 0.5;
      albCtx.save();
      albCtx.translate(cx, cy);
      albCtx.textAlign = 'center';
      albCtx.textBaseline = 'middle';

      const ink =
        skinId === 'canvas_beanbag' ? 'rgba(34, 24, 18, 0.72)'
        : skinId === 'leather_vintage' ? 'rgba(38, 18, 9, 0.74)'
        : skinId === 'slam_rubber' ? 'rgba(232, 140, 56, 0.86)'
        : 'rgba(241, 236, 224, 0.84)';

      // Subtle distressed circular gym ring
      albCtx.strokeStyle = ink;
      albCtx.lineWidth = 4.5;
      albCtx.beginPath();
      albCtx.arc(0, 0, tile * 0.255, 0, Math.PI * 2);
      albCtx.stroke();

      albCtx.lineWidth = 1.8;
      albCtx.beginPath();
      albCtx.arc(0, 0, tile * 0.222, 0, Math.PI * 2);
      albCtx.stroke();

      // Main weight numeral
      albCtx.fillStyle = ink;
      albCtx.font = '900 44px "Inter", -apple-system, BlinkMacSystemFont, sans-serif';
      albCtx.fillText(massLabel, 0, -4);

      albCtx.font = '700 17px ui-monospace, SFMono-Regular, Menlo, monospace';
      albCtx.fillText(skinId === 'slam_rubber' ? `SLAM · ${lbLabel}` : `MED · ${lbLabel}`, 0, 34);

      albCtx.font = '800 12px "Inter", -apple-system, sans-serif';
      albCtx.fillText(
        skinId === 'leather_vintage' ? 'GENUINE LEATHER' : skinId === 'canvas_beanbag' ? 'HEAVY BEANBAG' : 'DEAD-BLOW',
        0,
        -46
      );
      albCtx.restore();
    }
  }

  const map = new THREE.CanvasTexture(albCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  map.generateMipmaps = true;

  const bumpMap = new THREE.CanvasTexture(bumpCanvas);
  bumpMap.anisotropy = 8;

  const roughnessMap = new THREE.CanvasTexture(roughCanvas);
  roughnessMap.anisotropy = 8;

  const pack = { map, bumpMap, roughnessMap };
  _textureCache.set(cacheKey, pack);
  return pack;
}

/**
 * Build a welded Cube-Sphere mesh with split UV-atlas vertices for rendering + welded unique vertices for physics/deformation.
 * Zero polar pinching, uniform triangles, seamless 3x2 cube-face atlas UVs.
 */
export function buildCubeSphereTopology(subdiv = 10, radius = 0.11) {
  const N = subdiv;
  const stride = N + 1;
  const tile = 384;
  const gutter = 8;
  const inner = tile - gutter * 2;
  const W = tile * 3;
  const H = tile * 2;

  // Welded unique vertices keyed by quantized 3D coordinates on the unit cube
  const uniqueMap = new Map();
  const uniqueDirs = []; // [nx, ny, nz, ...]
  const renderToUnique = []; // renderVertIdx -> uniqueVertIdx
  const renderUvs = [];
  const renderIndices = [];
  const uniqueFaces = []; // face grid of unique indices for structural/shear/bend topology

  const getUniqueId = (faceIdx, ix, iy) => {
    const s = -1.0 + (2.0 * ix) / N;
    const t = 1.0 - (2.0 * iy) / N;
    const [nx, ny, nz] = cubeFaceToDir(faceIdx, s, t);
    const key = `${Math.round(nx * 10000)},${Math.round(ny * 10000)},${Math.round(nz * 10000)}`;
    let uid = uniqueMap.get(key);
    if (uid === undefined) {
      uid = uniqueDirs.length / 3;
      uniqueMap.set(key, uid);
      uniqueDirs.push(nx, ny, nz);
    }
    return uid;
  };

  let renderBase = 0;
  for (let face = 0; face < 6; face++) {
    const tileX = (face % 3) * tile;
    const tileY = Math.floor(face / 3) * tile;
    const grid = new Int32Array(stride * stride);

    for (let iy = 0; iy <= N; iy++) {
      const vTile = (tileY + gutter + (iy / N) * inner) / H;
      const vGl = 1.0 - vTile; // WebGL CanvasTexture flipY=true -> top of canvas is v=1
      for (let ix = 0; ix <= N; ix++) {
        const uTile = (tileX + gutter + (ix / N) * inner) / W;
        const uid = getUniqueId(face, ix, iy);
        grid[iy * stride + ix] = uid;
        renderToUnique.push(uid);
        renderUvs.push(uTile, vGl);
      }
    }
    uniqueFaces.push(grid);

    for (let iy = 0; iy < N; iy++) {
      for (let ix = 0; ix < N; ix++) {
        const a = renderBase + iy * stride + ix;
        const b = a + 1;
        const c = a + stride;
        const d = c + 1;
        // Outward CCW winding (sAxis x tAxis = +n, iy goes down = -t, so a->c->b is CCW)
        renderIndices.push(a, c, b);
        renderIndices.push(b, c, d);
      }
    }
    renderBase += stride * stride;
  }

  const numUnique = uniqueDirs.length / 3;
  const numRender = renderToUnique.length;

  // Build unique triangles (for exact volume computation & smooth welded normal accumulation)
  const uniqueTris = new Int32Array(renderIndices.length);
  for (let i = 0; i < renderIndices.length; i++) {
    uniqueTris[i] = renderToUnique[renderIndices[i]];
  }

  // Build structural edges (quad sides), shear edges (both quad diagonals), and 2-hop bending edges
  const stretchSet = new Set();
  const bendSet = new Set();
  const stretchEdges = [];
  const bendEdges = [];

  const addEdge = (set, list, u, v) => {
    if (u === v) return;
    const a = u < v ? u : v;
    const b = u < v ? v : u;
    const key = a * 65536 + b;
    if (set.has(key)) return;
    set.add(key);
    list.push(a, b);
  };

  for (let face = 0; face < 6; face++) {
    const grid = uniqueFaces[face];
    for (let iy = 0; iy < N; iy++) {
      for (let ix = 0; ix < N; ix++) {
        const a = grid[iy * stride + ix];
        const b = grid[iy * stride + ix + 1];
        const c = grid[(iy + 1) * stride + ix];
        const d = grid[(iy + 1) * stride + ix + 1];
        // Structural perimeter + both shear diagonals
        addEdge(stretchSet, stretchEdges, a, b);
        addEdge(stretchSet, stretchEdges, a, c);
        addEdge(stretchSet, stretchEdges, b, d);
        addEdge(stretchSet, stretchEdges, c, d);
        addEdge(stretchSet, stretchEdges, a, d);
        addEdge(stretchSet, stretchEdges, b, c);
      }
    }
    // 2-hop bending edges along rows & columns
    for (let iy = 0; iy <= N; iy++) {
      for (let ix = 0; ix <= N - 2; ix++) {
        addEdge(bendSet, bendEdges, grid[iy * stride + ix], grid[iy * stride + ix + 2]);
      }
    }
    for (let iy = 0; iy <= N - 2; iy++) {
      for (let ix = 0; ix <= N; ix++) {
        addEdge(bendSet, bendEdges, grid[iy * stride + ix], grid[(iy + 2) * stride + ix]);
      }
    }
  }

  // Cross-face bending edges across seam vertices: find 2-hop neighbors across welded edges
  const adj = Array.from({ length: numUnique }, () => []);
  for (let i = 0; i < stretchEdges.length; i += 2) {
    const a = stretchEdges[i], b = stretchEdges[i + 1];
    adj[a].push(b);
    adj[b].push(a);
  }

  // Pre-build Three.js BufferGeometry
  const geo = new THREE.BufferGeometry();
  const posArr = new Float32Array(numRender * 3);
  const normArr = new Float32Array(numRender * 3);
  const colArr = new Float32Array(numRender * 3).fill(1.0);
  geo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normArr, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(renderUvs), 2));
  geo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  geo.setIndex(renderIndices);

  return {
    subdiv: N,
    radius,
    numUnique,
    numRender,
    uniqueDirs: new Float32Array(uniqueDirs),
    renderToUnique: new Int32Array(renderToUnique),
    uniqueTris,
    stretchEdges: new Int32Array(stretchEdges),
    bendEdges: new Int32Array(bendEdges),
    geo,
    posArr,
    normArr,
    colArr,
  };
}

/**
 * Recompute smooth welded vertex normals from unique vertex positions and copy into Three.js geometry.
 * Optionally writes a visual deformation strain heatmap into vertex colors!
 */
function syncTopologyGeometry(topo, uniquePos, uniqueStrain = null, showHeatmap = false) {
  const nU = topo.numUnique;
  const tris = topo.uniqueTris;
  if (!topo._uNorm || topo._uNorm.length !== nU * 3) {
    topo._uNorm = new Float32Array(nU * 3);
  }
  const uNorm = topo._uNorm;
  uNorm.fill(0);

  for (let i = 0; i < tris.length; i += 3) {
    const i0 = tris[i] * 3;
    const i1 = tris[i + 1] * 3;
    const i2 = tris[i + 2] * 3;
    const ax = uniquePos[i0], ay = uniquePos[i0 + 1], az = uniquePos[i0 + 2];
    const e1x = uniquePos[i1] - ax, e1y = uniquePos[i1 + 1] - ay, e1z = uniquePos[i1 + 2] - az;
    const e2x = uniquePos[i2] - ax, e2y = uniquePos[i2 + 1] - ay, e2z = uniquePos[i2 + 2] - az;
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    uNorm[i0] += nx; uNorm[i0 + 1] += ny; uNorm[i0 + 2] += nz;
    uNorm[i1] += nx; uNorm[i1 + 1] += ny; uNorm[i1 + 2] += nz;
    uNorm[i2] += nx; uNorm[i2 + 1] += ny; uNorm[i2 + 2] += nz;
  }

  for (let i = 0; i < nU; i++) {
    const o = i * 3;
    const len = Math.hypot(uNorm[o], uNorm[o + 1], uNorm[o + 2]) || 1.0;
    uNorm[o] /= len;
    uNorm[o + 1] /= len;
    uNorm[o + 2] /= len;
  }

  const map = topo.renderToUnique;
  const posArr = topo.posArr;
  const normArr = topo.normArr;
  const colArr = topo.colArr;

  if (showHeatmap && uniqueStrain) {
    for (let r = 0; r < topo.numRender; r++) {
      const u = map[r];
      const ro = r * 3;
      const uo = u * 3;
      posArr[ro] = uniquePos[uo];
      posArr[ro + 1] = uniquePos[uo + 1];
      posArr[ro + 2] = uniquePos[uo + 2];
      normArr[ro] = uNorm[uo];
      normArr[ro + 1] = uNorm[uo + 1];
      normArr[ro + 2] = uNorm[uo + 2];

      // Strain: negative = compressed/indented (cyan/blue), positive = bulged (amber/red)
      const s = uniqueStrain[u];
      if (s < 0) {
        const t = clamp(-s * 1.4, 0, 1);
        colArr[ro] = 1.0 - t * 0.85;
        colArr[ro + 1] = 1.0 - t * 0.12;
        colArr[ro + 2] = 1.0;
      } else {
        const t = clamp(s * 1.6, 0, 1);
        colArr[ro] = 1.0;
        colArr[ro + 1] = 1.0 - t * 0.62;
        colArr[ro + 2] = 1.0 - t * 0.90;
      }
    }
    topo.geo.attributes.color.needsUpdate = true;
  } else {
    for (let r = 0; r < topo.numRender; r++) {
      const u = map[r];
      const ro = r * 3;
      const uo = u * 3;
      posArr[ro] = uniquePos[uo];
      posArr[ro + 1] = uniquePos[uo + 1];
      posArr[ro + 2] = uniquePos[uo + 2];
      normArr[ro] = uNorm[uo];
      normArr[ro + 1] = uNorm[uo + 1];
      normArr[ro + 2] = uNorm[uo + 2];
    }
  }

  topo.geo.attributes.position.needsUpdate = true;
  topo.geo.attributes.normal.needsUpdate = true;
}

/**
 * Create a Three.js MeshStandardMaterial configured for a given medball skin.
 */
export function makeMedballMaterial(skinId, massKg = 1.0, showHeatmap = false, wireframe = false) {
  if (showHeatmap) {
    const tex = buildMedballTextures(skinId, massKg);
    return new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      bumpMap: tex.bumpMap,
      bumpScale: 0.0028,
      roughness: 0.65,
      metalness: 0.06,
      vertexColors: true,
      wireframe,
    });
  }
  if (skinId === 'purple_legacy') {
    const tex = buildMedballTextures(skinId, massKg);
    return new THREE.MeshStandardMaterial({
      map: tex.map,
      roughness: 0.36,
      metalness: 0.14,
      emissive: new THREE.Color(0x3b0764),
      emissiveIntensity: 0.30,
      vertexColors: false,
      wireframe,
    });
  }
  const tex = buildMedballTextures(skinId, massKg);
  const bumpScale =
    skinId === 'slam_rubber' ? 0.0044
    : skinId === 'canvas_beanbag' ? 0.0038
    : skinId === 'leather_vintage' ? 0.0035
    : 0.0030;
  return new THREE.MeshStandardMaterial({
    map: tex.map,
    bumpMap: tex.bumpMap,
    bumpScale,
    roughnessMap: tex.roughnessMap,
    roughness: 1.0,
    metalness: 0.04,
    vertexColors: false,
    wireframe,
  });
}

// ============================================================================
// ENGINE 1: VISCOPLASTIC CONTACT-DENT + VOLUME BULGE + GRAVITY SLUMP SOLVER
// Driven by MuJoCo live pose, velocity & contact normals (~0.12 ms/frame)
// ============================================================================
export class ViscoplasticMedball {
  constructor(radius = 0.11, skinId = 'wallball_rust', subdiv = 13) {
    this.radius = radius;
    this.skinId = skinId;
    this.topo = buildCubeSphereTopology(subdiv, radius);
    this.restRadii = new Float32Array(this.topo.numUnique);
    this.seamVals = new Float32Array(this.topo.numUnique);
    this.uniquePos = new Float32Array(this.topo.numUnique * 3);
    this.uniqueStrain = new Float32Array(this.topo.numUnique);

    this.seamScale = 0.72;
    this.lumpScale = 0.55;
    this.squishiness = 0.78;
    this.slumpAmount = 0.65;
    this.memory = 0.72; // 0 = quick springy recovery, 1 = sluggish sand-filled creep

    // Persistent body-local viscoplastic dent lobes
    this.lobes = Array.from({ length: 6 }, () => ({
      active: false,
      // Unit direction in body-local space pointing FROM ball center TOWARD contact surface
      lx: 0, ly: 0, lz: -1,
      depth: 0,        // current normalized indentation [0..0.48]
      targetDepth: 0,  // instantaneous contact demand
      width: 0.92,     // angular footprint sharpness (lower = broader flat patch)
      touchedThisStep: false,
    }));

    // Inertial fill-lag state (in world space, then projected into local frame)
    this._prevVel = [0, 0, 0];
    this._lagWorld = [0, 0, 0];
    this._floorSlump = 0;

    this.peakSquishCm = 0;
    this.volumeRatio = 1.0;

    this.material = makeMedballMaterial(skinId, 1.0);
    this.mesh = new THREE.Mesh(this.topo.geo, this.material);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;

    this.rebuildRestShape();
    this.reset();
  }

  setSkin(skinId, massKg = 1.0, showHeatmap = false, wireframe = false) {
    this.skinId = skinId;
    const oldMat = this.material;
    this.material = makeMedballMaterial(skinId, massKg, showHeatmap, wireframe);
    this.mesh.material = this.material;
    if (oldMat) oldMat.dispose();
    this.rebuildRestShape();
  }

  setRadius(radius) {
    this.radius = radius;
    this.topo.radius = radius;
    this.rebuildRestShape();
  }

  rebuildRestShape() {
    const dirs = this.topo.uniqueDirs;
    const nU = this.topo.numUnique;
    for (let i = 0; i < nU; i++) {
      const o = i * 3;
      const { radiusDelta, seamVal } = evaluateOrganicShape(
        this.skinId,
        dirs[o], dirs[o + 1], dirs[o + 2],
        this.seamScale,
        this.lumpScale
      );
      this.restRadii[i] = this.radius * (1.0 + radiusDelta);
      this.seamVals[i] = seamVal;
    }
  }

  reset() {
    for (const l of this.lobes) {
      l.active = false;
      l.depth = 0;
      l.targetDepth = 0;
      l.touchedThisStep = false;
    }
    this._prevVel = [0, 0, 0];
    this._lagWorld = [0, 0, 0];
    this._floorSlump = 0;
    this.peakSquishCm = 0;
    this.volumeRatio = 1.0;
  }

  /**
   * Advance deformation from live MuJoCo pose, linear velocity, and contact list.
   * Each contact: { normalOut: [nx,ny,nz] (from ball center toward obstacle), depthM, forceN, isFloor }
   */
  update(dt, pos, quatWxyz, vel, contacts = [], opts = {}) {
    const [qw, qx, qy, qz] = quatWxyz;
    // Rotation matrix R (local -> world); R^T maps world -> local
    const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
    const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
    const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

    const worldToLocal = (wx, wy, wz) => [
      r00 * wx + r10 * wy + r20 * wz,
      r01 * wx + r11 * wy + r21 * wz,
      r02 * wx + r12 * wy + r22 * wz,
    ];

    const isRigid = Boolean(opts.rigid) || this.skinId === 'purple_legacy';
    const showHeatmap = Boolean(opts.showHeatmap);
    const R = this.radius;

    if (isRigid) {
      const dirs = this.topo.uniqueDirs;
      for (let i = 0; i < this.topo.numUnique; i++) {
        const o = i * 3;
        const rr = this.restRadii[i];
        this.uniquePos[o] = dirs[o] * rr;
        this.uniquePos[o + 1] = dirs[o + 1] * rr;
        this.uniquePos[o + 2] = dirs[o + 2] * rr;
        this.uniqueStrain[i] = 0;
      }
      syncTopologyGeometry(this.topo, this.uniquePos, this.uniqueStrain, showHeatmap);
      this.mesh.position.set(pos[0], pos[1], pos[2]);
      this.mesh.quaternion.set(qx, qy, qz, qw);
      this.peakSquishCm = 0;
      this.volumeRatio = 1.0;
      return;
    }

    // 1. Inertial fill-lag (sand/crumb shifts opposite to sudden acceleration)
    const invDt = 1.0 / Math.max(dt, 0.002);
    const ax = clamp((vel[0] - this._prevVel[0]) * invDt, -65, 65);
    const ay = clamp((vel[1] - this._prevVel[1]) * invDt, -65, 65);
    const az = clamp((vel[2] - this._prevVel[2]) * invDt, -65, 65);
    this._prevVel = [vel[0], vel[1], vel[2]];

    const lagTargetScale = 0.0011 * this.squishiness;
    const lagK = 1.0 - Math.exp(-dt * (22.0 - 10.0 * this.memory));
    this._lagWorld[0] += (-ax * lagTargetScale - this._lagWorld[0]) * lagK;
    this._lagWorld[1] += (-ay * lagTargetScale - this._lagWorld[1]) * lagK;
    this._lagWorld[2] += (-az * lagTargetScale - this._lagWorld[2]) * lagK;
    const lagMag = Math.hypot(this._lagWorld[0], this._lagWorld[1], this._lagWorld[2]);
    const maxLag = R * 0.14 * this.squishiness;
    if (lagMag > maxLag) {
      const sc = maxLag / lagMag;
      this._lagWorld[0] *= sc; this._lagWorld[1] *= sc; this._lagWorld[2] *= sc;
    }
    const [lagLx, lagLy, lagLz] = worldToLocal(this._lagWorld[0], this._lagWorld[1], this._lagWorld[2]);

    // 2. Update persistent viscoplastic contact dent lobes
    for (const l of this.lobes) {
      l.touchedThisStep = false;
      l.targetDepth = 0;
    }

    const squishGain = 0.45 + 1.15 * this.squishiness;
    let touchingFloor = false;
    for (const c of contacts) {
      if (c.isFloor) touchingFloor = true;
      const [lx, ly, lz] = worldToLocal(c.normalOut[0], c.normalOut[1], c.normalOut[2]);
      const nLen = Math.hypot(lx, ly, lz) || 1.0;
      const ux = lx / nLen, uy = ly / nLen, uz = lz / nLen;

      // Normalized dent demand combining true geometric penetration & force impulse!
      const penFrac = clamp((c.depthM || 0) / R, 0, 0.44);
      const forceFrac = clamp(Math.sqrt(Math.max(0, c.forceN || 0)) * 0.0115, 0, 0.36);
      const demand = clamp(Math.max(penFrac * 1.15, forceFrac * squishGain), 0, 0.44 * (0.55 + 0.55 * this.squishiness));
      const width = c.isFloor ? 0.80 : (c.isNarrow ? 1.18 : 0.94);

      // Find existing lobe aligned within ~28 deg or weakest slot
      let best = null;
      let bestDot = 0.86;
      for (const l of this.lobes) {
        if (l.active) {
          const d = l.lx * ux + l.ly * uy + l.lz * uz;
          if (d > bestDot) {
            bestDot = d;
            best = l;
          }
        }
      }
      if (!best) {
        best = this.lobes.reduce((a, b) => (a.depth < b.depth ? a : b));
      }
      best.active = true;
      best.touchedThisStep = true;
      // Blend direction smoothly if updating an active lobe
      const blend = best.depth > 0.02 ? 0.45 : 1.0;
      const nx = best.lx * (1 - blend) + ux * blend;
      const ny = best.ly * (1 - blend) + uy * blend;
      const nz = best.lz * (1 - blend) + uz * blend;
      const nl = Math.hypot(nx, ny, nz) || 1.0;
      best.lx = nx / nl; best.ly = ny / nl; best.lz = nz / nl;
      best.targetDepth = Math.max(best.targetDepth, demand);
      best.width = width;
    }

    // Asymmetric attack (fast impact crush) vs sluggish viscoelastic release (beanbag memory!)
    const tauAttack = 0.010;
    const tauRelease = 0.08 + 0.44 * this.memory * this.memory;
    const kAttack = 1.0 - Math.exp(-dt / tauAttack);
    const kRelease = 1.0 - Math.exp(-dt / tauRelease);
    let maxDepthFrac = 0;

    for (const l of this.lobes) {
      if (!l.active) continue;
      if (l.targetDepth > l.depth) {
        l.depth += (l.targetDepth - l.depth) * kAttack;
      } else {
        l.depth += (l.targetDepth - l.depth) * kRelease;
      }
      if (!l.touchedThisStep && l.depth < 0.0025) {
        l.active = false;
        l.depth = 0;
      }
      if (l.depth > maxDepthFrac) maxDepthFrac = l.depth;
    }

    // 3. Resting gravity slump (when near/on floor, bottom flattens & lower belly widens!)
    const floorClearance = pos[2] - R;
    const onFloorProx = smoothstep(0.032, -0.002, floorClearance);
    const slumpTarget = (touchingFloor ? 1.0 : onFloorProx) * this.slumpAmount;
    const slumpK = 1.0 - Math.exp(-dt / (slumpTarget > this._floorSlump ? 0.035 : (0.14 + 0.30 * this.memory)));
    this._floorSlump += (slumpTarget - this._floorSlump) * slumpK;

    // World down vector (0, 0, -1) expressed in local body frame
    const [downLx, downLy, downLz] = worldToLocal(0, 0, -1);

    // 4. Evaluate deformed local vertex positions + exact floor-plane clamp + volume tracking
    const dirs = this.topo.uniqueDirs;
    const nU = this.topo.numUnique;
    const out = this.uniquePos;
    const strain = this.uniqueStrain;

    // Collect active lobes for tight inner loop
    const activeLobes = [];
    for (const l of this.lobes) {
      if (l.active && l.depth > 0.002) activeLobes.push(l);
    }

    for (let i = 0; i < nU; i++) {
      const o = i * 3;
      const dx = dirs[o], dy = dirs[o + 1], dz = dirs[o + 2];
      const r0 = this.restRadii[i];

      let vx = dx * r0;
      let vy = dy * r0;
      let vz = dz * r0;
      let netRadialFrac = 0;

      // Apply each active viscoplastic dent lobe + volume-preserving toroidal Poisson bulge!
      for (let li = 0; li < activeLobes.length; li++) {
        const l = activeLobes[li];
        const cDot = dx * l.lx + dy * l.ly + dz * l.lz;
        const d = l.depth;

        if (cDot > 0.15) {
          // Localized contact indentation (flattens face perpendicular to contact normal!)
          const planeCut = 1.0 - d;
          if (cDot > planeCut * 0.82) {
            // Smooth flat-patch blend so the rim rounds naturally like stuffed leather
            const excess = Math.max(0, cDot - planeCut);
            const patchProfile = smoothstep(planeCut - 0.18 / l.width, planeCut + 0.12 / l.width, cDot);
            const indent = R * (excess * 0.88 + patchProfile * d * 0.18);
            vx -= l.lx * indent;
            vy -= l.ly * indent;
            vz -= l.lz * indent;
            netRadialFrac -= indent / R;
          }
        }

        // Volume-preserving toroidal bulge perpendicular to dent axis (rounded pillow profile, ~100% vol!)
        const perp = Math.sqrt(Math.max(0, 1.0 - cDot * cDot));
        const beltEnv = Math.exp(-Math.pow((cDot - 0.04) / 0.56, 2));
        const bulge = R * d * 0.31 * beltEnv * perp;
        if (bulge > 1e-5) {
          // Radial outward direction perpendicular to lobe axis
          const px = dx - cDot * l.lx;
          const py = dy - cDot * l.ly;
          const pz = dz - cDot * l.lz;
          const pLen = Math.hypot(px, py, pz) || 1.0;
          vx += (px / pLen) * bulge;
          vy += (py / pLen) * bulge;
          vz += (pz / pLen) * bulge;
          netRadialFrac += bulge / R;
        }

        // Subtle leather compression-rim pucker waves around the dent shoulder
        const rimEnv = Math.exp(-Math.pow((cDot - (0.82 - d * 0.8)) / 0.16, 2));
        if (rimEnv > 0.05) {
          const wrinkle = Math.sin((dx * 22 + dy * 27 + dz * 19) * 1.1) * R * d * 0.042 * rimEnv;
          vx += dx * wrinkle;
          vy += dy * wrinkle;
          vz += dz * wrinkle;
        }
      }

      // Gravity beanbag slump (static pancake settle + rounded lower belly!)
      if (this._floorSlump > 0.005) {
        const sAmp = this._floorSlump;
        const downDot = dx * downLx + dy * downLy + dz * downLz; // +1 at bottom, -1 at top
        const verticalSquash = (downDot > 0 ? downDot * 0.13 : downDot * 0.065) * sAmp * R;
        vx -= downLx * verticalSquash;
        vy -= downLy * verticalSquash;
        vz -= downLz * verticalSquash;

        const bellyEnv = Math.exp(-Math.pow((downDot - 0.24) / 0.52, 2));
        const px = dx - downDot * downLx;
        const py = dy - downDot * downLy;
        const pz = dz - downDot * downLz;
        const pLen = Math.hypot(px, py, pz) || 1.0;
        const bellyBulge = R * 0.105 * sAmp * bellyEnv * pLen;
        vx += (px / pLen) * bellyBulge;
        vy += (py / pLen) * bellyBulge;
        vz += (pz / pLen) * bellyBulge;
        netRadialFrac += (bellyBulge - verticalSquash) / R;
      }

      // Inertial fill-lag (subtle directional slosh during hard throw or slam stop)
      const lagDot = dx * lagLx + dy * lagLy + dz * lagLz;
      const lagWeight = 0.55 + 0.45 * (lagDot > 0 ? 1.0 : 0.3);
      vx += lagLx * lagWeight;
      vy += lagLy * lagWeight;
      vz += lagLz * lagWeight;

      // Exact world-space floor plane clamp (ZERO clipping through studio floor, true flat resting patch!)
      const wz = pos[2] + r20 * vx + r21 * vy + r22 * vz;
      const floorZ = 0.0015;
      if (wz < floorZ) {
        const lift = floorZ - wz;
        vx += r20 * lift;
        vy += r21 * lift;
        vz += r22 * lift;
        const wxRel = r00 * vx + r01 * vy + r02 * vz;
        const wyRel = r10 * vx + r11 * vy + r12 * vz;
        const hLen = Math.hypot(wxRel, wyRel);
        if (hLen > 0.01) {
          const spread = lift * 0.34;
          const sx = (wxRel / hLen) * spread;
          const sy = (wyRel / hLen) * spread;
          vx += r00 * sx + r10 * sy;
          vy += r01 * sx + r11 * sy;
          vz += r02 * sx + r12 * sy;
        }
        netRadialFrac -= lift / R;
        maxDepthFrac = Math.max(maxDepthFrac, lift / R);
      }

      out[o] = vx;
      out[o + 1] = vy;
      out[o + 2] = vz;
      strain[i] = clamp(netRadialFrac * 3.0, -1, 1);
    }

    syncTopologyGeometry(this.topo, out, strain, showHeatmap);
    this.mesh.position.set(pos[0], pos[1], pos[2]);
    this.mesh.quaternion.set(qx, qy, qz, qw);
    this.peakSquishCm = maxDepthFrac * R * 100.0;
    this.volumeRatio = this._computeVolumeRatio();
  }

  _computeVolumeRatio() {
    const pos = this.uniquePos;
    const tris = this.topo.uniqueTris;
    let v6 = 0;
    for (let i = 0; i < tris.length; i += 3) {
      const a = tris[i] * 3, b = tris[i + 1] * 3, c = tris[i + 2] * 3;
      const ax = pos[a], ay = pos[a + 1], az = pos[a + 2];
      const bx = pos[b], by = pos[b + 1], bz = pos[b + 2];
      const cx = pos[c], cy = pos[c + 1], cz = pos[c + 2];
      v6 += ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    }
    const v0 = (4 / 3) * Math.PI * this.radius * this.radius * this.radius;
    return Math.abs(v6 / 6.0) / Math.max(v0, 1e-9);
  }
}

// ============================================================================
// ENGINE 2 & 3: REAL-TIME XPBD SOFT-BODY BEANBAG SOLVER (Standalone & Hybrid!)
// 602 welded verts, 1200 tris: anisotropic stitched-leather stretch/compression,
// bending, exact tetrahedral volume preservation, viscoplastic granular-fill
// shape memory + internal-only Rayleigh damping + floor & capsule collisions!
// ============================================================================
export class XPBDBeanbagMedball {
  constructor(radius = 0.11, skinId = 'wallball_rust', subdiv = 10) {
    this.radius = radius;
    this.skinId = skinId;
    this.topo = buildCubeSphereTopology(subdiv, radius);
    const nU = this.topo.numUnique;

    this.restLocal = new Float32Array(nU * 3);   // original stitched organic local shape
    this.plasticLocal = new Float32Array(nU * 3); // viscoplastic crept rest shape (for slow dent memory!)
    this.x = new Float32Array(nU * 3);           // world positions
    this.xPrev = new Float32Array(nU * 3);
    this.v = new Float32Array(nU * 3);           // world velocities
    this.gradV = new Float32Array(nU * 3);       // signed volume gradient scratch
    this.strain = new Float32Array(nU);
    this.stretchRest = new Float32Array(this.topo.stretchEdges.length / 2);
    this.bendRest = new Float32Array(this.topo.bendEdges.length / 2);

    this.seamScale = 0.72;
    this.lumpScale = 0.55;
    this.squishiness = 0.78;
    this.slumpAmount = 0.65;
    this.memory = 0.72;
    this.bounciness = 0.06;
    this.mass = 1.0;

    // Extracted rigid orientation quaternion (for shape matching & hybrid coupling)
    this._q = new THREE.Quaternion();
    this._com = [0, 0, radius];
    this._vcm = [0, 0, 0];
    this._restVolume = 0;

    this.peakSquishCm = 0;
    this.volumeRatio = 1.0;
    this.contactImpulseEvent = null; // { type: 'floor'|'robot', speed, pos }

    this.material = makeMedballMaterial(skinId, 1.0);
    this.mesh = new THREE.Mesh(this.topo.geo, this.material);
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;

    this._wasOnFloor = false;
    this._wasOnRobot = false;

    this.rebuildRestShape();
    this.resetAt([0, 0, radius + 0.5], [0, 0, 0], [0, 0, 0]);
  }

  setSkin(skinId, massKg = 1.0, showHeatmap = false, wireframe = false) {
    this.skinId = skinId;
    this.mass = massKg;
    const oldMat = this.material;
    this.material = makeMedballMaterial(skinId, massKg, showHeatmap, wireframe);
    this.mesh.material = this.material;
    if (oldMat) oldMat.dispose();
    this.rebuildRestShape();
  }

  setRadius(radius) {
    const scale = radius / Math.max(this.radius, 0.01);
    this.radius = radius;
    this.topo.radius = radius;
    this.rebuildRestShape();
    // Scale current live mesh around COM so radius slider updates smoothly
    const [cx, cy, cz] = this._com;
    for (let i = 0; i < this.topo.numUnique; i++) {
      const o = i * 3;
      this.x[o] = cx + (this.x[o] - cx) * scale;
      this.x[o + 1] = cy + (this.x[o + 1] - cy) * scale;
      this.x[o + 2] = Math.max(0.002, cz + (this.x[o + 2] - cz) * scale);
    }
  }

  rebuildRestShape() {
    const dirs = this.topo.uniqueDirs;
    const nU = this.topo.numUnique;
    for (let i = 0; i < nU; i++) {
      const o = i * 3;
      const { radiusDelta } = evaluateOrganicShape(
        this.skinId,
        dirs[o], dirs[o + 1], dirs[o + 2],
        this.seamScale,
        this.lumpScale
      );
      const r = this.radius * (1.0 + radiusDelta);
      this.restLocal[o] = dirs[o] * r;
      this.restLocal[o + 1] = dirs[o + 1] * r;
      this.restLocal[o + 2] = dirs[o + 2] * r;
    }
    this.plasticLocal.set(this.restLocal);

    // Precompute rest edge lengths
    const se = this.topo.stretchEdges;
    for (let e = 0; e < se.length; e += 2) {
      const a = se[e] * 3, b = se[e + 1] * 3;
      this.stretchRest[e >> 1] = Math.hypot(
        this.restLocal[b] - this.restLocal[a],
        this.restLocal[b + 1] - this.restLocal[a + 1],
        this.restLocal[b + 2] - this.restLocal[a + 2]
      );
    }
    const be = this.topo.bendEdges;
    for (let e = 0; e < be.length; e += 2) {
      const a = be[e] * 3, b = be[e + 1] * 3;
      this.bendRest[e >> 1] = Math.hypot(
        this.restLocal[b] - this.restLocal[a],
        this.restLocal[b + 1] - this.restLocal[a + 1],
        this.restLocal[b + 2] - this.restLocal[a + 2]
      );
    }
    this._restVolume = this._signedVolume(this.restLocal, 0, 0, 0);
  }

  resetAt(pos, linVel = [0, 0, 0], angVel = [0, 0, 0], quatWxyz = [1, 0, 0, 0]) {
    const [qw, qx, qy, qz] = quatWxyz;
    this._q.set(qx, qy, qz, qw).normalize();
    const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
    const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
    const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

    this.plasticLocal.set(this.restLocal);
    const nU = this.topo.numUnique;
    for (let i = 0; i < nU; i++) {
      const o = i * 3;
      const lx = this.restLocal[o], ly = this.restLocal[o + 1], lz = this.restLocal[o + 2];
      const rx = r00 * lx + r01 * ly + r02 * lz;
      const ry = r10 * lx + r11 * ly + r12 * lz;
      const rz = r20 * lx + r21 * ly + r22 * lz;
      this.x[o] = pos[0] + rx;
      this.x[o + 1] = pos[1] + ry;
      this.x[o + 2] = pos[2] + rz;
      // v = linVel + angVel x r
      this.v[o] = linVel[0] + (angVel[1] * rz - angVel[2] * ry);
      this.v[o + 1] = linVel[1] + (angVel[2] * rx - angVel[0] * rz);
      this.v[o + 2] = linVel[2] + (angVel[0] * ry - angVel[1] * rx);
    }
    this.xPrev.set(this.x);
    this._com = [pos[0], pos[1], pos[2]];
    this._vcm = [linVel[0], linVel[1], linVel[2]];
    this._wasOnFloor = false;
    this._wasOnRobot = false;
    this.peakSquishCm = 0;
    this.volumeRatio = 1.0;
    this.syncVisual(false);
  }

  _signedVolume(posArr, cx, cy, cz) {
    const tris = this.topo.uniqueTris;
    let v6 = 0;
    for (let i = 0; i < tris.length; i += 3) {
      const a = tris[i] * 3, b = tris[i + 1] * 3, c = tris[i + 2] * 3;
      const ax = posArr[a] - cx, ay = posArr[a + 1] - cy, az = posArr[a + 2] - cz;
      const bx = posArr[b] - cx, by = posArr[b + 1] - cy, bz = posArr[b + 2] - cz;
      const cx0 = posArr[c] - cx, cy0 = posArr[c + 1] - cy, cz0 = posArr[c + 2] - cz;
      v6 += ax * (by * cz0 - bz * cy0) + ay * (bz * cx0 - bx * cz0) + az * (bx * cy0 - by * cx0);
    }
    return v6 / 6.0;
  }

  /**
   * Fast Mueller et al. (2016) iterative quaternion extraction for shape matching!
   * Finds rotation q minimizing sum_i |R(q) * rest_i - (x_i - com)|^2 in 4 tiny iterations.
   */
  _extractRotation(cx, cy, cz) {
    const nU = this.topo.numUnique;
    const x = this.x;
    const qRest = this.restLocal;
    // Covariance matrix A = sum_i (x_i - com) * rest_i^T (3x3)
    let a00 = 0, a01 = 0, a02 = 0;
    let a10 = 0, a11 = 0, a12 = 0;
    let a20 = 0, a21 = 0, a22 = 0;
    for (let i = 0; i < nU; i++) {
      const o = i * 3;
      const px = x[o] - cx, py = x[o + 1] - cy, pz = x[o + 2] - cz;
      const rx = qRest[o], ry = qRest[o + 1], rz = qRest[o + 2];
      a00 += px * rx; a01 += px * ry; a02 += px * rz;
      a10 += py * rx; a11 += py * ry; a12 += py * rz;
      a20 += pz * rx; a21 += pz * ry; a22 += pz * rz;
    }

    const q = this._q;
    for (let iter = 0; iter < 5; iter++) {
      const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
      // Columns of R(q)
      const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
      const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
      const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

      // omega = (r0 x a0 + r1 x a1 + r2 x a2) / (|r0.a0 + r1.a1 + r2.a2| + eps)
      const ox = (r10 * a20 - r20 * a10) + (r11 * a21 - r21 * a11) + (r12 * a22 - r22 * a12);
      const oy = (r20 * a00 - r00 * a20) + (r21 * a01 - r01 * a21) + (r22 * a02 - r02 * a22);
      const oz = (r00 * a10 - r10 * a00) + (r01 * a11 - r11 * a01) + (r02 * a12 - r12 * a02);
      const denom = Math.abs(
        (r00 * a00 + r10 * a10 + r20 * a20) +
        (r01 * a01 + r11 * a11 + r21 * a21) +
        (r02 * a02 + r12 * a12 + r22 * a22)
      ) + 1e-9;

      const wx = ox / denom, wy = oy / denom, wz = oz / denom;
      const wLen = Math.hypot(wx, wy, wz);
      if (wLen < 1e-5) break;
      const half = 0.5 * Math.min(wLen, 0.7);
      const s = Math.sin(half) / wLen;
      const c = Math.cos(half);
      // q = dq * q
      const dqx = wx * s, dqy = wy * s, dqz = wz * s, dqw = c;
      const nx = dqw * qx + dqx * qw + dqy * qz - dqz * qy;
      const ny = dqw * qy - dqx * qz + dqy * qw + dqz * qx;
      const nz = dqw * qz + dqx * qy - dqy * qx + dqz * qw;
      const nw = dqw * qw - dqx * qx - dqy * qy - dqz * qz;
      const nl = Math.hypot(nx, ny, nz, nw) || 1.0;
      q.set(nx / nl, ny / nl, nz / nl, nw / nl);
    }
  }

  /**
   * Step XPBD soft-body beanbag physics!
   * @param {number} dt - frame timestep in seconds
   * @param {Array} capsules - obstacle capsules [{ ax,ay,az, bx,by,bz, r }] (e.g. G1 torso/pelvis/legs)
   * @param {object|null} hybridCore - if provided: { pos:[x,y,z], quatWxyz:[w,x,y,z], vel:[vx,vy,vz] } from MuJoCo
   * @param {object} opts - { showHeatmap }
   */
  step(dt, capsules = [], hybridCore = null, opts = {}) {
    if (dt <= 1e-6) return;
    const nU = this.topo.numUnique;
    const x = this.x;
    const xPrev = this.xPrev;
    const v = this.v;
    const se = this.topo.stretchEdges;
    const sr = this.stretchRest;
    const be = this.topo.bendEdges;
    const br = this.bendRest;
    const tris = this.topo.uniqueTris;

    const substeps = 4;
    const h = Math.min(dt, 0.033) / substeps;
    const invH = 1.0 / h;
    const invH2 = invH * invH;

    // Map user-friendly sliders to physical XPBD compliances & granular damping!
    const sq = this.squishiness;
    const sl = this.slumpAmount;
    const mem = this.memory;
    const bnc = this.bounciness;
    const R = this.radius;

    // Anisotropic stitched leather: VERY stiff under stretch, noticeably softer under compression (creases!)
    const alphaStretch = (0.000014 + 0.000045 * sq) * invH2;
    const alphaCompress = (0.00024 + 0.0018 * sq) * invH2;
    const alphaBend = (0.0012 + 0.0095 * sq) * invH2;
    // Tight volume conservation so impacts push the perpendicular belly outward cleanly (stays ~93-101%)!
    const alphaVol = (0.00000015 + 0.00000095 * sq) * invH2;

    // Slightly under-filled volume when slump is high -> authentic slouchy beanbag feel without collapsing!
    const fillRatio = 1.0 - 0.045 * sl * (0.4 + 0.6 * sq);
    const targetVol = this._restVolume * fillRatio;

    // Healthy plump beanbag shape stiffness (supports its own weight as ~86% tall plump bag, squishes deeply on slam!)
    const shapePull = (0.068 + 0.135 * (1.0 - sq) * (1.0 - 0.30 * sl)) * (h / 0.0042);
    // Viscoplastic creep rates: impact dents imprint into plasticLocal (strictly bounded!) and slowly relax!
    const plasticImprint = 0.06 + 0.20 * mem;
    const plasticRecover = (1.0 - Math.exp(-h / (0.08 + 0.42 * mem * mem)));
    const maxPlasticDev = R * (0.08 + 0.10 * sq);
    // Internal granular-fill damping (kills balloon bounce-back without slowing ballistic flight!)
    const internalDamp = Math.exp(-(16.0 + 40.0 * (1.0 - bnc) + 28.0 * mem) * h);
    const floorFriction = 0.74 + 0.22 * (1.0 - bnc); // strong dead-blow friction on concrete

    let hitFloorSpeed = 0;
    let hitRobotSpeed = 0;
    let anyFloorNow = false;
    let anyRobotNow = false;
    let robotHitPos = null;

    const floorZ = 0.002;
    const resolveCollisions = (applyFriction, trackSpeed) => {
      for (let i = 0; i < nU; i++) {
        const o = i * 3;
        let px = x[o], py = x[o + 1], pz = x[o + 2];

        // Floor collision + heavy dead-blow Coulomb friction
        if (pz < floorZ) {
          anyFloorNow = true;
          if (trackSpeed) {
            const vn = (pz - xPrev[o + 2]) * invH;
            if (-vn > hitFloorSpeed) hitFloorSpeed = -vn;
          }
          pz = floorZ;
          if (applyFriction) {
            px -= (px - xPrev[o]) * floorFriction;
            py -= (py - xPrev[o + 1]) * floorFriction;
          }
        }

        // Obstacle capsules (G1 torso, pelvis, thighs, knees, shins!)
        for (let ci = 0; ci < capsules.length; ci++) {
          const cap = capsules[ci];
          const abx = cap.bx - cap.ax, aby = cap.by - cap.ay, abz = cap.bz - cap.az;
          const abLen2 = abx * abx + aby * aby + abz * abz;
          let tCap = 0;
          if (abLen2 > 1e-8) {
            tCap = clamp(((px - cap.ax) * abx + (py - cap.ay) * aby + (pz - cap.az) * abz) / abLen2, 0, 1);
          }
          const qx = cap.ax + abx * tCap;
          const qy = cap.ay + aby * tCap;
          const qz = cap.az + abz * tCap;
          const dx = px - qx, dy = py - qy, dz = pz - qz;
          const d2 = dx * dx + dy * dy + dz * dz;
          const minR = cap.r;
          if (d2 < minR * minR && d2 > 1e-10) {
            anyRobotNow = true;
            const d = Math.sqrt(d2);
            const nx = dx / d, ny = dy / d, nz = dz / d;
            const pen = minR - d;
            if (trackSpeed) {
              const vRelN = ((px - xPrev[o]) * nx + (py - xPrev[o + 1]) * ny + (pz - xPrev[o + 2]) * nz) * invH;
              if (-vRelN > hitRobotSpeed) {
                hitRobotSpeed = -vRelN;
                robotHitPos = [px, py, pz];
              }
            }
            px += nx * pen;
            py += ny * pen;
            pz += nz * pen;
            if (applyFriction) {
              const mvx = px - xPrev[o], mvy = py - xPrev[o + 1], mvz = pz - xPrev[o + 2];
              const mn = mvx * nx + mvy * ny + mvz * nz;
              px -= (mvx - mn * nx) * 0.64;
              py -= (mvy - mn * ny) * 0.64;
              pz -= (mvz - mn * nz) * 0.64;
            }
          }
        }

        x[o] = px; x[o + 1] = py; x[o + 2] = pz;
      }
    };

    for (let sub = 0; sub < substeps; sub++) {
      // 1. Save previous positions & integrate external forces
      for (let i = 0; i < nU; i++) {
        const o = i * 3;
        xPrev[o] = x[o];
        xPrev[o + 1] = x[o + 1];
        xPrev[o + 2] = x[o + 2];

        if (hybridCore) {
          v[o + 2] -= 3.0 * sl * h;
        } else {
          v[o + 2] -= 9.81 * h;
        }
        x[o] += v[o] * h;
        x[o + 1] += v[o + 1] * h;
        x[o + 2] += v[o + 2] * h;
      }

      // 2. Primary collision pass BEFORE volume & stretch so impacts immediately push perpendicular belly outward!
      resolveCollisions(true, true);

      // Compute COM
      let cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < nU; i++) {
        const o = i * 3;
        cx += x[o]; cy += x[o + 1]; cz += x[o + 2];
      }
      cx /= nU; cy /= nU; cz /= nU;

      // 3. Soft shape-matching / hybrid core tether (with clean bounded resting floor slump!)
      const floorProx = smoothstep(R * 1.18, R * 0.88, cz);
      const restSlump = floorProx * sl;

      if (hybridCore) {
        const [tx, ty, tz] = hybridCore.pos;
        const [qw, qx, qy, qz] = hybridCore.quatWxyz;
        const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
        const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
        const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

        const comGain = 0.62;
        const dxC = (tx - cx) * comGain;
        const dyC = (ty - cy) * comGain;
        const dzC = (tz - cz) * comGain;
        const skinTether = 0.055 + 0.11 * (1.0 - sq);
        for (let i = 0; i < nU; i++) {
          const o = i * 3;
          x[o] += dxC;
          x[o + 1] += dyC;
          x[o + 2] += dzC;
          const lx = this.plasticLocal[o], ly = this.plasticLocal[o + 1], lz = this.plasticLocal[o + 2];
          let rx = r00 * lx + r01 * ly + r02 * lz;
          let ry = r10 * lx + r11 * ly + r12 * lz;
          let rz = r20 * lx + r21 * ly + r22 * lz;
          if (restSlump > 0.01) {
            // Bounded natural resting beanbag silhouette (slightly wider lower belly, flat bottom!)
            const u = clamp(-rz / R, -1, 1); // +1 bottom, -1 top
            const belly = 1.0 + restSlump * 0.11 * Math.exp(-Math.pow((u - 0.25) / 0.52, 2));
            rx *= belly;
            ry *= belly;
            rz *= (1.0 - restSlump * 0.10);
          }
          x[o] += (tx + rx - x[o]) * skinTether;
          x[o + 1] += (ty + ry - x[o + 1]) * skinTether;
          x[o + 2] += (tz + rz - x[o + 2]) * skinTether;
        }
        cx = tx; cy = ty; cz = tz;
        this._q.set(qx, qy, qz, qw);
      } else {
        this._extractRotation(cx, cy, cz);
        const q = this._q;
        const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
        const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
        const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
        const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

        // Keep resting COM from sinking past natural 14% beanbag sag
        const minRestComZ = R * (0.93 - 0.10 * sl);
        const czGoal = anyFloorNow ? Math.max(cz, minRestComZ) : cz;

        for (let i = 0; i < nU; i++) {
          const o = i * 3;
          const lx = this.plasticLocal[o], ly = this.plasticLocal[o + 1], lz = this.plasticLocal[o + 2];
          let rx = r00 * lx + r01 * ly + r02 * lz;
          let ry = r10 * lx + r11 * ly + r12 * lz;
          let rz = r20 * lx + r21 * ly + r22 * lz;
          if (restSlump > 0.01) {
            const u = clamp(-rz / R, -1, 1);
            const belly = 1.0 + restSlump * 0.12 * Math.exp(-Math.pow((u - 0.25) / 0.52, 2));
            rx *= belly;
            ry *= belly;
            rz *= (1.0 - restSlump * 0.11);
          }
          x[o] += (cx + rx - x[o]) * shapePull;
          x[o + 1] += (cy + ry - x[o + 1]) * shapePull;
          x[o + 2] += (czGoal + rz - x[o + 2]) * shapePull;
        }
      }

      // 4. Anisotropic stitched-leather stretch/compress + 2-hop bending constraints
      for (let e = 0; e < se.length; e += 2) {
        const a = se[e] * 3, b = se[e + 1] * 3;
        const dx = x[b] - x[a], dy = x[b + 1] - x[a + 1], dz = x[b + 2] - x[a + 2];
        const len = Math.hypot(dx, dy, dz);
        if (len < 1e-6) continue;
        const C = len - sr[e >> 1];
        const alpha = C > 0 ? alphaStretch : alphaCompress;
        const corr = (0.5 * C) / (1.0 + alpha) / len;
        const px = dx * corr, py = dy * corr, pz = dz * corr;
        x[a] += px; x[a + 1] += py; x[a + 2] += pz;
        x[b] -= px; x[b + 1] -= py; x[b + 2] -= pz;
      }

      for (let e = 0; e < be.length; e += 2) {
        const a = be[e] * 3, b = be[e + 1] * 3;
        const dx = x[b] - x[a], dy = x[b + 1] - x[a + 1], dz = x[b + 2] - x[a + 2];
        const len = Math.hypot(dx, dy, dz);
        if (len < 1e-6) continue;
        const C = len - br[e >> 1];
        const corr = (0.5 * C) / (1.0 + alphaBend) / len;
        const px = dx * corr, py = dy * corr, pz = dz * corr;
        x[a] += px; x[a + 1] += py; x[a + 2] += pz;
        x[b] -= px; x[b + 1] -= py; x[b + 2] -= pz;
      }

      // 5. Exact tetrahedral signed-volume preservation (runs AFTER collisions -> plump Poisson belly!)
      const gradV = this.gradV;
      gradV.fill(0);
      let v6 = 0;
      for (let i = 0; i < tris.length; i += 3) {
        const ia = tris[i] * 3, ib = tris[i + 1] * 3, ic = tris[i + 2] * 3;
        const ax = x[ia] - cx, ay = x[ia + 1] - cy, az = x[ia + 2] - cz;
        const bx = x[ib] - cx, by = x[ib + 1] - cy, bz = x[ib + 2] - cz;
        const cx0 = x[ic] - cx, cy0 = x[ic + 1] - cy, cz0 = x[ic + 2] - cz;
        const bcx = by * cz0 - bz * cy0, bcy = bz * cx0 - bx * cz0, bcz = bx * cy0 - by * cx0;
        const cax = cy0 * az - cz0 * ay, cay = cz0 * ax - cx0 * az, caz = cx0 * ay - cy0 * ax;
        const abx = ay * bz - az * by, aby = az * bx - ax * bz, abz = ax * by - ay * bx;
        v6 += ax * bcx + ay * bcy + az * bcz;
        gradV[ia] += bcx; gradV[ia + 1] += bcy; gradV[ia + 2] += bcz;
        gradV[ib] += cax; gradV[ib + 1] += cay; gradV[ib + 2] += caz;
        gradV[ic] += abx; gradV[ic + 1] += aby; gradV[ic + 2] += abz;
      }
      const vol = v6 / 6.0;
      let sumGrad2 = 0;
      for (let i = 0; i < nU * 3; i++) {
        gradV[i] /= 6.0;
        sumGrad2 += gradV[i] * gradV[i];
      }
      const cVol = vol - targetVol;
      if (sumGrad2 > 1e-12) {
        const lambda = -cVol / (sumGrad2 + alphaVol);
        for (let i = 0; i < nU * 3; i++) {
          x[i] += lambda * gradV[i];
        }
      }

      // 6. Final non-penetration clamp so volume expansion never pushes vertices into floor or robot!
      resolveCollisions(false, false);

      // 7. Derive velocities + rigid/non-rigid decomposition + granular internal damping!
      let vxSum = 0, vySum = 0, vzSum = 0;
      cx = 0; cy = 0; cz = 0;
      for (let i = 0; i < nU; i++) {
        const o = i * 3;
        v[o] = (x[o] - xPrev[o]) * invH;
        v[o + 1] = (x[o + 1] - xPrev[o + 1]) * invH;
        v[o + 2] = (x[o + 2] - xPrev[o + 2]) * invH;
        vxSum += v[o]; vySum += v[o + 1]; vzSum += v[o + 2];
        cx += x[o]; cy += x[o + 1]; cz += x[o + 2];
      }
      cx /= nU; cy /= nU; cz /= nU;
      const vcmx = vxSum / nU, vcmy = vySum / nU, vcmz = vzSum / nU;

      let lx = 0, ly = 0, lz = 0, iSum = 1e-6;
      for (let i = 0; i < nU; i++) {
        const o = i * 3;
        const rx = x[o] - cx, ry = x[o + 1] - cy, rz = x[o + 2] - cz;
        const dvx = v[o] - vcmx, dvy = v[o + 1] - vcmy, dvz = v[o + 2] - vcmz;
        lx += ry * dvz - rz * dvy;
        ly += rz * dvx - rx * dvz;
        lz += rx * dvy - ry * dvx;
        iSum += rx * rx + ry * ry + rz * rz;
      }
      const spinDamp = anyFloorNow ? Math.exp(-(7.0 + 8.5 * (1 - bnc)) * h) : Math.exp(-0.4 * h);
      const wx = (lx / iSum) * spinDamp;
      const wy = (ly / iSum) * spinDamp;
      const wz = (lz / iSum) * spinDamp;

      for (let i = 0; i < nU; i++) {
        const o = i * 3;
        const rx = x[o] - cx, ry = x[o + 1] - cy, rz = x[o + 2] - cz;
        const vRigX = vcmx + (wy * rz - wz * ry);
        const vRigY = vcmy + (wz * rx - wx * rz);
        const vRigZ = vcmz + (wx * ry - wy * rx);
        v[o] = vRigX + (v[o] - vRigX) * internalDamp;
        v[o + 1] = vRigY + (v[o + 1] - vRigY) * internalDamp;
        v[o + 2] = vRigZ + (v[o + 2] - vRigZ) * internalDamp;
      }

      // 8. Impact-only bounded viscoplastic dent memory (NEVER ratchets down under static resting gravity!)
      const q = this._q;
      const qx = q.x, qy = q.y, qz = q.z, qw = q.w;
      const r00 = 1 - 2 * (qy * qy + qz * qz), r01 = 2 * (qx * qy - qw * qz), r02 = 2 * (qx * qz + qw * qy);
      const r10 = 2 * (qx * qy + qw * qz), r11 = 1 - 2 * (qx * qx + qz * qz), r12 = 2 * (qy * qz - qw * qx);
      const r20 = 2 * (qx * qz - qw * qy), r21 = 2 * (qy * qz + qw * qx), r22 = 1 - 2 * (qx * qx + qy * qy);

      const impactActivity = Math.max(hitFloorSpeed, hitRobotSpeed);
      const imprintK = impactActivity > 0.30 ? plasticImprint * clamp((impactActivity - 0.30) / 2.2, 0.1, 1.0) * 0.25 : 0.0;
      for (let i = 0; i < nU; i++) {
        const o = i * 3;
        if (imprintK > 0) {
          const dx = x[o] - cx, dy = x[o + 1] - cy, dz = x[o + 2] - cz;
          const locX = r00 * dx + r10 * dy + r20 * dz;
          const locY = r01 * dx + r11 * dy + r21 * dz;
          const locZ = r02 * dx + r12 * dy + r22 * dz;
          this.plasticLocal[o] += (locX - this.plasticLocal[o]) * imprintK;
          this.plasticLocal[o + 1] += (locY - this.plasticLocal[o + 1]) * imprintK;
          this.plasticLocal[o + 2] += (locZ - this.plasticLocal[o + 2]) * imprintK;
        }
        // Recover back toward original stitched restLocal
        this.plasticLocal[o] += (this.restLocal[o] - this.plasticLocal[o]) * plasticRecover;
        this.plasticLocal[o + 1] += (this.restLocal[o + 1] - this.plasticLocal[o + 1]) * plasticRecover;
        this.plasticLocal[o + 2] += (this.restLocal[o + 2] - this.plasticLocal[o + 2]) * plasticRecover;

        // Hard safety clamp on plastic drift from restLocal (guarantees zero permanent gumdrop collapse!)
        const dpx = this.plasticLocal[o] - this.restLocal[o];
        const dpy = this.plasticLocal[o + 1] - this.restLocal[o + 1];
        const dpz = this.plasticLocal[o + 2] - this.restLocal[o + 2];
        const dpLen = Math.hypot(dpx, dpy, dpz);
        if (dpLen > maxPlasticDev) {
          const sc = maxPlasticDev / dpLen;
          this.plasticLocal[o] = this.restLocal[o] + dpx * sc;
          this.plasticLocal[o + 1] = this.restLocal[o + 1] + dpy * sc;
          this.plasticLocal[o + 2] = this.restLocal[o + 2] + dpz * sc;
        }
      }

      this._com[0] = cx; this._com[1] = cy; this._com[2] = cz;
      this._vcm[0] = vcmx; this._vcm[1] = vcmy; this._vcm[2] = vcmz;
    }

    // Contact audio trigger detection
    this.contactImpulseEvent = null;
    if (anyRobotNow && !this._wasOnRobot && hitRobotSpeed > 0.6) {
      this.contactImpulseEvent = { type: 'robot', speed: hitRobotSpeed, pos: robotHitPos || this._com.slice() };
    } else if (anyFloorNow && !this._wasOnFloor && hitFloorSpeed > 0.55) {
      this.contactImpulseEvent = { type: 'floor', speed: hitFloorSpeed, pos: this._com.slice() };
    }
    this._wasOnFloor = anyFloorNow;
    this._wasOnRobot = anyRobotNow;

    // Measure live radial strain & peak squish for telemetry/heatmap
    const [cx, cy, cz] = this._com;
    let maxSquish = 0;
    for (let i = 0; i < nU; i++) {
      const o = i * 3;
      const dist = Math.hypot(x[o] - cx, x[o + 1] - cy, x[o + 2] - cz);
      const restDist = Math.hypot(this.restLocal[o], this.restLocal[o + 1], this.restLocal[o + 2]);
      const diff = dist - restDist; // negative = indented, positive = bulged
      if (-diff > maxSquish) maxSquish = -diff;
      this.strain[i] = clamp((diff / this.radius) * 3.8, -1, 1);
    }
    this.peakSquishCm = maxSquish * 100.0;
    this.volumeRatio = this._signedVolume(this.x, cx, cy, cz) / Math.max(this._restVolume, 1e-9);

    this.syncVisual(Boolean(opts.showHeatmap));
  }

  syncVisual(showHeatmap = false) {
    // XPBD positions are already in world space -> keep mesh transform identity
    this.mesh.position.set(0, 0, 0);
    this.mesh.quaternion.identity();
    syncTopologyGeometry(this.topo, this.x, this.strain, showHeatmap);
  }
}

// ============================================================================
// BEANBAGGY FOLEY SOUND SYNTH (Dead-blow leather thud + internal sand shift!)
// ============================================================================
export class BeanbagSoundSynth {
  constructor() {
    this.ctx = null;
    this.enabled = true;
    this._noiseBuf = null;
  }

  unlock() {
    if (!this.enabled) return;
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      this.ctx = new AC();
      // 1-second pink-ish filtered noise buffer for leather slap + granular sand shift
      const sr = this.ctx.sampleRate;
      const buf = this.ctx.createBuffer(1, sr, sr);
      const d = buf.getChannelData(0);
      let b0 = 0, b1 = 0, b2 = 0;
      for (let i = 0; i < sr; i++) {
        const w = Math.random() * 2 - 1;
        b0 = 0.997 * b0 + w * 0.029;
        b1 = 0.985 * b1 + w * 0.032;
        b2 = 0.950 * b2 + w * 0.048;
        d[i] = clamp((b0 + b1 + b2 + w * 0.18) * 1.4, -1, 1);
      }
      this._noiseBuf = buf;
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
  }

  playThrow(mass = 1.0) {
    if (!this.enabled || !this.ctx || !this._noiseBuf) return;
    const now = this.ctx.currentTime;
    const src = this.ctx.createBufferSource();
    src.buffer = this._noiseBuf;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(190, now);
    bp.frequency.exponentialRampToValueAtTime(340, now + 0.08);
    bp.frequency.exponentialRampToValueAtTime(130, now + 0.22);
    bp.Q.value = 1.4;
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(0.18 * clamp(0.75 + mass * 0.12, 0.7, 1.3), now + 0.06);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.23);
    src.connect(bp); bp.connect(g); g.connect(this.ctx.destination);
    src.start(now, Math.random() * 0.5, 0.25);
  }

  /**
   * @param {'floor'|'robot'} surface
   * @param {number} intensity 0.15..1.0
   * @param {number} mass kg
   * @param {boolean} isBeachball - if true, plays hollow bouncy vinyl beachball boing for A/B contrast!
   */
  playImpact(surface = 'floor', intensity = 0.8, mass = 1.0, isBeachball = false) {
    if (!this.enabled || !this.ctx || !this._noiseBuf) return;
    const now = this.ctx.currentTime;
    const inten = clamp(intensity, 0.15, 1.0);
    const massPitch = Math.pow(1.4 / clamp(mass, 0.3, 4.5), 0.26);

    if (isBeachball) {
      // Hollow bouncy rubber/vinyl "PONG!" for A/B contrast
      const osc = this.ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(195, now);
      osc.frequency.exponentialRampToValueAtTime(142, now + 0.13);
      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.0001, now);
      g.gain.linearRampToValueAtTime(0.28 * inten, now + 0.003);
      g.gain.exponentialRampToValueAtTime(0.0005, now + 0.16);
      osc.connect(g); g.connect(this.ctx.destination);
      osc.start(now); osc.stop(now + 0.18);
      return;
    }

    // 1. Dead-blow heavy low-end THUD (rapidly damped, zero hollow ring!)
    const thud = this.ctx.createOscillator();
    thud.type = 'sine';
    const f0 = (surface === 'robot' ? 76 : 68) * massPitch;
    const f1 = Math.max(26, 32 * massPitch);
    thud.frequency.setValueAtTime(f0, now);
    thud.frequency.exponentialRampToValueAtTime(f1, now + 0.055);
    const gThud = this.ctx.createGain();
    gThud.gain.setValueAtTime(0.0001, now);
    gThud.gain.linearRampToValueAtTime(0.52 * inten, now + 0.004);
    gThud.gain.exponentialRampToValueAtTime(0.0006, now + 0.14 + 0.04 * inten);
    thud.connect(gThud); gThud.connect(this.ctx.destination);
    thud.start(now); thud.stop(now + 0.20);

    // 2. Heavy matte leather/vinyl contact slap (warm dull mid-low punch)
    const slap = this.ctx.createBufferSource();
    slap.buffer = this._noiseBuf;
    const slapF = this.ctx.createBiquadFilter();
    slapF.type = 'bandpass';
    slapF.frequency.value = (surface === 'robot' ? 310 : 240) * massPitch;
    slapF.Q.value = 0.85;
    const gSlap = this.ctx.createGain();
    gSlap.gain.setValueAtTime(0.0001, now);
    gSlap.gain.linearRampToValueAtTime(0.46 * inten, now + 0.0025);
    gSlap.gain.exponentialRampToValueAtTime(0.0006, now + 0.055);
    slap.connect(slapF); slapF.connect(gSlap); gSlap.connect(this.ctx.destination);
    slap.start(now, Math.random() * 0.5, 0.07);

    // 3. Signature BEANBAG GRANULAR FILL SHIFT ("shhk" of internal sand/crumb rubber settling!)
    const sand = this.ctx.createBufferSource();
    sand.buffer = this._noiseBuf;
    const sandF = this.ctx.createBiquadFilter();
    sandF.type = 'bandpass';
    sandF.frequency.setValueAtTime(1650, now + 0.005);
    sandF.frequency.exponentialRampToValueAtTime(920, now + 0.085);
    sandF.Q.value = 1.6;
    const gSand = this.ctx.createGain();
    gSand.gain.setValueAtTime(0.0001, now);
    gSand.gain.linearRampToValueAtTime(0.11 * inten, now + 0.012);
    gSand.gain.exponentialRampToValueAtTime(0.0005, now + 0.095);
    sand.connect(sandF); sandF.connect(gSand); gSand.connect(this.ctx.destination);
    sand.start(now + 0.004, Math.random() * 0.5, 0.11);

    // 4. Supporting metallic chassis clunk when hitting G1 robot
    if (surface === 'robot') {
      const clunk = this.ctx.createOscillator();
      clunk.type = 'triangle';
      clunk.frequency.setValueAtTime(215 + Math.random() * 25, now);
      clunk.frequency.exponentialRampToValueAtTime(148, now + 0.065);
      const gClunk = this.ctx.createGain();
      gClunk.gain.setValueAtTime(0.0001, now);
      gClunk.gain.linearRampToValueAtTime(0.18 * inten, now + 0.002);
      gClunk.gain.exponentialRampToValueAtTime(0.0005, now + 0.085);
      clunk.connect(gClunk); gClunk.connect(this.ctx.destination);
      clunk.start(now); clunk.stop(now + 0.10);
    }
  }
}
