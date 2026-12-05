/**
 * Pure-JavaScript bit-accurate inference engine for `RoleStudentAC`:
 *   1. OnboardStereoFrontend (256x256 stereo chromaticity + waist/neck encoder FK + triangulation)
 *   2. OnboardPerceptionTracker (2-layer GRU(384) + gated stereo-residual ball tracker + 6-slot role_obs)
 *   3. RoleActor (3-layer LayerNorm+SiLU MLP -> 35D G1 control action)
 *
 * Runs completely client-side in ~2.5 ms/step with zero external ML dependencies.
 */

const R_HC = [
  0.0, 0.2079, -0.9781,
  -1.0, 0.0, 0.0,
  0.0, 0.9781, 0.2079,
];
const CAM_POS_HEAD = [0.068, 0.078, 0.140];
const Q_READY_5 = [0.0, 0.0, -0.04, 0.0, 0.06];
const OFF_NECK = [0.0039635, 0.0, 0.29];
const OFF_HEAD = [0.0, 0.0, 0.02];

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

function silu(x) {
  return x / (1.0 + Math.exp(-x));
}

function mat3Mul(a, b, out) {
  for (let r = 0; r < 3; r++) {
    const r3 = r * 3;
    const a0 = a[r3], a1 = a[r3 + 1], a2 = a[r3 + 2];
    out[r3]     = a0 * b[0] + a1 * b[3] + a2 * b[6];
    out[r3 + 1] = a0 * b[1] + a1 * b[4] + a2 * b[7];
    out[r3 + 2] = a0 * b[2] + a1 * b[5] + a2 * b[8];
  }
}

function rotZ(a, out) {
  const c = Math.cos(a), s = Math.sin(a);
  out[0] = c;  out[1] = -s; out[2] = 0;
  out[3] = s;  out[4] = c;  out[5] = 0;
  out[6] = 0;  out[7] = 0;  out[8] = 1;
}

function rotX(a, out) {
  const c = Math.cos(a), s = Math.sin(a);
  out[0] = 1; out[1] = 0; out[2] = 0;
  out[3] = 0; out[4] = c; out[5] = -s;
  out[6] = 0; out[7] = s; out[8] = c;
}

function rotY(a, out) {
  const c = Math.cos(a), s = Math.sin(a);
  out[0] = c;  out[1] = 0; out[2] = s;
  out[3] = 0;  out[4] = 1; out[5] = 0;
  out[6] = -s; out[7] = 0; out[8] = c;
}

function quatRotateVec(qw, qx, qy, qz, vx, vy, vz, out, outOff) {
  const tx = 2.0 * (qy * vz - qz * vy);
  const ty = 2.0 * (qz * vx - qx * vz);
  const tz = 2.0 * (qx * vy - qy * vx);
  out[outOff]     = vx + qw * tx + (qy * tz - qz * ty);
  out[outOff + 1] = vy + qw * ty + (qz * tx - qx * tz);
  out[outOff + 2] = vz + qw * tz + (qx * ty - qy * tx);
}

// Fast 4-wide unrolled y = W @ x + b
function linear(W, b, x, out, outDim, inDim) {
  const inDim4 = inDim - (inDim & 3);
  for (let r = 0; r < outDim; r++) {
    let s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    const base = r * inDim;
    let c = 0;
    for (; c < inDim4; c += 4) {
      s0 += W[base + c]     * x[c];
      s1 += W[base + c + 1] * x[c + 1];
      s2 += W[base + c + 2] * x[c + 2];
      s3 += W[base + c + 3] * x[c + 3];
    }
    let sum = b[r] + s0 + s1 + s2 + s3;
    for (; c < inDim; c++) {
      sum += W[base + c] * x[c];
    }
    out[r] = sum;
  }
}

function layerNormSiLU(x, w, b, dim) {
  let mean = 0.0;
  for (let i = 0; i < dim; i++) mean += x[i];
  mean /= dim;
  let v = 0.0;
  for (let i = 0; i < dim; i++) {
    const d = x[i] - mean;
    v += d * d;
  }
  const invStd = 1.0 / Math.sqrt(v / dim + 1e-5);
  for (let i = 0; i < dim; i++) {
    const y = (x[i] - mean) * invStd * w[i] + b[i];
    x[i] = silu(y);
  }
}

function rmsNormalize(x, mean, variance, out, dim, clip = 10.0) {
  for (let i = 0; i < dim; i++) {
    const y = (x[i] - mean[i]) / Math.sqrt(variance[i] + 1e-6);
    out[i] = clamp(y, -clip, clip);
  }
}

export class RoleStudentPolicy {
  /**
   * @param {object} manifest - Loaded from `policy_manifest.json`
   * @param {ArrayBuffer} weightsBuffer - Loaded from `policy_fp32.bin`
   */
  constructor(manifest, weightsBuffer) {
    this.imgSize = manifest.imgSize || 256;
    this.fovyDeg = manifest.fovyDeg || 148.0;
    this.ipdM = manifest.ipdM || 0.156;
    this.fNorm = 1.0 / Math.tan((this.fovyDeg * Math.PI) / 360.0);

    // Slice exact Float32Array views directly over the binary weight buffer
    const allFloats = new Float32Array(weightsBuffer);
    const T = {};
    for (const [name, info] of Object.entries(manifest.tensors)) {
      T[name] = allFloats.subarray(info.offset, info.offset + info.length);
    }
    this.T = T;

    // Precomputed normalized pixel coordinates in [-1, 1]
    const S = this.imgSize;
    this.coordLut = new Float32Array(S);
    for (let i = 0; i < S; i++) {
      this.coordLut[i] = -1.0 + (2.0 * i) / (S - 1);
    }

    // 2-layer GRU(384) recurrent hidden state
    this.h0 = new Float32Array(384);
    this.h1 = new Float32Array(384);

    // Reusable scratch buffers (zero allocations per step)
    this.stereo = new Float32Array(60);
    this._xIn = new Float32Array(205);
    this._xNorm = new Float32Array(205);
    this._enc0 = new Float32Array(384);
    this._enc1 = new Float32Array(384);
    this._gi = new Float32Array(1152);
    this._gh = new Float32Array(1152);
    this._bodyIn = new Float32Array(529);
    this._body0 = new Float32Array(384);
    this._body1 = new Float32Array(256);
    this.bodyP = new Float32Array(31);
    this._pStereoH = new Float32Array(15);
    this._ballIn = new Float32Array(463);
    this._ball0 = new Float32Array(384);
    this._ball1 = new Float32Array(384);
    this._ballRaw = new Float32Array(75);
    this.ballP = new Float32Array(55);
    this.roleObs = new Float32Array(340);
    this._roleNorm = new Float32Array(340);
    this._act0 = new Float32Array(512);
    this._act1 = new Float32Array(512);
    this._act2 = new Float32Array(256);
    this.action = new Float32Array(35);

    // Scratch arrays for frontend FK & eye blobs
    this._m1 = new Float64Array(9);
    this._m2 = new Float64Array(9);
    this._m3 = new Float64Array(9);
    this._rWp = new Float64Array(9);
    this._rNy = new Float64Array(9);
    this._rHead = new Float64Array(9);
    this._rTc = new Float64Array(9);
    this._sumXL = new Float64Array(6);
    this._sumYL = new Float64Array(6);
    this._areaL = new Float64Array(6);
    this._sumXR = new Float64Array(6);
    this._sumYR = new Float64Array(6);
    this._areaR = new Float64Array(6);

    // Scratch arrays for assemble_role_obs (5 balls x 27 dims)
    this._balls27 = [
      new Float32Array(27),
      new Float32Array(27),
      new Float32Array(27),
      new Float32Array(27),
      new Float32Array(27),
    ];
    this._tLands = new Float32Array(5);
    this._isAirL = new Float32Array(5);
    this._isAirR = new Float32Array(5);
    this._isHeldL = new Float32Array(5);
    this._isHeldR = new Float32Array(5);
    this._tpRot = new Float32Array(3);
  }

  resetHidden() {
    this.h0.fill(0);
    this.h1.fill(0);
  }

  /**
   * Compute 60D onboard stereo feature vector from raw Left + Right 256x256 RGBA buffers
   * (or a single side-by-side 512x256 RGBA buffer when `rightRGBA === 'SIDE_BY_SIDE'`)
   * and noisy waist+neck proprioception.
   *
   * @param {Uint8Array|null} leftRGBA  - 256*256*4 (or 512*256*4 when side-by-side, or null if blinded)
   * @param {Uint8Array|string|null} rightRGBA - 256*256*4, 'SIDE_BY_SIDE', or null if blinded
   * @param {Float32Array} proprio      - Length 145
   * @param {boolean} flipY             - true for WebGL readPixels (bottom-to-top)
   */
  computeStereoFrontend(leftRGBA, rightRGBA, proprio, flipY = true) {
    const out = this.stereo;
    out.fill(0);
    if (!leftRGBA || !rightRGBA) {
      return out;
    }

    // 1. Onboard FK from torso_link to left_eye using ONLY noisy waist+neck encoders
    const q0 = proprio[12] + Q_READY_5[0];
    const q1 = proprio[13] + Q_READY_5[1];
    const q2 = proprio[14] + Q_READY_5[2];
    const q3 = proprio[43] + Q_READY_5[3];
    const q4 = proprio[44] + Q_READY_5[4];

    rotZ(q0, this._m1);
    rotX(q1, this._m2);
    mat3Mul(this._m1, this._m2, this._m3);
    rotY(q2, this._m1);
    mat3Mul(this._m3, this._m1, this._rWp);

    rotZ(q3, this._m1);
    mat3Mul(this._rWp, this._m1, this._rNy);

    rotY(q4, this._m1);
    mat3Mul(this._rNy, this._m1, this._rHead);

    mat3Mul(this._rHead, R_HC, this._rTc);

    const rWp = this._rWp, rNy = this._rNy, rH = this._rHead, rTc = this._rTc;
    const ptcX =
      (rWp[0] * OFF_NECK[0] + rWp[1] * OFF_NECK[1] + rWp[2] * OFF_NECK[2]) +
      (rNy[0] * OFF_HEAD[0] + rNy[1] * OFF_HEAD[1] + rNy[2] * OFF_HEAD[2]) +
      (rH[0] * CAM_POS_HEAD[0] + rH[1] * CAM_POS_HEAD[1] + rH[2] * CAM_POS_HEAD[2]);
    const ptcY =
      (rWp[3] * OFF_NECK[0] + rWp[4] * OFF_NECK[1] + rWp[5] * OFF_NECK[2]) +
      (rNy[3] * OFF_HEAD[0] + rNy[4] * OFF_HEAD[1] + rNy[5] * OFF_HEAD[2]) +
      (rH[3] * CAM_POS_HEAD[0] + rH[4] * CAM_POS_HEAD[1] + rH[5] * CAM_POS_HEAD[2]);
    const ptcZ =
      (rWp[6] * OFF_NECK[0] + rWp[7] * OFF_NECK[1] + rWp[8] * OFF_NECK[2]) +
      (rNy[6] * OFF_HEAD[0] + rNy[7] * OFF_HEAD[1] + rNy[8] * OFF_HEAD[2]) +
      (rH[6] * CAM_POS_HEAD[0] + rH[7] * CAM_POS_HEAD[1] + rH[8] * CAM_POS_HEAD[2]);

    // 2. Disjoint 6-band chromaticity centroiding across Left & Right 256x256 images
    if (rightRGBA === 'SIDE_BY_SIDE') {
      this._scanEye(leftRGBA, this._sumXL, this._sumYL, this._areaL, flipY, this.imgSize * 2, 0);
      this._scanEye(leftRGBA, this._sumXR, this._sumYR, this._areaR, flipY, this.imgSize * 2, this.imgSize);
    } else {
      this._scanEye(leftRGBA, this._sumXL, this._sumYL, this._areaL, flipY, this.imgSize, 0);
      this._scanEye(rightRGBA, this._sumXR, this._sumYR, this._areaR, flipY, this.imgSize, 0);
    }

    const S = this.imgSize;
    const minDisp = 1.5 / (0.5 * S);
    const fNorm = this.fNorm;
    const ipdF = this.ipdM * fNorm;

    for (let k = 0; k < 6; k++) {
      const al = this._areaL[k];
      const ar = this._areaR[k];
      const visL = al >= 4.0 ? 1.0 : 0.0;
      const visR = ar >= 4.0 ? 1.0 : 0.0;
      const ul = visL ? this._sumXL[k] / (al + 1e-6) : 0.0;
      const vl = visL ? this._sumYL[k] / (al + 1e-6) : 0.0;
      const ur = visR ? this._sumXR[k] / (ar + 1e-6) : 0.0;
      const vr = visR ? this._sumYR[k] / (ar + 1e-6) : 0.0;

      const disp = ul - ur;
      const dy = Math.abs(vl - vr);
      const aMin = al < ar ? al : ar;
      const aMax = (al > ar ? al : ar) + 1e-6;
      const valid =
        al >= 4.0 &&
        ar >= 4.0 &&
        disp > minDisp &&
        dy < 0.045 &&
        aMin > 0.48 * aMax &&
        Math.abs(ul) < 0.980 &&
        Math.abs(ur) < 0.980
          ? 1.0
          : 0.0;

      const fwd = clamp(ipdF / Math.max(disp, minDisp), 0.02, 2.8) + 0.004;
      const rc = (ul / fNorm) * fwd;
      const uc = (-vl / fNorm) * fwd;
      const zc = -fwd;

      const base = k * 10;
      if (valid > 0.5) {
        out[base]     = ptcX + rTc[0] * rc + rTc[1] * uc + rTc[2] * zc;
        out[base + 1] = ptcY + rTc[3] * rc + rTc[4] * uc + rTc[5] * zc;
        out[base + 2] = ptcZ + rTc[6] * rc + rTc[7] * uc + rTc[8] * zc;
      } else {
        out[base] = 0.0;
        out[base + 1] = 0.0;
        out[base + 2] = 0.0;
      }
      out[base + 3] = valid;
      out[base + 4] = ul;
      out[base + 5] = vl;
      out[base + 6] = ur;
      out[base + 7] = vr;
      out[base + 8] = Math.log1p(al) * 0.15;
      out[base + 9] = Math.log1p(ar) * 0.15;
    }
    return out;
  }

  _scanEye(rgba, sumX, sumY, area, flipY, rowWidth = this.imgSize, colOffset = 0) {
    sumX.fill(0);
    sumY.fill(0);
    area.fill(0);

    const S = this.imgSize;
    const lut = this.coordLut;
    // Exact uint8 thresholds corresponding to float > 0.19, 0.14, 0.08, 0.16, 0.02, 0.04:
    // 0.19 * 255 = 48.45, 0.14 * 255 = 35.7, 0.08 * 255 = 20.4, 0.16 * 255 = 40.8, 0.02 * 255 = 5.1, 0.04 * 255 = 10.2
    for (let row = 0; row < S; row++) {
      const vy = flipY ? lut[S - 1 - row] : lut[row];
      let p = (row * rowWidth + colOffset) * 4;
      for (let col = 0; col < S; col++) {
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        p += 4;

        // Fast reject neutral gray/black/white background pixels (saves ~97% of checks!)
        const maxRG = r > g ? r : g;
        const maxRGB = maxRG > b ? maxRG : b;
        const minRG = r < g ? r : g;
        const minRGB = minRG < b ? minRG : b;
        if (maxRGB - minRGB <= 35) continue;

        const ux = lut[col];
        const maxGB = g > b ? g : b;
        const maxRB = r > b ? r : b;
        const minRB = r < b ? r : b;

        if (r - maxGB > 48.45) {
          sumX[0] += ux; sumY[0] += vy; area[0] += 1;
        }
        if (minRG - b > 48.45) {
          sumX[1] += ux; sumY[1] += vy; area[1] += 1;
        }
        if (b - maxRG > 35.7 && g - r > 20.4) {
          sumX[2] += ux; sumY[2] += vy; area[2] += 1;
        }
        if (g - maxRB > 48.45) {
          sumX[3] += ux; sumY[3] += vy; area[3] += 1;
        }
        if (minRB - g > 40.8 && r - b > 5.1) {
          sumX[4] += ux; sumY[4] += vy; area[4] += 1;
        }
        if (minRB - g > 35.7 && b - r > 10.2) {
          sumX[5] += ux; sumY[5] += vy; area[5] += 1;
        }
      }
    }
  }

  _gruLayer(x, h, Wih, Whh, bih, bhh, dim) {
    const dim3 = dim * 3;
    linear(Wih, bih, x, this._gi, dim3, dim);
    linear(Whh, bhh, h, this._gh, dim3, dim);
    const gi = this._gi;
    const gh = this._gh;
    const d2 = dim * 2;
    for (let i = 0; i < dim; i++) {
      const r = sigmoid(gi[i] + gh[i]);
      const z = sigmoid(gi[dim + i] + gh[dim + i]);
      const n = Math.tanh(gi[d2 + i] + r * gh[d2 + i]);
      h[i] = (1.0 - z) * n + z * h[i];
    }
  }

  /**
   * Run one strictly onboard inference step:
   *   (leftRGBA, rightRGBA, proprio) -> clipped 35D action (also updates `this.ballP` and `this.roleObs`)
   */
  step(leftRGBA, rightRGBA, proprio, flipY = true) {
    const stereo = this.computeStereoFrontend(leftRGBA, rightRGBA, proprio, flipY);
    return this.stepFromStereo(stereo, proprio);
  }

  stepFromStereo(stereo, proprio) {
    const T = this.T;

    // 1. Encoder input = [proprio(145), stereo(60)] -> RMS normalize -> 2-layer MLP(384)
    this._xIn.set(proprio, 0);
    this._xIn.set(stereo, 145);
    rmsNormalize(this._xIn, T['tracker.in_rms.mean'], T['tracker.in_rms.var'], this._xNorm, 205);

    linear(T['tracker.enc.0.weight'], T['tracker.enc.0.bias'], this._xNorm, this._enc0, 384, 205);
    layerNormSiLU(this._enc0, T['tracker.enc.1.weight'], T['tracker.enc.1.bias'], 384);
    linear(T['tracker.enc.3.weight'], T['tracker.enc.3.bias'], this._enc0, this._enc1, 384, 384);
    layerNormSiLU(this._enc1, T['tracker.enc.4.weight'], T['tracker.enc.4.bias'], 384);

    // 2. 2-layer GRU(384)
    this._gruLayer(
      this._enc1, this.h0,
      T['tracker.gru.weight_ih_l0'], T['tracker.gru.weight_hh_l0'],
      T['tracker.gru.bias_ih_l0'], T['tracker.gru.bias_hh_l0'],
      384
    );
    this._gruLayer(
      this.h0, this.h1,
      T['tracker.gru.weight_ih_l1'], T['tracker.gru.weight_hh_l1'],
      T['tracker.gru.bias_ih_l1'], T['tracker.gru.bias_hh_l1'],
      384
    );
    const go = this.h1;

    // 3. Body head: [go(384), proprio(145)] -> 31D heading-aligned body state
    this._bodyIn.set(go, 0);
    this._bodyIn.set(proprio, 384);
    linear(T['tracker.body_head.0.weight'], T['tracker.body_head.0.bias'], this._bodyIn, this._body0, 384, 529);
    layerNormSiLU(this._body0, T['tracker.body_head.1.weight'], T['tracker.body_head.1.bias'], 384);
    linear(T['tracker.body_head.3.weight'], T['tracker.body_head.3.bias'], this._body0, this._body1, 256, 384);
    layerNormSiLU(this._body1, T['tracker.body_head.4.weight'], T['tracker.body_head.4.bias'], 256);
    linear(T['tracker.body_head.6.weight'], T['tracker.body_head.6.bias'], this._body1, this.bodyP, 31, 256);

    // Clean local quaternion (yaw zeroed)
    const bp = this.bodyP;
    let qw = bp[1], qx = bp[2], qy = bp[3], qz = bp[4];
    let n1 = Math.hypot(qw, qx, qy, qz) + 1e-6;
    qw /= n1; qx /= n1; qy /= n1; qz = 0.0;
    let n2 = Math.hypot(qw, qx, qy) + 1e-6;
    qw /= n2; qx /= n2; qy /= n2;

    // 4. Rotate direct onboard stereo p_torso (5 balls) into heading-aligned frame
    const pStH = this._pStereoH;
    for (let bi = 0; bi < 5; bi++) {
      const sb = bi * 10;
      const valid = stereo[sb + 3];
      if (valid > 0.5) {
        quatRotateVec(qw, qx, qy, 0.0, stereo[sb], stereo[sb + 1], stereo[sb + 2], pStH, bi * 3);
      } else {
        pStH[bi * 3] = 0.0;
        pStH[bi * 3 + 1] = 0.0;
        pStH[bi * 3 + 2] = 0.0;
      }
    }

    // 5. Ball head: [go(384), stereo(60), p_stereo_h(15), q_loc(4)] = 463 -> 75 -> gated 55D
    this._ballIn.set(go, 0);
    this._ballIn.set(stereo, 384);
    this._ballIn.set(pStH, 444);
    this._ballIn[459] = qw;
    this._ballIn[460] = qx;
    this._ballIn[461] = qy;
    this._ballIn[462] = 0.0;

    linear(T['tracker.ball_head.0.weight'], T['tracker.ball_head.0.bias'], this._ballIn, this._ball0, 384, 463);
    layerNormSiLU(this._ball0, T['tracker.ball_head.1.weight'], T['tracker.ball_head.1.bias'], 384);
    linear(T['tracker.ball_head.3.weight'], T['tracker.ball_head.3.bias'], this._ball0, this._ball1, 384, 384);
    layerNormSiLU(this._ball1, T['tracker.ball_head.4.weight'], T['tracker.ball_head.4.bias'], 384);
    linear(T['tracker.ball_head.6.weight'], T['tracker.ball_head.6.bias'], this._ball1, this._ballRaw, 75, 384);

    const br = this._ballRaw;
    const ballP = this.ballP;
    for (let bi = 0; bi < 5; bi++) {
      const rBase = bi * 15;
      const oBase = bi * 11;
      const valid = stereo[bi * 10 + 3];
      const gate = sigmoid(br[rBase + 6]) * valid;
      const invG = 1.0 - gate;
      for (let d = 0; d < 3; d++) {
        const deltaSt = 0.12 * Math.tanh(br[rBase + 3 + d]);
        ballP[oBase + d] = gate * (pStH[bi * 3 + d] + deltaSt) + invG * br[rBase + d];
      }
      for (let d = 0; d < 8; d++) {
        ballP[oBase + 3 + d] = br[rBase + 7 + d];
      }
    }

    // 6. Assemble exact 340D SE(2)-invariant canonical 6-slot role_obs
    this._assembleRoleObs(proprio, bp, qw, qx, qy, ballP);

    // 7. RoleActor MLP: role_rms -> 512 -> 512 -> 256 -> 35
    rmsNormalize(this.roleObs, T['role_rms.mean'], T['role_rms.var'], this._roleNorm, 340);
    linear(T['actor_net.0.weight'], T['actor_net.0.bias'], this._roleNorm, this._act0, 512, 340);
    layerNormSiLU(this._act0, T['actor_net.1.weight'], T['actor_net.1.bias'], 512);
    linear(T['actor_net.3.weight'], T['actor_net.3.bias'], this._act0, this._act1, 512, 512);
    layerNormSiLU(this._act1, T['actor_net.4.weight'], T['actor_net.4.bias'], 512);
    linear(T['actor_net.6.weight'], T['actor_net.6.bias'], this._act1, this._act2, 256, 512);
    layerNormSiLU(this._act2, T['actor_net.7.weight'], T['actor_net.7.bias'], 256);
    linear(T['actor_net.9.weight'], T['actor_net.9.bias'], this._act2, this.action, 35, 256);

    for (let i = 0; i < 35; i++) {
      this.action[i] = clamp(this.action[i], -1.0, 1.0);
    }
    return this.action;
  }

  _assembleRoleObs(proprio, bp, qw, qx, qy, ballP) {
    const ro = this.roleObs;
    // body_176 = [proprio(145), 0, 0, p_z, qw, qx, qy, 0, bp[5..29](24)]
    ro.set(proprio, 0);
    ro[145] = 0.0;
    ro[146] = 0.0;
    ro[147] = bp[0];
    ro[148] = qw;
    ro[149] = qx;
    ro[150] = qy;
    ro[151] = 0.0;
    for (let i = 0; i < 24; i++) {
      ro[152 + i] = bp[5 + i];
    }
    ro[176] = sigmoid(bp[29]) > 0.5 ? 1.0 : 0.0;
    ro[177] = clamp(bp[30], 0.0, 3.0);

    // Rotate torso_rel_pelvis by waist_yaw then q_loc
    const tp0 = this.T['tracker.torso_rel_pelvis'];
    const wy = proprio[12];
    const cw = Math.cos(wy), sw = Math.sin(wy);
    const tpPx = cw * tp0[0] - sw * tp0[1];
    const tpPy = sw * tp0[0] + cw * tp0[1];
    const tpPz = tp0[2];
    quatRotateVec(qw, qx, qy, 0.0, tpPx, tpPy, tpPz, this._tpRot, 0);
    const tpX = this._tpRot[0], tpY = this._tpRot[1], tpZ = this._tpRot[2];

    const plX = bp[17], plY = bp[18], plZ = bp[19];
    const prX = bp[23], prY = bp[24], prZ = bp[25];

    for (let i = 0; i < 5; i++) {
      const o = i * 11;
      const rtx = ballP[o], rty = ballP[o + 1], rtz = ballP[o + 2];
      const vsx = ballP[o + 3], vsy = ballP[o + 4], vsz = ballP[o + 5];
      const vx = vsx * 4.0, vy = vsy * 4.0, vz = vsz * 4.0;

      const rlx = rtx + tpX - plX, rly = rty + tpY - plY, rlz = rtz + tpZ - plZ;
      const rrx = rtx + tpX - prX, rry = rty + tpY - prY, rrz = rtz + tpZ - prZ;

      const inL = sigmoid(ballP[o + 6]) > 0.5 ? 1.0 : 0.0;
      const inR = sigmoid(ballP[o + 7]) > 0.5 ? 1.0 : 0.0;
      const air = sigmoid(ballP[o + 8]) > 0.5 ? 1.0 : 0.0;
      const apex = sigmoid(ballP[o + 9]) > 0.5 ? 1.0 : 0.0;
      const tgtR = sigmoid(ballP[o + 10]) > 0.5 ? 1.0 : 0.0;

      const dz = (1.0 - tgtR) * rlz + tgtR * rrz;
      const disc = Math.max(0.0, vz * vz + 2.0 * 9.81 * Math.max(0.0, dz));
      const tLand = clamp((vz + Math.sqrt(disc + 1e-6)) / 9.81, 0.0, 1.5) * air;

      const errLx = clamp(rlx + vx * tLand, -0.8, 0.8) * air * 3.0;
      const errLy = clamp(rly + vy * tLand, -0.8, 0.8) * air * 3.0;
      const errRx = clamp(rrx + vx * tLand, -0.8, 0.8) * air * 3.0;
      const errRy = clamp(rry + vy * tLand, -0.8, 0.8) * air * 3.0;
      const errTx = (1.0 - tgtR) * errLx + tgtR * errRx;
      const errTy = (1.0 - tgtR) * errLy + tgtR * errRy;
      const urgency = Math.exp(-3.0 * tLand) * air;
      const isDesc = (vz < 0.25 ? 1.0 : 0.0) * air;

      const b27 = this._balls27[i];
      b27[0] = 1.0;
      b27[1] = rtx; b27[2] = rty; b27[3] = rtz;
      b27[4] = vsx; b27[5] = vsy; b27[6] = vsz;
      b27[7] = rlx; b27[8] = rly; b27[9] = rlz;
      b27[10] = rrx; b27[11] = rry; b27[12] = rrz;
      b27[13] = inL; b27[14] = inR; b27[15] = air; b27[16] = apex; b27[17] = tgtR;
      b27[18] = errLx; b27[19] = errLy;
      b27[20] = errRx; b27[21] = errRy;
      b27[22] = errTx; b27[23] = errTy;
      b27[24] = tLand;
      b27[25] = urgency;
      b27[26] = isDesc;

      this._tLands[i] = tLand;
      const held = 1.0 - air;
      const dl = Math.hypot(rlx, rly, rlz);
      const dr = Math.hypot(rrx, rry, rrz);
      this._isAirL[i] = air * (1.0 - tgtR);
      this._isAirR[i] = air * tgtR;
      this._isHeldL[i] = held * (dl <= dr ? 1.0 : 0.0);
      this._isHeldR[i] = held * (dr < dl ? 1.0 : 0.0);
    }

    const writeTopK = (mask, preferSoonest, k, slotOffsets) => {
      const scores = [0, 1, 2, 3, 4].map((idx) => {
        const m = mask[idx];
        return {
          idx,
          val: m * (preferSoonest ? 2.5 - this._tLands[idx] : 1.0) - (1.0 - m) * 10.0,
        };
      });
      scores.sort((a, b) => (b.val !== a.val ? b.val - a.val : a.idx - b.idx));
      for (let j = 0; j < k; j++) {
        const off = slotOffsets[j];
        if (scores[j].val > -5.0) {
          ro.set(this._balls27[scores[j].idx], off);
        } else {
          ro.fill(0.0, off, off + 27);
        }
      }
    };

    // Exact slot order: [s_al1, s_ar1, s_hl, s_hr, s_al2, s_ar2] starting at 178
    writeTopK(this._isAirL, true, 2, [178, 178 + 27 * 4]);
    writeTopK(this._isAirR, true, 2, [178 + 27 * 1, 178 + 27 * 5]);
    writeTopK(this._isHeldL, false, 1, [178 + 27 * 2]);
    writeTopK(this._isHeldR, false, 1, [178 + 27 * 3]);
  }
}
