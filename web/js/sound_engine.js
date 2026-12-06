/**
 * 100% Procedural Physically-Modeled + Expressive Sci-Fi Web Audio Engine
 * for Unitree G1 5-Ball Stereo Juggling.
 *
 * Zero audio files, zero repetition, zero latency:
 *   - Expressive sci-fi brushless QDD joint motors (left arm, right arm, heavy leg/waist):
 *     pronounced, quirky stereo robotic servo whirs & torque swoops driven 1:1 by live
 *     MuJoCo joint speeds & PD torque loads, plus a comic power-down spindown on falls!
 *   - Ball catches: cushioned cupped-palm Hertzian thump + matte silicone slap + finger tap.
 *   - Ball drops: warm, dense, weighty rubber-on-floor bounce (zero tinny ping!).
 *   - Medicine ball impacts: heavy dead-blow rubber slam + bolted aluminum chassis clunk.
 *   - Spectacular robot falls: massive concrete slab boom + 10-mode ringing titanium/aluminum
 *     chassis KCLANG + 6-point stereo hardware clatter cascade + robotics-hall reverb +
 *     one-shot sci-fi actuator spindown!
 */

function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function detectIOS() {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  if (/iPad|iPhone|iPod/.test(ua)) return true;
  return navigator.platform === 'MacIntel' && (navigator.maxTouchPoints || 0) > 1;
}

/** Generate a valid 16-bit PCM mono silent WAV data URI at 44.1 kHz for iOS playback routing. */
function makeSilentWavDataUri(sampleRate = 44100, durSec = 0.2) {
  const numSamples = Math.max(1, Math.round(sampleRate * durSec));
  const dataBytes = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, 'data');
  view.setUint32(40, dataBytes, true);
  // Remaining bytes are already zero (16-bit signed PCM silence)
  const bytes = new Uint8Array(buf);
  const chunks = [];
  for (let i = 0; i < bytes.length; i += 8192) {
    chunks.push(String.fromCharCode.apply(null, bytes.subarray(i, i + 8192)));
  }
  return `data:audio/wav;base64,${btoa(chunks.join(''))}`;
}

function jitter(pct = 0.08) {
  return 1.0 + (Math.random() * 2.0 - 1.0) * pct;
}

function makeSoftClipCurve(drive = 2.2, n = 256) {
  const curve = new Float32Array(n);
  const norm = Math.tanh(drive);
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / (n - 1) - 1;
    curve[i] = Math.tanh(x * drive) / norm;
  }
  return curve;
}

export class JugglingSoundEngine {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.dryBus = null;
    this.wetBus = null;
    this.hallBus = null;
    this.compressor = null;
    this.muted = false;
    this.volume = 0.85;
    this.unlocked = false;

    this._whiteBuf = null;
    this._pinkBuf = null;
    this._hertzSharpBuf = null;
    this._hertzShortBuf = null;
    this._hertzMedBuf = null;
    this._hertzHeavyBuf = null;
    this._armGearBuf = null;
    this._legGearBuf = null;
    this._softClipCurve = makeSoftClipCurve(2.4);

    // Continuous physically-driven joint actuator voices
    this._servosReady = false;
    this._leftArm = null;
    this._rightArm = null;
    this._legTorque = null;

    this._lastCatchMs = [0, 0];
    this._fallSpindownPlayed = false;
    this.onStateChange = null;
    this.isIOS = detectIOS();
    this._hasNativeAudioSession = false;
    this._gestureKickDone = false;
    this._silentAudio = null;
    this._silentAudioActive = false;
    this._clockWatchTimer = null;

    // Clank-O spatialized robot speech clips (binary power-of-two milestones + falling yells)
    this._voiceRawBytes = new Map();
    this._voiceBuffers = new Map();
    this._voiceDecoding = false;
    this._fallVoiceKeys = [];
    this._recordVoiceKeys = [];
    this._lastFallIdx = -1;
    this._lastRecIdx = -1;
    this._activeSpeech = null;
    this._pendingSpeech = null;
    this._speechSeq = 0;
    this._explodedThisEpisode = false;

    // Request iOS playback session early (before any AudioContext exists) so the
    // hardware Silent/Ringer switch does not mute Web Audio.
    this.configureAudioSession();
    if (this.isIOS) {
      this._prepareSilentHtmlAudio();
    }
  }

  /** Preload Clank-O speech .mp3 clips (binary power-of-2 callouts + trailing fall yells). */
  async preloadVoice(manifestUrl) {
    try {
      const resp = await fetch(manifestUrl, { cache: 'no-store' });
      if (!resp.ok) return false;
      const manifest = await resp.json();
      const jobs = [];
      const addClip = (key, url) => {
        jobs.push(
          fetch(url).then((r) => (r.ok ? r.arrayBuffer() : null)).then((ab) => {
            if (ab) this._voiceRawBytes.set(key, ab);
          }).catch(() => {})
        );
      };
      if (manifest.milestones) {
        for (const [n, url] of Object.entries(manifest.milestones)) {
          addClip(`bin_${n}`, url);
        }
      }
      if (manifest.soClose) {
        addClip('so_close', manifest.soClose);
      }
      this._recordVoiceKeys = [];
      if (Array.isArray(manifest.records)) {
        manifest.records.forEach((url, idx) => {
          const key = `rec_${idx}`;
          this._recordVoiceKeys.push(key);
          addClip(key, url);
        });
      }
      this._fallVoiceKeys = [];
      if (Array.isArray(manifest.falls)) {
        manifest.falls.forEach((url, idx) => {
          const key = `fall_${idx}`;
          this._fallVoiceKeys.push(key);
          addClip(key, url);
        });
      }
      await Promise.all(jobs);
      this._decodePendingVoices();
      return true;
    } catch (_) {
      return false;
    }
  }

  _decodeAudioBuffer(ab) {
    if (!this.ctx || typeof this.ctx.decodeAudioData !== 'function') {
      return Promise.reject(new Error('AudioContext unavailable'));
    }
    const copy = ab.slice(0);
    return new Promise((resolve, reject) => {
      let settled = false;
      const done = (fn) => (val) => {
        if (settled) return;
        settled = true;
        fn(val);
      };
      try {
        const ret = this.ctx.decodeAudioData(copy, done(resolve), done(reject));
        if (ret && typeof ret.then === 'function') {
          ret.then(done(resolve), done(reject));
        }
      } catch (err) {
        done(reject)(err);
      }
    });
  }

  _decodePendingVoices() {
    if (!this.isRunning() || typeof this.ctx.decodeAudioData !== 'function' || this._voiceDecoding) return;
    if (this._voiceRawBytes.size === 0) return;
    const missing = [...this._voiceRawBytes.entries()].filter(([k]) => !this._voiceBuffers.has(k));
    if (missing.length === 0) return;
    this._voiceDecoding = true;
    Promise.all(
      missing.map(async ([key, ab]) => {
        try {
          const decoded = await this._decodeAudioBuffer(ab);
          this._voiceBuffers.set(key, decoded);
        } catch (err) {
          console.warn('[Clank-O] Voice decode failed:', key, err);
        }
      })
    ).finally(() => {
      this._voiceDecoding = false;
    });
  }

  _stopActiveSpeech(hard = false) {
    this._speechSeq += 1;
    this._pendingSpeech = null;
    if (!this._activeSpeech) return;
    const { src, gainNode } = this._activeSpeech;
    this._activeSpeech = null;
    try {
      const now = this.ctx ? this.ctx.currentTime : 0;
      if (typeof gainNode.gain.cancelScheduledValues === 'function') {
        gainNode.gain.cancelScheduledValues(now);
      }
      if (hard) {
        gainNode.gain.setValueAtTime(gainNode.gain.value, now);
        gainNode.gain.linearRampToValueAtTime(0.0, now + 0.005);
        src.stop(now + 0.008);
      } else {
        gainNode.gain.setTargetAtTime(0.0001, now, 0.004);
        src.stop(now + 0.022);
      }
    } catch (_) {}
  }

  stopSpeechImmediate() {
    this._stopActiveSpeech(true);
  }

  /** True while a number milestone or record-break call-out is currently playing. */
  isCalloutSpeechPlaying() {
    if (this._pendingSpeech && (this._pendingSpeech.category === 'milestone' || this._pendingSpeech.category === 'record')) {
      return true;
    }
    if (!this._activeSpeech || !this.ctx) return false;
    if (this._activeSpeech.category !== 'milestone' && this._activeSpeech.category !== 'record') return false;
    return this.ctx.currentTime < this._activeSpeech.endTime;
  }

  /** True while a fall yell (including "So close...") is playing and must not be cut off by reset. */
  isFallSpeechPlaying() {
    if (this._pendingSpeech && this._pendingSpeech.category === 'fall') return true;
    if (!this._activeSpeech || !this.ctx) return false;
    if (this._activeSpeech.category !== 'fall') return false;
    return this.ctx.currentTime < this._activeSpeech.endTime + 0.05;
  }

  /** Remaining real-time seconds on the active fall yell (0 if none). */
  getFallSpeechRemainingSec() {
    if (this._pendingSpeech && this._pendingSpeech.category === 'fall') return 1.5;
    if (!this._activeSpeech || !this.ctx || this._activeSpeech.category !== 'fall') return 0;
    return Math.max(0, this._activeSpeech.endTime - this.ctx.currentTime);
  }

  /** Reset per-episode one-shot audio flags (called on episode reset). */
  onReset() {
    this._fallSpindownPlayed = false;
    this._explodedThisEpisode = false;
    this._lastCatchMs = [0, 0];
    this._stopActiveSpeech(true);
  }

  isRunning() {
    return Boolean(this.ctx && this.ctx.state === 'running');
  }

  needsUnlock() {
    return !this.isRunning();
  }

  needsGestureKick() {
    if (this.needsUnlock()) return true;
    if (this.isIOS && !this.muted && this._silentAudio && this._silentAudio.paused) return true;
    return false;
  }

  /**
   * Configure W3C / WebKit AudioSession to 'playback' so iOS ignores the hardware
   * Ring/Silent mute switch for Web Audio (iOS 16.4+ Safari & WKWebView).
   */
  configureAudioSession() {
    if (typeof navigator !== 'undefined' && navigator.audioSession) {
      try {
        if (navigator.audioSession.type !== 'playback') {
          navigator.audioSession.type = 'playback';
        }
        this._hasNativeAudioSession = navigator.audioSession.type === 'playback';
        return this._hasNativeAudioSession;
      } catch (_) {}
    }
    return false;
  }

  _prepareSilentHtmlAudio() {
    if (this._silentAudio || typeof document === 'undefined' || typeof btoa !== 'function') return;
    try {
      const el = document.createElement('audio');
      el.setAttribute('playsinline', '');
      el.setAttribute('webkit-playsinline', '');
      el.setAttribute('x-webkit-airplay', 'deny');
      el.disableRemotePlayback = true;
      el.preload = 'auto';
      el.loop = true;
      el.muted = false;
      el.volume = 1.0;
      el.src = makeSilentWavDataUri(44100, 0.2);
      this._silentAudio = el;
    } catch (_) {
      this._silentAudio = null;
    }
  }

  _startSilentHtmlAudio() {
    if (!this.isIOS || this.muted) return;
    if (!this._silentAudio) this._prepareSilentHtmlAudio();
    if (!this._silentAudio) return;
    try {
      if (this._silentAudio.paused) {
        const p = this._silentAudio.play();
        if (p && typeof p.then === 'function') {
          p.then(() => {
            this._silentAudioActive = true;
          }).catch(() => {});
        } else {
          this._silentAudioActive = true;
        }
      }
    } catch (_) {}
  }

  _pauseSilentHtmlAudio() {
    if (!this._silentAudio) return;
    try {
      if (!this._silentAudio.paused) {
        this._silentAudio.pause();
      }
    } catch (_) {}
  }

  _syncRunningState() {
    const running = this.isRunning();
    const changed = this.unlocked !== running;
    this.unlocked = running;
    if (running) {
      this._decodePendingVoices();
    }
    if (changed && this.onStateChange) {
      this.onStateChange(running);
    }
    return running;
  }

  _verifyAudioClockTicking() {
    if (!this.isIOS || !this.ctx || this.ctx.state !== 'running') return;
    if (this._clockWatchTimer !== null) return;
    const t0 = this.ctx.currentTime;
    this._clockWatchTimer = setTimeout(() => {
      this._clockWatchTimer = null;
      if (!this.ctx || this.ctx.state !== 'running') return;
      // Work around iOS WebKit bug where state reads 'running' but currentTime freezes after tab/app switch
      if (Math.abs(this.ctx.currentTime - t0) < 1e-4 && typeof this.ctx.suspend === 'function') {
        try {
          this.ctx.suspend().then(() => {
            if (this.ctx && this.ctx.state !== 'closed') {
              return this.ctx.resume();
            }
          }).then(() => {
            this._syncRunningState();
          }).catch(() => {});
        } catch (_) {}
      }
    }, 260);
  }

  _kickAndResumeContext() {
    if (!this.ctx || this.ctx.state === 'closed') return;
    if (this.ctx.state !== 'running' && typeof this.ctx.resume === 'function') {
      try {
        const p = this.ctx.resume();
        if (p && typeof p.then === 'function') {
          p.then(() => {
            const running = this._syncRunningState();
            if (running) {
              this._gestureKickDone = true;
              this._verifyAudioClockTicking();
            }
          }).catch(() => {});
        }
      } catch (_) {}
    }
    if ((!this._gestureKickDone || this.ctx.state !== 'running') && typeof this.ctx.createBufferSource === 'function') {
      try {
        const b = this.ctx.createBuffer(1, 1, this.ctx.sampleRate);
        const s = this.ctx.createBufferSource();
        s.buffer = b;
        s.connect(this.ctx.destination);
        s.start(0);
        if (this.ctx.state === 'running') {
          this._gestureKickDone = true;
        }
      } catch (_) {}
    }
  }

  _ensureContext(customCtx = null, fromGesture = false) {
    if (!this.ctx) {
      this.configureAudioSession();
      if (customCtx) {
        this.ctx = customCtx;
      } else {
        const AC = globalThis.AudioContext || globalThis.webkitAudioContext;
        if (!AC) return false;
        this.ctx = new AC();
      }
      if (fromGesture) {
        // Trigger resume() + 1-sample kick immediately while gesture token is 0 ms old,
        // before _buildGraph() generates procedural noise/gear buffers.
        this._kickAndResumeContext();
      }
      this._buildGraph();
      if (typeof this.ctx.addEventListener === 'function') {
        this.ctx.addEventListener('statechange', () => {
          this._syncRunningState();
        });
      }
    }
    this._syncRunningState();
    return true;
  }

  /**
   * Non-interactive startup attempt (page load).
   * Succeeds immediately on desktop browsers that trust the origin (Chrome MEI / Safari Allow Auto-Play).
   * On iOS, defers AudioContext creation until a genuine user gesture so the context is born cleanly
   * inside the gesture with the 'playback' audio session active.
   */
  tryAutoUnlock() {
    this.configureAudioSession();
    if (this.isIOS) {
      return this._syncRunningState();
    }
    if (!this._ensureContext(null, false)) return false;
    if (this.ctx.state !== 'running' && this.ctx.state !== 'closed' && typeof this.ctx.resume === 'function') {
      try {
        const p = this.ctx.resume();
        if (p && typeof p.then === 'function') {
          p.then(() => {
            this._syncRunningState();
          }).catch(() => {});
        }
      } catch (_) {}
    }
    return this._syncRunningState();
  }

  /**
   * Synchronous user-gesture unlock (click, touchend, pointerup, keydown).
   * Safe and reliable across iOS Safari, Chrome on iOS, in-app WKWebViews (including with
   * hardware Silent Switch ON), and all desktop browsers.
   */
  unlockFromGesture() {
    // 1. Force media playback session before creating/resuming AudioContext (bypasses iPhone silent switch)
    this.configureAudioSession();
    if (this.isIOS && !this.muted) {
      this._startSilentHtmlAudio();
    }

    // 2. Create AudioContext synchronously inside user gesture if not yet created
    //    (_ensureContext immediately calls _kickAndResumeContext when fromGesture=true)
    const existed = Boolean(this.ctx);
    if (!this._ensureContext(null, true)) return false;

    // 3. If context already existed before this gesture, resume & kick now
    if (existed) {
      this._kickAndResumeContext();
    }

    const running = this._syncRunningState();
    if (running) {
      this._verifyAudioClockTicking();
    }
    return running;
  }

  handleVisibilityChange(visible) {
    if (!visible) {
      this._pauseSilentHtmlAudio();
      return;
    }
    this.configureAudioSession();
    if (this.isIOS && this._silentAudioActive && !this.muted) {
      this._startSilentHtmlAudio();
    }
    if (!this.ctx || this.ctx.state === 'closed') return;
    if (this.ctx.state !== 'running' && typeof this.ctx.resume === 'function') {
      try {
        const p = this.ctx.resume();
        if (p && typeof p.then === 'function') {
          p.then(() => {
            this._syncRunningState();
          }).catch(() => {});
        }
      } catch (_) {}
    } else if (this.isIOS) {
      this._verifyAudioClockTicking();
    }
  }

  async unlock(customCtx = null) {
    this.configureAudioSession();
    if (this.isIOS && !this.muted) {
      this._startSilentHtmlAudio();
    }
    if (!this._ensureContext(customCtx)) return false;
    if (this.ctx.state !== 'running' && this.ctx.state !== 'closed' && typeof this.ctx.resume === 'function') {
      try {
        await this.ctx.resume();
      } catch (_) {
        this._syncRunningState();
        return false;
      }
    }
    return this._syncRunningState();
  }

  _makeHertzBuffer(durSec, roughness = 0.35, polar = 0.85) {
    const sr = this.ctx.sampleRate;
    const len = Math.max(12, Math.floor(sr * durSec));
    const buf = this.ctx.createBuffer(1, len, sr);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      const u = i / (len - 1);
      const env = Math.pow(Math.sin(Math.PI * u), 1.5);
      const asperity = (Math.random() * 2.0 - 1.0) * roughness;
      d[i] = clamp(env * (polar + asperity), -1.0, 1.0);
    }
    return buf;
  }

  /** Seamless mechanical planetary-gearbox + brushless motor texture loop. */
  _makeGearTextureBuffer(durSec, toothFreqs, toothWeight, hpCutHz, lpCutHz) {
    const sr = this.ctx.sampleRate;
    const len = Math.floor(sr * durSec);
    const buf = this.ctx.createBuffer(1, len, sr);
    const d = buf.getChannelData(0);

    const freqs = toothFreqs.map((f) => Math.max(1, Math.round(f * durSec)) / durSec);
    const phases = toothFreqs.map(() => Math.random() * Math.PI * 2);

    const hpA = Math.exp((-2 * Math.PI * hpCutHz) / sr);
    const lpA = Math.exp((-2 * Math.PI * lpCutHz) / sr);

    let prevIn = 0;
    let hpOut = 0;
    let lpOut = 0;
    let maxVal = 1e-4;

    for (let i = 0; i < len; i++) {
      const t = i / sr;
      const rawNoise = Math.random() * 2.0 - 1.0;
      let toothMod = 0.0;
      let toothRipple = 0.0;
      for (let k = 0; k < freqs.length; k++) {
        const ph = 2 * Math.PI * freqs[k] * t + phases[k];
        const w = 1.0 / (1.0 + k * 0.45);
        toothMod += Math.sin(ph) * w;
        toothRipple += Math.tanh(Math.sin(ph) * 1.7) * w;
      }
      toothMod /= freqs.length;
      toothRipple /= freqs.length;

      const x = rawNoise * (0.76 + 0.36 * toothMod) + toothRipple * toothWeight;
      hpOut = hpA * (hpOut + x - prevIn);
      prevIn = x;
      lpOut = lpA * lpOut + (1.0 - lpA) * hpOut;
      d[i] = lpOut;
      if (Math.abs(lpOut) > maxVal) maxVal = Math.abs(lpOut);
    }

    const xf = Math.min(Math.floor(sr * 0.025), Math.floor(len * 0.1));
    for (let i = 0; i < xf; i++) {
      const u = i / xf;
      d[i] = d[i] * u + d[len - xf + i] * (1.0 - u);
    }

    const scale = 0.88 / maxVal;
    for (let i = 0; i < len; i++) d[i] *= scale;
    return buf;
  }

  _buildGraph() {
    const ctx = this.ctx;
    const sr = ctx.sampleRate;

    // 1. Pre-generate 2s white noise & Voss-McCartney pink noise buffers
    const len = sr * 2;
    this._whiteBuf = ctx.createBuffer(1, len, sr);
    const w = this._whiteBuf.getChannelData(0);
    for (let i = 0; i < len; i++) {
      w[i] = Math.random() * 2.0 - 1.0;
    }

    this._pinkBuf = ctx.createBuffer(1, len, sr);
    const p = this._pinkBuf.getChannelData(0);
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    let maxP = 1e-4;
    for (let i = 0; i < len; i++) {
      const wh = Math.random() * 2.0 - 1.0;
      b0 = 0.99886 * b0 + wh * 0.0555179;
      b1 = 0.99332 * b1 + wh * 0.0750759;
      b2 = 0.96900 * b2 + wh * 0.1538520;
      b3 = 0.86650 * b3 + wh * 0.3104856;
      b4 = 0.55000 * b4 + wh * 0.5329522;
      b5 = -0.7616 * b5 - wh * 0.0168980;
      const val = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + wh * 0.5362) * 0.11;
      p[i] = val;
      if (Math.abs(val) > maxP) maxP = Math.abs(val);
      b6 = wh * 0.115926;
    }
    const normP = 0.92 / maxP;
    for (let i = 0; i < len; i++) p[i] *= normP;

    // 2. Contact-duration-matched Hertzian pulse buffers
    this._hertzSharpBuf = this._makeHertzBuffer(0.00070, 0.72, 0.55); // sharp metallic crash crack
    this._hertzShortBuf = this._makeHertzBuffer(0.0028,  0.34, 0.92); // warm solid rubber juggling ball bounce
    this._hertzMedBuf   = this._makeHertzBuffer(0.0044,  0.42, 0.86); // cushioned palm catch
    this._hertzHeavyBuf = this._makeHertzBuffer(0.0082,  0.38, 0.94); // heavy medball / 35kg robot slam

    // 3. Seamless planetary-gearbox + brushless texture loops
    this._armGearBuf = this._makeGearTextureBuffer(
      2.0,
      [440, 725, 1180, 1920, 2980],
      0.55,
      580,
      3600
    );
    this._legGearBuf = this._makeGearTextureBuffer(
      2.0,
      [96, 162, 272, 445],
      0.56,
      95,
      780
    );

    // 4. Master bus: gentle safety limiter + tight studio room + big warehouse crash hall
    this.compressor = ctx.createDynamicsCompressor();
    this.compressor.threshold.value = -6;
    this.compressor.knee.value = 10;
    this.compressor.ratio.value = 4.5;
    this.compressor.attack.value = 0.002;
    this.compressor.release.value = 0.09;

    this.masterGain = ctx.createGain();
    this.masterGain.gain.value = this.muted ? 0.0 : this.volume;

    this.dryBus = ctx.createGain();
    this.dryBus.gain.value = 0.94;

    // Tight 70 ms studio early reflections for everyday catches/drops/servos
    const irLen = Math.floor(sr * 0.072);
    const irBuf = ctx.createBuffer(2, irLen, sr);
    for (let ch = 0; ch < 2; ch++) {
      const d = irBuf.getChannelData(ch);
      const taps = [0.0042, 0.0094, 0.015, 0.0215, 0.0285, 0.037, 0.047];
      for (const tSec of taps) {
        const idx = Math.floor((tSec + ch * 0.0012 + Math.random() * 0.0007) * sr);
        if (idx < irLen) {
          d[idx] += (Math.random() > 0.5 ? 1 : -1) * Math.exp(-tSec * 33.0) * 0.36;
        }
      }
      let lp = 0;
      for (let i = Math.floor(0.0035 * sr); i < irLen; i++) {
        const t = i / sr;
        const n = (Math.random() * 2 - 1) * Math.exp(-t * 48.0) * 0.08;
        lp = 0.72 * lp + 0.28 * n;
        d[i] += lp;
      }
    }
    const convolver = ctx.createConvolver();
    convolver.buffer = irBuf;
    this.wetBus = ctx.createGain();
    this.wetBus.gain.value = 0.18;

    // Larger 220 ms concrete robotics-warehouse reflection bus exclusively for big crashes & hits!
    const hallLen = Math.floor(sr * 0.22);
    const hallBuf = ctx.createBuffer(2, hallLen, sr);
    for (let ch = 0; ch < 2; ch++) {
      const d = hallBuf.getChannelData(ch);
      const hallTaps = [0.008, 0.017, 0.029, 0.044, 0.063, 0.086, 0.115, 0.152];
      for (const tSec of hallTaps) {
        const idx = Math.floor((tSec + ch * 0.0024 + Math.random() * 0.0015) * sr);
        if (idx < hallLen) {
          d[idx] += (Math.random() > 0.5 ? 1 : -1) * Math.exp(-tSec * 12.5) * 0.42;
        }
      }
      let lp = 0;
      for (let i = Math.floor(0.007 * sr); i < hallLen; i++) {
        const t = i / sr;
        const n = (Math.random() * 2 - 1) * Math.exp(-t * 17.5) * 0.11;
        lp = 0.68 * lp + 0.32 * n;
        d[i] += lp;
      }
    }
    const hallConv = ctx.createConvolver();
    hallConv.buffer = hallBuf;
    this.hallBus = ctx.createGain();
    this.hallBus.gain.value = 0.36;

    this.dryBus.connect(this.masterGain);
    this.dryBus.connect(convolver);
    convolver.connect(this.wetBus);
    this.wetBus.connect(this.masterGain);

    this.hallBus.connect(hallConv);
    hallConv.connect(this.masterGain);

    this.masterGain.connect(this.compressor);
    this.compressor.connect(ctx.destination);

    // 5. Pronounced, expressive sci-fi robotic servo voices
    this._leftArm = this._createArmServoVoice(-0.30, 0.94);
    this._rightArm = this._createArmServoVoice(0.30, 1.09); // playful L/R pitch asymmetry!
    this._legTorque = this._createLegTorqueVoice();
    this._servosReady = true;
  }

  /**
   * Expressive sci-fi robotic arm servo:
   * Crisp electromechanical brushless whine (sawtooth + planetary harmonic overtone
   * through a vocal/robotic formant bandpass) blended with mechanical gear texture!
   * Left and right arms alternate in stereo with quirky speed-reactive pitch swoops.
   */
  _createArmServoVoice(panVal, pitchSpread) {
    const ctx = this.ctx;

    // A. Sci-fi brushless motor harmonic core (expressive, quirky robotic servo whine!)
    const motorSaw = ctx.createOscillator();
    motorSaw.type = 'sawtooth';
    motorSaw.frequency.value = 230 * pitchSpread;

    const motorCarrier = ctx.createOscillator();
    motorCarrier.type = 'triangle';
    motorCarrier.frequency.value = 230 * 2.48 * pitchSpread;

    const sawG = ctx.createGain();
    sawG.gain.value = 0.42;
    const carG = ctx.createGain();
    carG.gain.value = 0.34;

    // Robotic aluminum-housing formant filter (shapes the whine into sleek sci-fi servo character!)
    const formant = ctx.createBiquadFilter();
    formant.type = 'bandpass';
    formant.frequency.value = 920 * pitchSpread;
    formant.Q.value = 2.6;

    // Secondary crisp upper robotic shimmer
    const hiFormant = ctx.createBiquadFilter();
    hiFormant.type = 'bandpass';
    hiFormant.frequency.value = 2150 * pitchSpread;
    hiFormant.Q.value = 3.2;

    const hiG = ctx.createGain();
    hiG.gain.value = 0.45;

    // B. Mechanical gear-mesh grit blended underneath for real hardware feel
    const gear = ctx.createBufferSource();
    gear.buffer = this._armGearBuf;
    gear.loop = true;
    gear.playbackRate.value = pitchSpread;

    const gearLp = ctx.createBiquadFilter();
    gearLp.type = 'lowpass';
    gearLp.frequency.value = 1800;
    gearLp.Q.value = 0.8;

    const gearG = ctx.createGain();
    gearG.gain.value = 0.38;

    const outGain = ctx.createGain();
    outGain.gain.value = 0.0;

    motorSaw.connect(sawG);
    motorCarrier.connect(carG);
    sawG.connect(formant);
    carG.connect(formant);
    formant.connect(outGain);

    carG.connect(hiFormant);
    hiFormant.connect(hiG);
    hiG.connect(outGain);

    gear.connect(gearLp);
    gearLp.connect(gearG);
    gearG.connect(outGain);

    let panNode = null;
    if (ctx.createStereoPanner) {
      panNode = ctx.createStereoPanner();
      panNode.pan.value = panVal;
      outGain.connect(panNode);
      panNode.connect(this.dryBus);
    } else {
      outGain.connect(this.dryBus);
    }

    motorSaw.start();
    motorCarrier.start();
    gear.start(0, Math.random() * 1.5);

    return { motorSaw, motorCarrier, formant, hiFormant, gear, gearLp, outGain, panNode, pitchSpread, basePan: panVal };
  }

  /**
   * Deep sci-fi hip/knee/waist actuator groan:
   * Subtle low-tech hum while balancing, swells into a dramatic heavy cybernetic servo
   * groan when stepping, lunging, or bracing against a medicine ball!
   */
  _createLegTorqueVoice() {
    const ctx = this.ctx;

    const osc1 = ctx.createOscillator();
    osc1.type = 'sawtooth';
    osc1.frequency.value = 96;

    const osc2 = ctx.createOscillator();
    osc2.type = 'triangle';
    osc2.frequency.value = 238;

    const g1 = ctx.createGain();
    g1.gain.value = 0.48;
    const g2 = ctx.createGain();
    g2.gain.value = 0.28;

    const filt = ctx.createBiquadFilter();
    filt.type = 'bandpass';
    filt.frequency.value = 280;
    filt.Q.value = 2.0;

    const gear = ctx.createBufferSource();
    gear.buffer = this._legGearBuf;
    gear.loop = true;
    gear.playbackRate.value = 0.92;

    const gearG = ctx.createGain();
    gearG.gain.value = 0.44;

    const outGain = ctx.createGain();
    outGain.gain.value = 0.0;

    osc1.connect(g1);
    osc2.connect(g2);
    g1.connect(filt);
    g2.connect(filt);
    filt.connect(outGain);

    gear.connect(gearG);
    gearG.connect(outGain);

    let panNode = null;
    if (ctx.createStereoPanner) {
      panNode = ctx.createStereoPanner();
      panNode.pan.value = 0.0;
      outGain.connect(panNode);
      panNode.connect(this.dryBus);
    } else {
      outGain.connect(this.dryBus);
    }

    osc1.start();
    osc2.start();
    gear.start(0, Math.random() * 1.5);
    return { osc1, osc2, filt, gear, outGain, panNode };
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
    if (this.ctx && this.masterGain) {
      this.masterGain.gain.setTargetAtTime(this.muted ? 0.0 : this.volume, this.ctx.currentTime, 0.02);
    }
    if (this.muted) {
      this._pauseSilentHtmlAudio();
    } else if (this.isIOS && this.isRunning()) {
      this._startSilentHtmlAudio();
    }
  }

  setVolume(vol) {
    this.volume = clamp(Number(vol) || 0, 0, 1);
    if (this.ctx && this.masterGain && !this.muted) {
      this.masterGain.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.02);
    }
  }

  /**
   * True 3D stereo panning & inverse-distance attenuation relative to the live camera!
   * - Sources to the left of the camera center pan smoothly to the left ear (and vice versa).
   * - Closer camera distances boost loudness; zooming far out attenuates smoothly.
   */
  _computeSpatial(worldPos, camera, fallbackPan = 0.0) {
    if (!worldPos || !camera || !camera.matrixWorld) {
      return { pan: fallbackPan, distGain: 1.0, dist: 2.7 };
    }
    const m = camera.matrixWorld.elements;
    const rx = m[0], ry = m[1], rz = m[2]; // camera +X (screen right) in world coordinates
    const cx = camera.position.x, cy = camera.position.y, cz = camera.position.z;
    const dx = worldPos[0] - cx, dy = worldPos[1] - cy, dz = worldPos[2] - cz;
    const dist = Math.hypot(dx, dy, dz) + 1e-4;
    // Lateral direction cosine scaled for strong, natural stereo positioning
    const pan = clamp(((dx * rx + dy * ry + dz * rz) / dist) * 1.55, -0.94, 0.94);
    // Reference ~2.7 m = 1.0x; close-up 0.9 m -> ~1.9x (+5.5 dB); far 9.0 m -> ~0.35x (-9 dB)
    const distGain = clamp(2.65 / (0.62 + 0.76 * dist), 0.16, 1.95);
    return { pan, distGain, dist };
  }

  _makeVoiceDest(pan, hallSendGain = 0.0, distGain = 1.0) {
    const ctx = this.ctx;
    const gainNode = ctx.createGain();
    gainNode.gain.value = clamp(distGain, 0.08, 2.2);

    let outNode = gainNode;
    if (ctx.createStereoPanner) {
      const p = ctx.createStereoPanner();
      p.pan.value = clamp(pan, -0.95, 0.95);
      gainNode.connect(p);
      outNode = p;
    }
    outNode.connect(this.dryBus);

    if (hallSendGain > 0 && this.hallBus) {
      const send = ctx.createGain();
      // Distant sounds retain slightly more room reflections relative to direct sound!
      const roomScale = 0.65 + 0.35 / Math.max(0.35, distGain);
      send.gain.value = hallSendGain * roomScale;
      outNode.connect(send);
      send.connect(this.hallBus);
    }
    return gainNode;
  }

  /** High-passed voice destination (24 dB/oct cascaded Butterworth HPF) to eliminate muddy sub-bass. */
  _makeHighPassedDest(pan, hpHz, hallSendGain = 0.0, distGain = 1.0) {
    const ctx = this.ctx;
    const dest = this._makeVoiceDest(pan, hallSendGain, distGain);
    if (!hpHz || hpHz <= 0) return dest;
    const hp1 = ctx.createBiquadFilter();
    hp1.type = 'highpass';
    hp1.frequency.value = hpHz;
    hp1.Q.value = 0.707;
    const hp2 = ctx.createBiquadFilter();
    hp2.type = 'highpass';
    hp2.frequency.value = hpHz;
    hp2.Q.value = 0.707;
    hp1.connect(hp2);
    hp2.connect(dest);
    return hp1;
  }

  _playModalBank(exciterBuf, startTime, dest, modes, gainScale = 1.0, rate = 1.0, useSoftClip = false) {
    const ctx = this.ctx;
    const src = ctx.createBufferSource();
    src.buffer = exciterBuf;
    src.playbackRate.value = clamp(rate, 0.4, 2.5);

    let sumNode = dest;
    if (useSoftClip && ctx.createWaveShaper) {
      const shaper = ctx.createWaveShaper();
      shaper.curve = this._softClipCurve;
      shaper.connect(dest);
      sumNode = shaper;
    }

    for (let i = 0; i < modes.length; i++) {
      const m = modes[i];
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.value = clamp(m.f, 35, 12000);
      bp.Q.value = m.q;

      const g = ctx.createGain();
      g.gain.value = m.g * gainScale * Math.pow(m.q / 4.0, 0.45);

      src.connect(bp);
      bp.connect(g);
      g.connect(sumNode);
    }

    src.start(startTime);
  }

  _playNoiseBurst(buf, startTime, dest, filterType, freq, q, peakGain, attackSec, decaySec) {
    const ctx = this.ctx;
    const n = ctx.createBufferSource();
    n.buffer = buf;

    const filt = ctx.createBiquadFilter();
    filt.type = filterType;
    filt.frequency.value = clamp(freq, 30, 14000);
    if (q !== undefined) filt.Q.value = q;

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, startTime);
    g.gain.linearRampToValueAtTime(Math.max(0.0002, peakGain), startTime + attackSec);
    g.gain.exponentialRampToValueAtTime(0.0004, startTime + attackSec + decaySec);

    n.connect(filt);
    filt.connect(g);
    g.connect(dest);

    const maxOff = Math.max(0, buf.duration - (attackSec + decaySec + 0.02));
    n.start(startTime, Math.random() * maxOff, attackSec + decaySec + 0.015);
  }

  /** Modulate pronounced, expressive sci-fi robotic actuators continuously from live MuJoCo motion + 3D camera spatialization. */
  updateServos(metrics, simSpeed, paused, active, camera = null) {
    if (!this._servosReady || !this.ctx || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;

    // Dynamically update live 3D stereo pan & distance rolloff for any active Clank-O speech!
    if (this._activeSpeech && metrics && metrics.headPos && camera) {
      const spSpeech = this._computeSpatial(metrics.headPos, camera, 0.0);
      this._activeSpeech.gainNode.gain.setTargetAtTime(
        clamp(this._activeSpeech.baseGain * spSpeech.distGain, 0.08, 2.6),
        now,
        0.025
      );
      if (this._activeSpeech.panNode) {
        this._activeSpeech.panNode.pan.setTargetAtTime(spSpeech.pan, now, 0.025);
      }
    }

    if (paused || !active || this.muted || !metrics) {
      this._leftArm.outGain.gain.setTargetAtTime(0.0, now, 0.03);
      this._rightArm.outGain.gain.setTargetAtTime(0.0, now, 0.03);
      this._legTorque.outGain.gain.setTargetAtTime(0.0, now, 0.03);
      return;
    }

    const sp = 0.78 + 0.22 * simSpeed;
    const updateArm = (voice, speedVal, torqueVal, armPos) => {
      // Calibrated to live MuJoCo G1 arm swings (p10=17..p90=34, peaks=41 rad/s; torque 0.9..2.8)
      const vNorm = clamp((speedVal - 13.0) / 26.0, 0.0, 1.0);
      const tNorm = clamp(((torqueVal || 0) - 0.85) / 1.9, 0.0, 1.0);
      const drive = clamp(0.66 * vNorm + 0.42 * tNorm * (0.28 + 0.72 * vNorm), 0.0, 1.0);
      const spatial = this._computeSpatial(armPos, camera, voice.basePan);

      // Pronounced, quirky sci-fi robotic servo whine scaled by camera distance & stereo pan!
      const gain = (0.018 + 0.165 * Math.pow(drive, 1.18)) * spatial.distGain;
      // Expressive pitch sweep: rises sharply on frantic whips/torque spikes for playful sci-fi charm!
      const fBase = (185 + 310 * vNorm + 135 * tNorm * tNorm) * sp * voice.pitchSpread;

      voice.outGain.gain.setTargetAtTime(gain, now, 0.024);
      if (voice.panNode) {
        voice.panNode.pan.setTargetAtTime(spatial.pan, now, 0.024);
      }
      voice.motorSaw.frequency.setTargetAtTime(fBase, now, 0.026);
      voice.motorCarrier.frequency.setTargetAtTime(fBase * 2.48, now, 0.026);
      voice.formant.frequency.setTargetAtTime((560 + 1450 * drive) * voice.pitchSpread, now, 0.028);
      voice.hiFormant.frequency.setTargetAtTime((1450 + 2100 * drive) * voice.pitchSpread, now, 0.030);
      voice.gear.playbackRate.setTargetAtTime(clamp((0.86 + 0.46 * vNorm) * sp * voice.pitchSpread, 0.5, 2.0), now, 0.03);
      voice.gearLp.frequency.setTargetAtTime(950 + 2400 * drive, now, 0.03);
    };

    updateArm(this._leftArm, metrics.leftArmSpeed, metrics.leftArmTorque, metrics.leftArmPos);
    updateArm(this._rightArm, metrics.rightArmSpeed, metrics.rightArmTorque, metrics.rightArmPos);

    // Legs & waist: dramatic deep sci-fi actuator groan when stepping, twisting, or bracing!
    const legV = clamp((metrics.legSpeed - 12.0) / 21.0, 0.0, 1.0);
    const legT = clamp((metrics.legTorqueLoad - 1.22) / 1.35, 0.0, 1.0);
    const legDrive = clamp(0.56 * legV + 0.62 * legT, 0.0, 1.0);
    const legSpatial = this._computeSpatial(metrics.pelvisPos, camera, 0.0);
    const legGain = (0.008 + 0.145 * Math.pow(legDrive, 1.35)) * legSpatial.distGain;
    const legF = (88 + 125 * legV + 72 * legT) * sp;

    this._legTorque.outGain.gain.setTargetAtTime(legGain, now, 0.032);
    if (this._legTorque.panNode) {
      this._legTorque.panNode.pan.setTargetAtTime(legSpatial.pan, now, 0.028);
    }
    this._legTorque.osc1.frequency.setTargetAtTime(legF, now, 0.035);
    this._legTorque.osc2.frequency.setTargetAtTime(legF * 2.45, now, 0.035);
    this._legTorque.filt.frequency.setTargetAtTime(195 + 620 * legDrive, now, 0.035);
    this._legTorque.gear.playbackRate.setTargetAtTime(clamp((0.84 + 0.36 * legV) * sp, 0.5, 1.6), now, 0.04);
  }

  /**
   * 1. BALL CATCH: 120 g matte rubber/silicone juggling ball caught in cupped Dex3-1 hand.
   *    Warm cushioned cupped-palm "paf/tup" + soft silicone slap + tiny finger wrap.
   */
  _playCatch(ev, sp, pan, distGain = 1.0) {
    const now = this.ctx.currentTime;
    const vel = clamp((ev.speed || 2.8) / 4.2, 0.35, 1.0);
    const dest = this._makeVoiceDest(pan, 0.0, distGain);

    const palmModes = [
      { f: (116 + 26 * vel) * jitter(0.11) * sp, q: 1.15, g: 1.08 * jitter(0.16) },
      { f: (220 + 46 * vel) * jitter(0.13) * sp, q: 1.30, g: 0.36 * jitter(0.20) },
    ];
    this._playModalBank(
      this._hertzMedBuf,
      now,
      dest,
      palmModes,
      0.74 + 0.62 * vel,
      (0.76 + 0.22 * vel) * jitter(0.08),
      false
    );

    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      (760 + 540 * vel) * jitter(0.14),
      0.90,
      0.46 * (0.45 + 0.55 * vel),
      0.0022,
      0.017 * jitter(0.16)
    );

    const tFinger = now + 0.0032 + Math.random() * 0.0040;
    this._playNoiseBurst(
      this._whiteBuf,
      tFinger,
      dest,
      'bandpass',
      (2050 + 800 * vel) * jitter(0.16),
      2.2,
      0.085 * vel,
      0.0009,
      0.008
    );
  }

  /**
   * 2. BALL DROP / BOUNCE: 120 g dense matte rubber/silicone juggling ball hitting floor.
   *    Warm, solid, weighty low-mid "THUP / DOK / BUP" — ZERO tinny/ping-pong ringing!
   */
  _playDrop(ev, sp, pan, distGain = 1.0) {
    const now = this.ctx.currentTime;
    const inten = clamp(ev.intensity || 0.6, 0.10, 1.0);
    const dest = this._makeVoiceDest(pan, 0.0, distGain);

    // Hertzian contact time: longer & warmer than hard plastic -> dense rubber feel!
    const hertzRate = (0.72 + 0.38 * Math.pow(inten, 0.35)) * jitter(0.06);

    // A. Warm, dense rubber core modes (low-Q 2.4-3.2 -> solid "dok/bup", zero metallic ping!)
    const ballModes = [
      { f: (122 + 34 * inten) * jitter(0.07) * sp, q: 2.5, g: 1.25 * jitter(0.12) },
      { f: (238 + 52 * inten) * jitter(0.08) * sp, q: 3.0, g: 0.58 * jitter(0.16) },
    ];
    this._playModalBank(
      this._hertzShortBuf,
      now,
      dest,
      ballModes,
      0.34 + 1.05 * Math.pow(inten, 0.95),
      hertzRate,
      false
    );

    // B. Warm matte rubber-on-floor skin slap (mid-low pink noise, NOT bright white-noise hiss!)
    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      (340 + 420 * Math.pow(inten, 1.1)) * jitter(0.12),
      0.85,
      0.54 * Math.pow(inten, 1.05),
      0.0012,
      0.016 + 0.008 * inten
    );

    // C. Subtle dry floor-contact tap (softened below 1.2 kHz so it never sounds tinny!)
    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      (780 + 520 * Math.pow(inten, 1.2)) * jitter(0.12),
      1.1,
      0.22 * Math.pow(inten, 1.25),
      0.0006,
      0.007 + 0.004 * inten
    );

    // D. Grounded concrete floor weight on primary drops
    if (inten > 0.20) {
      this._playNoiseBurst(
        this._pinkBuf,
        now,
        dest,
        'lowpass',
        (115 + 95 * inten) * sp,
        0.75,
        0.52 * Math.pow(inten, 1.15),
        0.0014,
        0.032 + 0.018 * inten
      );
    }
  }

  /**
   * 3. MEDICINE BALL HITTING ROBOT: heavy 3.2 kg rubber gym ball slamming aluminum/ABS G1.
   *    Deep, chest-rattling dead-blow rubber THUMP + heavy gym-ball slap + bolted aluminum clunk.
   */
  _playMedHit(ev, sp, pan, distGain = 1.0) {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const inten = clamp(ev.intensity || 0.8, 0.25, 1.0);
    const mass = clamp(ev.mass || 3.2, 0.4, 5.0);
    const massPitch = Math.pow(3.2 / mass, 0.25);
    const dest = this._makeVoiceDest(pan, 0.24 * inten, distGain);

    // A. Deep, gut-punching dead-blow rubber body THUMP (dominant low-end chest impact!)
    const bodyModes = [
      { f: 48 * massPitch * jitter(0.05) * sp,  q: 2.3, g: 1.75 },
      { f: 88 * massPitch * jitter(0.06) * sp,  q: 2.4, g: 1.40 },
      { f: 142 * massPitch * jitter(0.07) * sp, q: 2.2, g: 0.72 },
    ];
    this._playModalBank(
      this._hertzHeavyBuf,
      now,
      dest,
      bodyModes,
      1.10 * inten,
      (0.76 + 0.22 * inten) * massPitch,
      true
    );

    // Physical rubber-bladder pressure wave (tight low-end thump weight, 84 -> 44 Hz over 34 ms)
    const thump = ctx.createOscillator();
    thump.type = 'sine';
    const fT0 = 86 * massPitch * jitter(0.05) * sp;
    const fT1 = Math.max(30, 44 * massPitch * sp);
    thump.frequency.setValueAtTime(fT0, now);
    thump.frequency.exponentialRampToValueAtTime(fT1, now + 0.034);
    const gThump = ctx.createGain();
    gThump.gain.setValueAtTime(0.0001, now);
    gThump.gain.linearRampToValueAtTime(0.54 * inten, now + 0.0035);
    gThump.gain.exponentialRampToValueAtTime(0.0008, now + 0.14 + 0.05 * inten);
    thump.connect(gThump);
    gThump.connect(dest);
    thump.start(now);
    thump.stop(now + 0.21);

    // Heavy lowpass chest/body air-displacement rumble
    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'lowpass',
      (125 + 75 * inten) * massPitch * sp,
      1.1,
      0.92 * inten,
      0.0025,
      0.095 + 0.045 * inten
    );

    // B. Thick matte leather/vinyl wall-ball surface smack + subtle internal sand/fill shift
    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      (280 + 210 * inten) * massPitch * jitter(0.10),
      0.88,
      0.66 * inten,
      0.0018,
      0.032 + 0.016 * inten
    );
    this._playNoiseBurst(
      this._pinkBuf,
      now + 0.005,
      dest,
      'bandpass',
      (1320 + 380 * inten) * jitter(0.12),
      1.5,
      0.11 * inten,
      0.008,
      0.068
    );

    // C. Supporting bolted aluminum + ABS chassis clunk behind the thump
    const freqs = ev.isArm
      ? [295, 540, 920, 1480, 2320]
      : [192, 358, 628, 1060, 1740];
    const qs = ev.isArm
      ? [11, 14, 17, 18, 15]
      : [10, 13, 15, 16, 14];
    const baseAmps = [0.34, 0.28, 0.24, 0.18, 0.11];
    const chassisModes = freqs.map((f, i) => ({
      f: f * jitter(0.065) * sp,
      q: qs[i] * jitter(0.14),
      g: baseAmps[i] * jitter(0.32),
    }));
    this._playModalBank(
      this._hertzSharpBuf,
      now,
      dest,
      chassisModes,
      (ev.isArm ? 0.68 : 0.52) * inten,
      (0.95 + 0.25 * inten) * jitter(0.08),
      true
    );

    if (inten > 0.45) {
      const tTick = now + 0.016 + Math.random() * 0.014;
      this._playNoiseBurst(
        this._whiteBuf,
        tTick,
        dest,
        'bandpass',
        (1650 + 950 * Math.random()) * sp,
        2.8,
        0.13 * inten,
        0.0007,
        0.014
      );
    }
  }

  /**
   * 4. MEDICINE BALL FLOOR SLAM: heavy dead-blow gym ball thudding on studio concrete.
   */
  _playMedBounce(ev, sp, pan, distGain = 1.0) {
    const now = this.ctx.currentTime;
    const inten = clamp(ev.intensity || 0.7, 0.16, 1.0);
    const mass = clamp(ev.mass || 3.2, 0.4, 5.0);
    const massPitch = Math.pow(3.2 / mass, 0.24);
    const dest = this._makeVoiceDest(pan, 0.15 * inten, distGain);

    const floorModes = [
      { f: 56 * massPitch * jitter(0.06) * sp,  q: 2.0, g: 1.12 },
      { f: 108 * massPitch * jitter(0.08) * sp, q: 2.2, g: 0.58 },
    ];
    this._playModalBank(
      this._hertzHeavyBuf,
      now,
      dest,
      floorModes,
      0.82 * inten,
      (0.80 + 0.24 * inten) * massPitch,
      true
    );

    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      (220 + 250 * inten) * massPitch * jitter(0.09),
      0.88,
      0.50 * inten,
      0.0018,
      0.032 + 0.015 * inten
    );

    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      (780 + 520 * inten) * jitter(0.14),
      1.1,
      0.14 * inten,
      0.0008,
      0.012
    );

    // Subtle beanbag sand/crumb-rubber settling shift on floor thud
    this._playNoiseBurst(
      this._pinkBuf,
      now + 0.006,
      dest,
      'bandpass',
      (1250 + 350 * inten) * jitter(0.14),
      1.5,
      0.10 * inten,
      0.009,
      0.072
    );
  }

  /**
   * 5. MEDICINE BALL AIR WHOOSH: dark aerodynamic rush of a heavy 22 cm ball hurled through air.
   */
  _playWhoosh(ev, sp, pan, distGain = 1.0) {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const dest = this._makeVoiceDest(pan, 0.0, distGain);

    const n = ctx.createBufferSource();
    n.buffer = this._pinkBuf;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.Q.value = 0.75;
    bp.frequency.setValueAtTime(95 * sp, now);
    bp.frequency.exponentialRampToValueAtTime((195 + Math.random() * 50) * sp, now + 0.065);
    bp.frequency.exponentialRampToValueAtTime(80 * sp, now + 0.18);

    const g = ctx.createGain();
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(0.13, now + 0.055);
    g.gain.exponentialRampToValueAtTime(0.0005, now + 0.185);

    n.connect(bp);
    bp.connect(g);
    g.connect(dest);
    n.start(now, Math.random() * 1.4, 0.20);
  }

  /**
   * 6. MEDICINE BALL SMACKING A JUGGLING BALL MID-AIR: crisp dense rubber-on-rubber knock.
   */
  _playMedBallBall(ev, sp, pan, distGain = 1.0) {
    const now = this.ctx.currentTime;
    const inten = clamp(ev.intensity || 0.8, 0.25, 1.0);
    const dest = this._makeVoiceDest(pan, 0.0, distGain);

    const modes = [
      { f: 185 * jitter(0.08) * sp, q: 3.4, g: 0.92 },
      { f: 410 * jitter(0.10) * sp, q: 3.2, g: 0.48 },
    ];
    this._playModalBank(this._hertzShortBuf, now, dest, modes, 0.88 * inten, 1.0 * jitter(0.08), false);

    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      880 * jitter(0.14),
      1.1,
      0.38 * inten,
      0.0009,
      0.015
    );
  }

  /**
   * Realistic struggling/stalling high-torque actuator cutout when a fallen robot hits concrete:
   * Gritty low-mid planetary gearbox grind + motor power-cut droop (NOT a cartoon whistle!).
   */
  _playFallSpindown(sp, pan, distGain = 1.0) {
    const ctx = this.ctx;
    const now = ctx.currentTime + 0.02;
    const dest = this._makeVoiceDest(pan, 0.25, distGain);

    // A. Mechanical planetary gear stall/grind slowing to a dead stop
    const gear = ctx.createBufferSource();
    gear.buffer = this._legGearBuf;
    gear.loop = true;
    gear.playbackRate.setValueAtTime(1.18 * sp, now);
    gear.playbackRate.exponentialRampToValueAtTime(0.32 * sp, now + 0.36);

    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(780 * sp, now);
    lp.frequency.exponentialRampToValueAtTime(170 * sp, now + 0.36);
    lp.Q.value = 1.2;

    const gGear = ctx.createGain();
    gGear.gain.setValueAtTime(0.0001, now);
    gGear.gain.linearRampToValueAtTime(0.32, now + 0.025);
    gGear.gain.exponentialRampToValueAtTime(0.0008, now + 0.40);

    gear.connect(lp);
    lp.connect(gGear);
    gGear.connect(dest);
    gear.start(now, Math.random() * 1.2, 0.42);

    // B. Subtle grounded low-mid motor inverter droop underneath the gear stall
    const osc = ctx.createOscillator();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(185 * jitter(0.08) * sp, now);
    osc.frequency.exponentialRampToValueAtTime(52 * sp, now + 0.34);

    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(340 * sp, now);
    bp.frequency.exponentialRampToValueAtTime(115 * sp, now + 0.34);
    bp.Q.value = 1.6;

    const gOsc = ctx.createGain();
    gOsc.gain.setValueAtTime(0.0001, now);
    gOsc.gain.linearRampToValueAtTime(0.18, now + 0.02);
    gOsc.gain.exponentialRampToValueAtTime(0.0006, now + 0.36);

    osc.connect(bp);
    bp.connect(gOsc);
    gOsc.connect(dest);
    osc.start(now);
    osc.stop(now + 0.39);
  }

  /**
   * 7. WEIGHTED LAB-FLOOR ROBOT FALL & CRASH:
   *    35 kg Unitree G1 slamming onto dense gridded robotics-lab floor tiles — steep 95 Hz
   *    24 dB/oct HPF eliminates muddy sub-bass while delivering loud, unmistakable floor impact:
   *    tight 115–220 Hz upper-bass deck thump, crisp ABS shell smack/crack (700 Hz–3.2 kHz),
   *    heavy bolted cast-aluminum frame clank, articulated limb settles, and actuator stall-cutout.
   */
  _playCrash(ev, sp, pan, distGain = 1.0) {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const inten = clamp(ev.intensity || 0.85, 0.35, 1.0);
    // Lift mid-force falls (e.g. 0.4–0.6) so floor hits read clearly over Clank-O speech & sparks
    const punch = Math.pow(inten, 0.62);
    const part = ev.part || 'torso';

    const ps = {
      torso: { fMul: 1.00, gMul: 1.05, weight: 1.00, settles: 3 },
      leg:   { fMul: 1.22, gMul: 0.92, weight: 0.72, settles: 2 },
      arm:   { fMul: 1.52, gMul: 0.82, weight: 0.45, settles: 2 },
      head:  { fMul: 1.78, gMul: 0.78, weight: 0.38, settles: 1 },
    }[part] || { fMul: 1.00, gMul: 1.05, weight: 1.00, settles: 3 };

    const dest = this._makeHighPassedDest(pan, 95, 0.22 * punch, distGain * 1.85 * ps.gMul);

    // A. Tight, punchy non-sub floor-deck thump (115–220 Hz, fast 55ms decay — zero sub boom!)
    if (ps.weight >= 0.42) {
      const thump = ctx.createOscillator();
      thump.type = 'triangle';
      const fHi = clamp(195 * ps.fMul * jitter(0.06) * sp, 110, 420);
      const fLo = clamp(106 * ps.fMul * sp, 95, 240);
      thump.frequency.setValueAtTime(fHi, now);
      thump.frequency.exponentialRampToValueAtTime(fLo, now + 0.048);
      const gThump = ctx.createGain();
      gThump.gain.setValueAtTime(0.0001, now);
      gThump.gain.linearRampToValueAtTime(0.68 * ps.weight * punch, now + 0.002);
      gThump.gain.exponentialRampToValueAtTime(0.0008, now + 0.068);
      thump.connect(gThump);
      gThump.connect(dest);
      thump.start(now);
      thump.stop(now + 0.08);
    }

    this._playModalBank(
      this._hertzMedBuf,
      now,
      dest,
      [
        { f: 122 * ps.fMul * jitter(0.06) * sp, q: 1.9, g: 1.35 * ps.weight },
        { f: 215 * ps.fMul * jitter(0.07) * sp, q: 2.4, g: 1.15 * (0.45 + 0.55 * ps.weight) },
      ],
      1.35 * punch,
      0.98,
      true
    );
    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      195 * ps.fMul * sp,
      1.05,
      0.78 * ps.weight * punch,
      0.0008,
      0.044
    );

    // B. Loud, crisp ABS/polycarbonate shell SMACK + hard floor-contact crack (cuts right through speech!)
    this._playNoiseBurst(
      this._pinkBuf,
      now,
      dest,
      'bandpass',
      840 * ps.fMul * jitter(0.12) * sp,
      0.72,
      1.42 * punch,
      0.0004,
      0.030 + 0.012 * inten
    );
    this._playNoiseBurst(
      this._whiteBuf,
      now,
      dest,
      'bandpass',
      2350 * jitter(0.15) * sp,
      0.85,
      0.92 * punch,
      0.00025,
      0.015 + 0.006 * inten
    );

    // C. Heavy bolted cast-aluminum frame & actuator-housing CLANK (unmistakable 35 kg machine!)
    const f0 = 255 * ps.fMul;
    this._playModalBank(
      this._hertzSharpBuf,
      now,
      dest,
      [
        { f: f0 * 1.00 * jitter(0.07) * sp, q: 5.5, g: 1.15 },
        { f: f0 * 1.78 * jitter(0.08) * sp, q: 7.2, g: 0.96 },
        { f: f0 * 2.95 * jitter(0.09) * sp, q: 8.5, g: 0.72 },
        { f: f0 * 4.50 * jitter(0.10) * sp, q: 8.0, g: 0.44 },
        { f: f0 * 6.40 * jitter(0.11) * sp, q: 7.5, g: 0.24 },
      ],
      1.42 * punch,
      1.04,
      true
    );

    // D. Articulated secondary limb clatter & floor settles
    for (let i = 0; i < ps.settles; i++) {
      const dt = 0.036 + i * 0.052 + Math.random() * 0.020;
      const sg = (0.76 * Math.pow(0.62, i)) * punch;
      const sPan = clamp(pan + (i % 2 ? 0.24 : -0.24), -0.92, 0.92);
      const sDest = this._makeHighPassedDest(sPan, 125, 0.12, distGain * 1.45 * ps.gMul);
      this._playModalBank(
        this._hertzMedBuf,
        now + dt,
        sDest,
        [
          { f: 185 * ps.fMul * jitter(0.09) * sp, q: 2.4, g: 0.78 * ps.weight },
          { f: 370 * ps.fMul * jitter(0.10) * sp, q: 6.4, g: 0.76 },
          { f: 820 * ps.fMul * jitter(0.12) * sp, q: 7.2, g: 0.48 },
        ],
        sg,
        1.04,
        true
      );
      this._playNoiseBurst(
        this._pinkBuf,
        now + dt,
        sDest,
        'bandpass',
        980 * jitter(0.15) * sp,
        0.90,
        0.72 * sg,
        0.0004,
        0.020
      );
      this._playNoiseBurst(
        this._whiteBuf,
        now + dt,
        sDest,
        'bandpass',
        2100 * jitter(0.16) * sp,
        1.0,
        0.38 * sg,
        0.00025,
        0.010
      );
    }

    // E. One-shot gritty actuator stall/cutout on the main floor slam!
    if (!this._fallSpindownPlayed && (part === 'torso' || part === 'head' || inten > 0.55)) {
      this._fallSpindownPlayed = true;
      this._playFallSpindown(sp, pan, distGain * 1.15);
    }
  }

  /**
   * 8. SHORT-CIRCUIT JOINT SPARKS: crisp high-voltage electric arc snaps + sputtering
   *    hot-spark crackle synced 1:1 with the 3D joint spark spray & point-light flashes!
   */
  _playSpark(ev, sp, pan, distGain = 1.0) {
    const ctx = this.ctx;
    const startDelay = clamp(ev.delay || 0, 0, 0.15);
    const now = ctx.currentTime + startDelay;
    const compact = Boolean(ev.compact);
    const inten = clamp(ev.intensity || 0.75, 0.30, 1.0);
    const dest = this._makeVoiceDest(pan, (compact ? 0.34 : 0.28) * inten, distGain);

    // Compact hit sparks: 1-2 crisp short electrical snaps; floor-crash short-circuit: 2-5 sputtering zaps
    const nZaps = compact
      ? (1 + (Math.random() < 0.7 ? 1 : 0))
      : (2 + Math.floor(Math.random() * 4));
    let t = now;
    for (let z = 0; z < nZaps; z++) {
      const zapG = inten * (z === 0 ? 1.0 : 0.48 + Math.random() * 0.45);
      const dur = compact ? (0.012 + Math.random() * 0.018) : (0.016 + Math.random() * 0.028);

      // A. High-voltage 110-175 Hz electric arc buzz harshly bandpassed into crisp zap!
      const arc = ctx.createOscillator();
      arc.type = 'sawtooth';
      arc.frequency.setValueAtTime((108 + Math.random() * 72) * sp, t);
      arc.frequency.exponentialRampToValueAtTime((82 + Math.random() * 45) * sp, t + dur);

      const bpArc = ctx.createBiquadFilter();
      bpArc.type = 'bandpass';
      bpArc.frequency.value = (2100 + Math.random() * 2400) * sp;
      bpArc.Q.value = 1.8 + Math.random() * 1.6;

      const gArc = ctx.createGain();
      gArc.gain.setValueAtTime(0.0001, t);
      gArc.gain.linearRampToValueAtTime(0.32 * zapG, t + 0.0012);
      gArc.gain.exponentialRampToValueAtTime(0.0005, t + dur);

      arc.connect(bpArc);
      bpArc.connect(gArc);
      gArc.connect(dest);
      arc.start(t);
      arc.stop(t + dur + 0.008);

      // B. Sharp hot-spark electrical crackle / pop (3.2 - 7.8 kHz white noise snap)
      this._playNoiseBurst(
        this._whiteBuf,
        t,
        dest,
        'bandpass',
        (3400 + Math.random() * 4200) * sp,
        1.1,
        0.48 * zapG,
        0.0004,
        0.008 + Math.random() * 0.016
      );

      // C. Crisp discharge transient tick (makes every spark burst feel electric & snappy)
      if (z === 0 || Math.random() < 0.55) {
        this._playModalBank(
          this._hertzSharpBuf,
          t,
          dest,
          [
            { f: (1850 + Math.random() * 1400) * sp, q: 6.5, g: 0.42 },
            { f: (4200 + Math.random() * 2200) * sp, q: 5.0, g: 0.36 },
          ],
          0.65 * zapG,
          1.25,
          false
        );
      }

      t += 0.014 + Math.random() * 0.036;
    }

    // D. Trailing hot-ember sizzle fizzle
    this._playNoiseBurst(
      this._whiteBuf,
      now + 0.005,
      dest,
      'highpass',
      4600,
      0.8,
      (compact ? 0.17 : 0.14) * inten,
      0.0025,
      compact ? (0.038 + Math.random() * 0.032) : (0.065 + Math.random() * 0.065)
    );
  }

  /**
   * 9. ROBOT POP-APART EXPLOSION INTO CONSTITUENT PARTS (10% chance, 1s after floor impact):
   *    Tight, punchy internal short-circuit pop + shearing aluminum hardware snap +
   *    spark crackle + constituent robot parts landing, bouncing, and clattering on concrete!
   */
  _playExplosion(ev, sp, pan, distGain = 1.0) {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const dest = this._makeVoiceDest(pan, 0.52, distGain);

    // A. Tight, punchy internal pressure thump (crisp mechanical pop, not a movie TNT bomb!)
    const sub = ctx.createOscillator();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(98 * jitter(0.06) * sp, now);
    sub.frequency.exponentialRampToValueAtTime(28 * sp, now + 0.22);
    const gSub = ctx.createGain();
    gSub.gain.setValueAtTime(0.0001, now);
    gSub.gain.linearRampToValueAtTime(0.68, now + 0.003);
    gSub.gain.exponentialRampToValueAtTime(0.0008, now + 0.36);
    sub.connect(gSub);
    gSub.connect(dest);
    sub.start(now);
    sub.stop(now + 0.40);

    // B. Compact muffled burst (internal capacitor/actuator pop over 0.38s)
    const popSrc = ctx.createBufferSource();
    popSrc.buffer = this._pinkBuf;
    const popLp = ctx.createBiquadFilter();
    popLp.type = 'lowpass';
    popLp.Q.value = 0.8;
    popLp.frequency.setValueAtTime(1150 * sp, now);
    popLp.frequency.exponentialRampToValueAtTime(125 * sp, now + 0.32);

    const gPop = ctx.createGain();
    gPop.gain.setValueAtTime(0.0001, now);
    gPop.gain.linearRampToValueAtTime(0.88, now + 0.003);
    gPop.gain.exponentialRampToValueAtTime(0.001, now + 0.40);

    popSrc.connect(popLp);
    popLp.connect(gPop);
    if (ctx.createWaveShaper && this._softClipCurve) {
      const shaper = ctx.createWaveShaper();
      shaper.curve = this._softClipCurve;
      gPop.connect(shaper);
      shaper.connect(dest);
    } else {
      gPop.connect(dest);
    }
    popSrc.start(now, Math.random() * 0.8, 0.44);

    // C. Crisp electrical pop crack + popping bolts / aluminum chassis separation
    this._playNoiseBurst(this._whiteBuf, now, dest, 'bandpass', 2400 * sp, 0.7, 0.68, 0.0004, 0.032);
    this._playNoiseBurst(this._pinkBuf,  now + 0.002, dest, 'bandpass', 580 * sp, 0.75, 0.74, 0.001, 0.11);

    const popModes = [
      { f: 185 * jitter(0.08) * sp,  q: 5.5,  g: 0.72 },
      { f: 415 * jitter(0.09) * sp,  q: 7.5,  g: 0.62 },
      { f: 840 * jitter(0.09) * sp,  q: 9.5,  g: 0.50 },
      { f: 1620 * jitter(0.10) * sp, q: 10.5, g: 0.36 },
      { f: 2850 * jitter(0.11) * sp, q: 9.5,  g: 0.24 },
    ];
    this._playModalBank(this._hertzSharpBuf, now + 0.003, dest, popModes, 0.88, 0.96, true);

    // Brief hot-spark sizzle
    this._playNoiseBurst(this._whiteBuf, now + 0.012, dest, 'highpass', 3900, 0.8, 0.26, 0.003, 0.22);

    // D. Constituent robot parts landing, bouncing, and clattering on the concrete floor!
    //    Timed to match the gentler 0.85-2.25 m/s vertical pop arcs (~0.26-0.55s first landings)
    const debrisParts = [
      // Heavy torso/pelvis chunk
      { kind: 'heavy', panOff: -0.20 + Math.random() * 0.40, t0: 0.26 + Math.random() * 0.08, bounces: [0, 0.23, 0.38], baseF: 215 },
      // Severed leg assembly
      { kind: 'med',   panOff: -0.58 + Math.random() * 0.30, t0: 0.33 + Math.random() * 0.10, bounces: [0, 0.20, 0.33, 0.42], baseF: 430 },
      // Severed arm + forearm
      { kind: 'med',   panOff:  0.28 + Math.random() * 0.36, t0: 0.38 + Math.random() * 0.12, bounces: [0, 0.19, 0.31, 0.40], baseF: 590 },
      // Head / sensor visor shell
      { kind: 'shell', panOff: -0.42 + Math.random() * 0.84, t0: 0.47 + Math.random() * 0.14, bounces: [0, 0.22, 0.37, 0.48, 0.56], baseF: 880 },
      // Small hands / wrists / sheared bolts skittering across concrete
      { kind: 'bolt',  panOff: -0.65 + Math.random() * 1.30, t0: 0.44 + Math.random() * 0.16, bounces: [0, 0.13, 0.23, 0.31, 0.38, 0.44], baseF: 1550 },
    ];

    for (const part of debrisParts) {
      const pPan = clamp(pan + part.panOff, -0.90, 0.90);
      const pDest = this._makeVoiceDest(pPan, 0.28, distGain);
      const isHeavy = part.kind === 'heavy';
      const isBolt = part.kind === 'bolt';

      for (let b = 0; b < part.bounces.length; b++) {
        const bt = now + part.t0 + part.bounces[b] + (Math.random() - 0.5) * 0.022;
        const decay = Math.pow(0.56, b);
        const g = (isHeavy ? 0.52 : isBolt ? 0.22 : 0.36) * decay;
        const f0 = part.baseF * jitter(0.08) * sp;

        if (!isBolt) {
          this._playModalBank(
            isHeavy ? this._hertzHeavyBuf : this._hertzMedBuf,
            bt,
            pDest,
            [
              { f: (isHeavy ? 72 : 118) * jitter(0.10) * sp, q: 1.7, g: isHeavy ? 1.10 : 0.60 },
              { f: (isHeavy ? 150 : 235) * jitter(0.10) * sp, q: 2.2, g: isHeavy ? 0.72 : 0.42 },
            ],
            g,
            0.95,
            false
          );
        }

        this._playModalBank(
          this._hertzSharpBuf,
          bt,
          pDest,
          [
            { f: f0 * 1.00, q: isBolt ? 18.0 : 12.0, g: 0.52 },
            { f: f0 * 2.31, q: isBolt ? 20.0 : 14.0, g: 0.44 },
            { f: f0 * 3.87, q: isBolt ? 16.0 : 12.0, g: 0.32 },
            { f: Math.min(7600, f0 * 5.73), q: 10.0, g: 0.20 },
          ],
          g * (isBolt ? 1.0 : 0.70),
          1.05 + Math.random() * 0.2,
          false
        );

        this._playNoiseBurst(
          this._whiteBuf,
          bt,
          pDest,
          'bandpass',
          (isHeavy ? 950 : isBolt ? 3600 : 1950) * jitter(0.18) * sp,
          1.2,
          g * (isHeavy ? 0.78 : 0.54),
          0.0004,
          isHeavy ? 0.032 : 0.015
        );
      }
    }
  }

  /** Play a spatialized Clank-O speech clip from the robot's 3D head position. */
  _playVoiceKey(key, pan, distGain, simSpeed, baseGain = 1.35, hallSend = 0.20, category = 'other') {
    if (!this.ctx || this._explodedThisEpisode) return;
    this._stopActiveSpeech();
    const seq = this._speechSeq;

    const buf = this._voiceBuffers.get(key);
    if (!buf) {
      // Fallback: decode on demand if raw bytes arrived before AudioContext unlocked
      const raw = this._voiceRawBytes.get(key);
      if (raw && typeof this.ctx.decodeAudioData === 'function') {
        this._pendingSpeech = { category, seq };
        this._decodeAudioBuffer(raw).then((decoded) => {
          this._voiceBuffers.set(key, decoded);
          if (this._speechSeq !== seq) return;
          this._pendingSpeech = null;
          this._playVoiceKey(key, pan, distGain, simSpeed, baseGain, hallSend, category);
        }).catch((err) => {
          if (this._pendingSpeech && this._pendingSpeech.seq === seq) {
            this._pendingSpeech = null;
          }
          console.warn('[Clank-O] On-demand decode failed:', key, err);
        });
      }
      return;
    }

    const ctx = this.ctx;
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    // Keep normal speed at 1.0x; gently slow speech during 0.5x/0.25x slow-mo!
    const rate = simSpeed < 0.9 ? 0.68 + 0.32 * simSpeed : 1.0;
    src.playbackRate.value = rate;

    const gainNode = ctx.createGain();
    gainNode.gain.value = clamp(baseGain * distGain, 0.08, 2.6);
    src.connect(gainNode);

    let panNode = null;
    let outNode = gainNode;
    if (ctx.createStereoPanner) {
      panNode = ctx.createStereoPanner();
      panNode.pan.value = clamp(pan, -0.95, 0.95);
      gainNode.connect(panNode);
      outNode = panNode;
    }
    outNode.connect(this.dryBus);

    if (hallSend > 0 && this.hallBus) {
      const send = ctx.createGain();
      send.gain.value = hallSend * (0.65 + 0.35 / Math.max(0.35, distGain));
      outNode.connect(send);
      send.connect(this.hallBus);
    }

    const endTime = now + (buf.duration || 1.2) / Math.max(0.25, rate);
    const active = { src, gainNode, panNode, baseGain, category, endTime };
    this._activeSpeech = active;
    src.onended = () => {
      if (this._activeSpeech === active) {
        this._activeSpeech = null;
      }
    };
    src.start(now);
  }

  /** Dispatch physical audio events produced by a 50 Hz MuJoCo step. */
  processEvents(events, simSpeed, camera) {
    if (!events || !events.length || this.muted || !this.isRunning()) {
      return;
    }
    const sp = 0.76 + 0.24 * simSpeed;
    const nowMs = typeof performance !== 'undefined' ? performance.now() : this.ctx.currentTime * 1000;

    for (const ev of events) {
      const fallbackPan = ev.type === 'catch' ? (ev.hand === 0 ? -0.26 : 0.26) : (ev.pan || 0);
      const { pan, distGain } = this._computeSpatial(ev.pos, camera, fallbackPan);
      if (ev.type === 'catch') {
        const hi = ev.hand === 0 ? 0 : 1;
        if (nowMs - this._lastCatchMs[hi] < 65) continue;
        this._lastCatchMs[hi] = nowMs;
        this._playCatch(ev, sp, pan, distGain);
      } else if (ev.type === 'drop') {
        this._playDrop(ev, sp, pan, distGain);
      } else if (ev.type === 'medhit') {
        this._playMedHit(ev, sp, pan, distGain);
      } else if (ev.type === 'medball_ball') {
        this._playMedBallBall(ev, sp, pan, distGain);
      } else if (ev.type === 'medbounce') {
        this._playMedBounce(ev, sp, pan, distGain);
      } else if (ev.type === 'whoosh') {
        this._playWhoosh(ev, sp, pan, distGain);
      } else if (ev.type === 'crash') {
        this._playCrash(ev, sp, pan, distGain);
      } else if (ev.type === 'spark') {
        this._playSpark(ev, sp, pan, distGain);
      } else if (ev.type === 'explode') {
        this._explodedThisEpisode = true;
        this._stopActiveSpeech(true);
        this._playExplosion(ev, sp, pan, distGain);
      } else if (ev.type === 'voice_milestone') {
        const key = `bin_${ev.catches}`;
        if (this._voiceBuffers.has(key) || this._voiceRawBytes.has(key)) {
          this._playVoiceKey(key, pan, distGain, simSpeed, 0.88, 0.16, 'milestone');
        }
      } else if (ev.type === 'voice_record') {
        if (this._recordVoiceKeys.length > 0) {
          let idx = Math.floor(Math.random() * this._recordVoiceKeys.length);
          if (this._recordVoiceKeys.length > 1 && idx === this._lastRecIdx) {
            idx = (idx + 1) % this._recordVoiceKeys.length;
          }
          this._lastRecIdx = idx;
          this._playVoiceKey(this._recordVoiceKeys[idx], pan, distGain, simSpeed, 0.92, 0.18, 'record');
        }
      } else if (ev.type === 'voice_so_close') {
        if (this._voiceBuffers.has('so_close') || this._voiceRawBytes.has('so_close')) {
          this._playVoiceKey('so_close', pan, distGain, simSpeed, 0.92, 0.22, 'fall');
        }
      } else if (ev.type === 'voice_fall') {
        if (this._fallVoiceKeys.length > 0) {
          let idx = Math.floor(Math.random() * this._fallVoiceKeys.length);
          if (this._fallVoiceKeys.length > 1 && idx === this._lastFallIdx) {
            idx = (idx + 1) % this._fallVoiceKeys.length;
          }
          this._lastFallIdx = idx;
          this._playVoiceKey(this._fallVoiceKeys[idx], pan, distGain, simSpeed, 0.96, 0.24, 'fall');
        }
      }
    }
  }
}
