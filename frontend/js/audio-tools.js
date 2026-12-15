/**
 * Audio mini-player waveform controller & instant sample media generators.
 */
(function (global) {
  class MiniAudioPlayer {
    constructor(canvas, timeEl, playBtn, iconPlay, iconPause) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.timeEl = timeEl;
      this.playBtn = playBtn;
      this.iconPlay = iconPlay;
      this.iconPause = iconPause;

      this.audio = new Audio();
      this.objectUrl = null;
      this.peaks = [];
      this.rafId = null;

      this._bind();
    }

    _bind() {
      this.playBtn.addEventListener("click", () => this.toggle());

      this.canvas.addEventListener("click", (e) => {
        if (!this.audio.duration) return;
        const rect = this.canvas.getBoundingClientRect();
        const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
        this.audio.currentTime = ratio * this.audio.duration;
        this.draw();
        this._updateTime();
      });

      this.audio.addEventListener("loadedmetadata", () => this._updateTime());
      this.audio.addEventListener("ended", () => {
        this._setPlaying(false);
        this.audio.currentTime = 0;
        this.draw();
        this._updateTime();
      });
    }

    async load(file) {
      this.reset();
      this.objectUrl = URL.createObjectURL(file);
      this.audio.src = this.objectUrl;
      this.peaks = await this._decodePeaks(file);
      this.draw();
      this._updateTime();
    }

    async _decodePeaks(file) {
      const bars = 68;
      try {
        const AudioCtx = global.AudioContext || global.webkitAudioContext;
        if (!AudioCtx) throw new Error("Unsupported");
        const ctx = new AudioCtx();
        const buf = await file.arrayBuffer();
        const decoded = await ctx.decodeAudioData(buf);
        const samples = decoded.getChannelData(0);
        const step = Math.max(1, Math.floor(samples.length / bars));
        const peaks = [];
        for (let i = 0; i < bars; i++) {
          let peak = 0;
          const start = i * step;
          const end = Math.min(samples.length, start + step);
          for (let j = start; j < end; j++) {
            const v = Math.abs(samples[j]);
            if (v > peak) peak = v;
          }
          peaks.push(Math.max(0.1, Math.min(1, peak)));
        }
        await ctx.close();
        return peaks;
      } catch {
        return Array.from({ length: bars }, (_, idx) => 0.25 + 0.55 * Math.abs(Math.sin(idx * 0.42)));
      }
    }

    toggle() {
      if (!this.audio.src) return;
      if (this.audio.paused) {
        this.audio.play().then(() => {
          this._setPlaying(true);
          this._tick();
        }).catch(() => {});
      } else {
        this.audio.pause();
        this._setPlaying(false);
        if (this.rafId) cancelAnimationFrame(this.rafId);
      }
    }

    _tick() {
      if (this.audio.paused) return;
      this._updateTime();
      this.draw();
      this.rafId = requestAnimationFrame(() => this._tick());
    }

    _setPlaying(playing) {
      this.iconPlay.classList.toggle("hidden", playing);
      this.iconPause.classList.toggle("hidden", !playing);
    }

    _updateTime() {
      const cur = this.audio.currentTime || 0;
      const dur = Number.isFinite(this.audio.duration) ? this.audio.duration : 0;
      this.timeEl.textContent = `${fmtTime(cur)} / ${fmtTime(dur)}`;
    }

    draw() {
      const { canvas, ctx, peaks } = this;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      if (!peaks.length) return;

      const dur = Number.isFinite(this.audio.duration) && this.audio.duration > 0 ? this.audio.duration : 0;
      const progress = dur > 0 ? this.audio.currentTime / dur : 0;
      const gap = 3;
      const barW = (w - gap * (peaks.length - 1)) / peaks.length;
      const midY = h / 2;

      peaks.forEach((p, idx) => {
        const x = idx * (barW + gap);
        const barH = Math.max(5, p * (h * 0.8));
        const y = midY - barH / 2;
        const pct = idx / peaks.length;

        if (pct <= progress) {
          ctx.fillStyle = "#06B6D4";
        } else {
          ctx.fillStyle = "rgba(129, 140, 248, 0.55)";
        }

        roundBar(ctx, x, y, Math.max(2, barW), barH, 2);
      });
    }

    reset() {
      if (this.rafId) cancelAnimationFrame(this.rafId);
      this.audio.pause();
      this.audio.removeAttribute("src");
      this.audio.load();
      if (this.objectUrl) {
        URL.revokeObjectURL(this.objectUrl);
        this.objectUrl = null;
      }
      this.peaks = [];
      this._setPlaying(false);
      this.timeEl.textContent = "00:00 / 00:00";
      this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    }
  }

  function roundBar(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
    ctx.fill();
  }

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "00:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  /** Generate a realistic portrait-style sample PNG file for instant testing */
  function createSampleImageFile() {
    return new Promise((resolve) => {
      const c = document.createElement("canvas");
      c.width = 480;
      c.height = 480;
      const ctx = c.getContext("2d");

      // Soft studio backdrop gradient
      const bg = ctx.createLinearGradient(0, 0, 480, 480);
      bg.addColorStop(0, "#1e293b");
      bg.addColorStop(1, "#0f172a");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, 480, 480);

      // Subtle rim glow
      const glow = ctx.createRadialGradient(240, 210, 40, 240, 210, 220);
      glow.addColorStop(0, "rgba(99, 102, 241, 0.38)");
      glow.addColorStop(1, "rgba(6, 182, 212, 0)");
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, 480, 480);

      // Stylized silhouette portrait
      ctx.fillStyle = "#334155";
      ctx.beginPath();
      ctx.arc(240, 430, 155, Math.PI, 0);
      ctx.fill();

      const skin = ctx.createLinearGradient(170, 110, 310, 290);
      skin.addColorStop(0, "#e2b89b");
      skin.addColorStop(1, "#c99576");
      ctx.fillStyle = skin;
      ctx.beginPath();
      ctx.ellipse(240, 200, 74, 92, 0, 0, Math.PI * 2);
      ctx.fill();

      // Hair crown
      ctx.fillStyle = "#1e1b24";
      ctx.beginPath();
      ctx.ellipse(240, 146, 78, 52, 0, Math.PI, 0);
      ctx.fill();

      // Eyes & expression
      ctx.fillStyle = "#1e293b";
      ctx.beginPath();
      ctx.arc(212, 192, 7, 0, Math.PI * 2);
      ctx.arc(268, 192, 7, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#8a5a44";
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(240, 232, 22, 0.2, Math.PI - 0.2);
      ctx.stroke();

      c.toBlob((blob) => {
        resolve(new File([blob], "sample-portrait.png", { type: "image/png" }));
      }, "image/png");
    });
  }

  /** Generate a 3-second harmonic voice-like WAV sample file */
  function createSampleAudioFile() {
    const sampleRate = 22050;
    const durationSec = 3.0;
    const numSamples = Math.floor(sampleRate * durationSec);
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, numSamples * 2, true);

    for (let i = 0; i < numSamples; i++) {
      const t = i / sampleRate;
      const envelope = Math.sin(Math.PI * (t / durationSec)) * (0.65 + 0.35 * Math.sin(2 * Math.PI * 2.5 * t));
      const pitch = 155 + 18 * Math.sin(2 * Math.PI * 1.4 * t);
      const wave =
        0.55 * Math.sin(2 * Math.PI * pitch * t) +
        0.3 * Math.sin(2 * Math.PI * pitch * 2 * t) +
        0.15 * Math.sin(2 * Math.PI * pitch * 3 * t);
      const sample = Math.max(-1, Math.min(1, wave * envelope * 0.6));
      view.setInt16(44 + i * 2, sample * 32767, true);
    }

    const blob = new Blob([buffer], { type: "audio/wav" });
    return new File([blob], "sample-voice-clip.wav", { type: "audio/wav" });
  }

  global.MediaTools = {
    MiniAudioPlayer,
    createSampleImageFile,
    createSampleAudioFile,
  };
})(window);
