// Pokka Mini 1.0 Live Browser Demo — Main Thread Controller
// Mobile-safe (iOS Safari 26 WebGPU + older iOS/Android WASM SIMD128 fallback)

const $ = (id) => document.getElementById(id);

/** @returns {undefined} */
export function bindSynthesizer(node, signal, getSettings, onCpuFallback) {
  const replayAudio = node.querySelector("#replayAudio");
  let worker = null;
  let modelLoaded = false;
  let loadingPromise = null;
  let loadResolve = null;
  let loadReject = null;
  let isSynthesizing = false;
  let activeJobId = 0;

  let audioCtx = null;
  let playerNode = null;
  let workletReady = false;
  let drainingJobId = null;
  let fallbackPlayTime = 0;
  let fallbackSources = [];

  let streamedChunks = [];
  let lastWavUrl = null;
  let pendingPcm = null;
  let waveLevels = new Array(56).fill(0.06);

  function isMobileSafari() {
    const ua = navigator.userAgent || "";
    return /iPhone|iPad|iPod/i.test(ua) && /Safari/i.test(ua) && !/CriOS|FxiOS/i.test(ua);
  }

  // MUST be called synchronously inside a click/tap event handler for iOS Safari audio unlock
  function unlockAudioSync() {
    try {
      if (navigator.audioSession) {
        navigator.audioSession.type = "playback";
      }
    } catch (_) {}
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AC();
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume().catch(() => {});
    }
  }

  async function ensureAudioOutput() {
    if (!audioCtx) unlockAudioSync();
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
      if (signal.aborted) return;
    }
    if (!workletReady && audioCtx.audioWorklet) {
      try {
        await audioCtx.audioWorklet.addModule("/demo/pcm-player-worklet.js");
        if (signal.aborted) return;
        playerNode = new AudioWorkletNode(audioCtx, "pokka-pcm-player", {
          processorOptions: { srcRate: 24000 },
        });
        playerNode.port.onmessage = ({ data }) => {
          if (data.type === "handoff") {
            continueInPlayer(data.id, data.remaining);
            return;
          }
          if (data.type !== "drained" || data.id !== drainingJobId) return;
          drainingJobId = null;
          syncStopButton();
        };
        playerNode.connect(audioCtx.destination);
        workletReady = true;
      } catch (_) {
        workletReady = false;
      }
    }
  }

  function syncStopButton() {
    if (signal.aborted) return;
    $("btnStop").disabled =
      !isSynthesizing && drainingJobId === null && fallbackSources.length === 0 && replayAudio.paused;
  }

  function clearStreamPlayback() {
    pendingPcm = null;
    drainingJobId = null;
    if (playerNode) {
      playerNode.port.postMessage("clear");
    }
    for (const { src } of fallbackSources) {
      try {
        src.stop();
      } catch (_) {}
    }
    fallbackSources = [];
    fallbackPlayTime = audioCtx ? audioCtx.currentTime : 0;
    syncStopButton();
  }

  function playPcmChunk(pcm) {
    if (!audioCtx || !pcm.length) return;
    if (workletReady && playerNode) {
      playerNode.port.postMessage(pcm);
      return;
    }
    // Fallback scheduled AudioBuffer playback if AudioWorklet is unavailable
    const buf = audioCtx.createBuffer(1, pcm.length, 24000);
    buf.getChannelData(0).set(pcm);
    const src = audioCtx.createBufferSource();
    src.buffer = buf;
    src.connect(audioCtx.destination);
    const now = audioCtx.currentTime;
    const startAt = Math.max(now + 0.02, fallbackPlayTime);
    src.start(startAt);
    fallbackPlayTime = startAt + buf.duration;
    fallbackSources.push({ src, startAt });
    src.onended = () => {
      fallbackSources = fallbackSources.filter((s) => s.src !== src);
      if (fallbackSources.length === 0) syncStopButton();
    };
  }

  function trackStreamEnd(id) {
    if (workletReady) {
      drainingJobId = id;
      playerNode.port.postMessage({ type: "drain", id });
    }
    syncStopButton();
  }

  // Count samples actually played, excluding gaps while the worker was producing speech.
  function handOffStream() {
    if (!pendingPcm || replayAudio.currentSrc !== lastWavUrl || !replayAudio.paused) return;
    if (workletReady) {
      playerNode.port.postMessage({ type: "handoff", id: activeJobId });
    } else {
      const now = audioCtx.currentTime;
      const remaining = fallbackSources.reduce((sum, { src, startAt }) => {
        const played = Math.max(0, now - startAt);
        return sum + Math.max(0, src.buffer.duration - played);
      }, 0);
      continueInPlayer(activeJobId, remaining * 24000);
    }
  }

  function continueInPlayer(id, remaining) {
    if (signal.aborted || id !== activeJobId || !pendingPcm) return;
    const pcm = pendingPcm;
    clearStreamPlayback();
    const offset = Math.max(0, pcm.length - Math.round(remaining));
    if (offset >= pcm.length || !replayAudio.paused) return;
    replayAudio.currentTime = offset / 24000;
    replayAudio.play().catch((error) => {
      // Some browsers require another gesture for media playback. Keep the stream audible.
      if (signal.aborted || id !== activeJobId || error.name === "AbortError") return;
      playPcmChunk(pcm.subarray(offset));
      trackStreamEnd(id);
    });
    syncStopButton();
  }

  function encodeWav(pcm, sr = 24000) {
    const buf = new ArrayBuffer(44 + pcm.length * 2);
    const v = new DataView(buf);
    const wStr = (o, s) => {
      for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i));
    };
    wStr(0, "RIFF");
    v.setUint32(4, 36 + pcm.length * 2, true);
    wStr(8, "WAVE");
    wStr(12, "fmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true);
    v.setUint16(22, 1, true);
    v.setUint32(24, sr, true);
    v.setUint32(28, sr * 2, true);
    v.setUint16(32, 2, true);
    v.setUint16(34, 16, true);
    wStr(36, "data");
    v.setUint32(40, pcm.length * 2, true);
    let off = 44;
    for (let i = 0; i < pcm.length; i++, off += 2) {
      const s = Math.max(-1, Math.min(1, pcm[i]));
      v.setInt16(off, Math.round(s * 32767), true);
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  function drawWave() {
    const canvas = $("waveCanvas");
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 600;
    const h = canvas.clientHeight || 58;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);

    const n = waveLevels.length;
    const gap = 3;
    const barW = Math.max(2, (w - gap * (n - 1) - 16) / n);
    const startX = (w - (barW * n + gap * (n - 1))) / 2;
    for (let i = 0; i < n; i++) {
      const amp = Math.max(0.07, Math.min(1, waveLevels[i]));
      const bh = amp * (h - 16);
      const x = startX + i * (barW + gap);
      const y = (h - bh) / 2;
      ctx.fillStyle = isSynthesizing ? "#ff8052" : "#7b7c74";
      ctx.beginPath();
      ctx.roundRect(x, y, barW, bh, 2);
      ctx.fill();
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
  }

  function pushWaveChunk(pcm) {
    let sum = 0;
    for (let i = 0; i < pcm.length; i += 8) {
      sum += pcm[i] * pcm[i];
    }
    const rms = Math.sqrt(sum / Math.max(1, pcm.length / 8));
    const level = Math.min(1, rms * 4.2 + 0.08);
    waveLevels.shift();
    waveLevels.push(level);
    drawWave();
  }

  function setStatus(text, live = false) {
    const el = $("monitorStatus");
    el.textContent = text;
    el.classList.toggle("live", live);
  }

  function initWorker() {
    worker = new Worker("/demo/worker.js", { type: "module" });
    worker.onmessage = (e) => {
      if (signal.aborted) return;
      const msg = e.data || {};
      if (msg.type === "capabilities") {
        const gpuBadge = $("badgeGpu");
        if (msg.hasNavigatorGpu) {
          gpuBadge.textContent = "WebGPU detected";
        } else {
          const note = isMobileSafari()
            ? "CPU fallback (iOS 26+ enables WebGPU)"
            : "WebGPU unavailable · CPU fallback";
          gpuBadge.textContent = note;
          onCpuFallback();
        }

        if (msg.cached) {
          $("loadTitle").textContent = "Pokka Mini is cached in your browser";
          $("loadSub").textContent = "132 MB, ready offline";
          $("btnLoad").textContent = "Load from cache";
          $("btnClearCache").hidden = false;
        }
        return;
      }

      if (msg.type === "progress") {
        $("progressWrap").hidden = false;
        $("progressFill").style.width = `${msg.pct.toFixed(1)}%`;
        $("loadSub").textContent = msg.stage;
        setStatus(msg.stage, true);
        return;
      }

      if (msg.type === "loaded") {
        modelLoaded = true;
        loadingPromise = null;
        $("progressWrap").hidden = true;
        const sec = (msg.elapsedMs / 1000).toFixed(1);
        $("loadTitle").textContent = msg.hasWebGpu ? "Ready on WebGPU" : "Ready on WASM SIMD128 (CPU)";
        $("loadSub").textContent = msg.fromCache
          ? `Loaded from browser cache in ${sec} s`
          : `Downloaded in ${sec} s. Repeat visits load offline.`;
        $("btnLoad").hidden = true;
        $("btnClearCache").hidden = false;

        const gpuBadge = $("badgeGpu");
        if (msg.hasWebGpu) {
          gpuBadge.textContent = "Running on WebGPU";
        } else {
          gpuBadge.textContent = "Running on WASM SIMD128 CPU";
          if (msg.backend !== "cpu") onCpuFallback();
        }
        setStatus("Ready. Press Speak to synthesize.", false);
        if (loadResolve) {
          loadResolve();
          loadResolve = loadReject = null;
        }
        return;
      }

      if (msg.type === "backend") {
        $("loadTitle").textContent = msg.hasWebGpu ? "Ready on WebGPU" : "Ready on WASM SIMD128 (CPU)";
        $("badgeGpu").textContent = msg.hasWebGpu
          ? "Running on WebGPU"
          : "Running on WASM SIMD128 CPU";
        if (!msg.hasWebGpu) onCpuFallback();
        return;
      }

      if (msg.type === "status") {
        if (msg.id === activeJobId) setStatus(msg.stage, true);
        return;
      }

      if (msg.type === "chunk") {
        if (msg.id !== activeJobId) return;
        const pcm = msg.pcm;
        streamedChunks.push(pcm);
        playPcmChunk(pcm);
        pushWaveChunk(pcm);
        if (msg.ttfaMs != null) {
          $("statTtfa").textContent = `${Math.round(msg.ttfaMs)} ms`;
        }
        return;
      }

      if (msg.type === "done") {
        if (msg.id !== activeJobId) return;
        isSynthesizing = false;
        $("btnSpeak").disabled = false;

        const totalLen = streamedChunks.reduce((acc, c) => acc + c.length, 0);
        if (totalLen > 0) {
          trackStreamEnd(msg.id);
          const merged = new Float32Array(totalLen);
          let off = 0;
          for (const c of streamedChunks) {
            merged.set(c, off);
            off += c.length;
          }
          streamedChunks = [];
          const dur = totalLen / 24000;
          const elapsed = Math.max(msg.elapsedMs / 1000, 1e-4);
          $("statSpeed").textContent = `${(dur / elapsed).toFixed(2)}×`;

          if (lastWavUrl) URL.revokeObjectURL(lastWavUrl);
          lastWavUrl = URL.createObjectURL(encodeWav(merged, 24000));
          pendingPcm = merged;
          replayAudio.src = lastWavUrl;
          $("downloadWav").href = lastWavUrl;
          $("replayBar").hidden = false;
          setStatus(
            `Synthesized ${dur.toFixed(2)}s in ${(msg.elapsedMs / 1000).toFixed(2)}s on ${msg.backend}.`,
            false,
          );
        } else {
          syncStopButton();
          setStatus("Stopped.", false);
        }
        drawWave();
        return;
      }

      if (msg.type === "cacheCleared") {
        $("loadSub").textContent = "Browser cache cleared. Next visit will re-download weights.";
        $("btnClearCache").hidden = true;
        return;
      }

      if (msg.type === "error") {
        if (msg.id != null && msg.id !== activeJobId) return;
        isSynthesizing = false;
        loadingPromise = null;
        $("btnSpeak").disabled = false;
        clearStreamPlayback();
        if (!modelLoaded) $("btnLoad").disabled = false;
        setStatus(`Error: ${msg.message}`, false);
        if (loadReject) {
          loadReject(new Error(msg.message));
          loadResolve = loadReject = null;
        }
      }
    };

    worker.onerror = (err) => {
      if (signal.aborted) return;
      setStatus(`Worker error: ${err.message || "failed to start WebAssembly worker"}`, false);
    };
    worker.postMessage({ type: "init" });
  }

  function ensureModelLoaded({ lang, voice, backend } = getSettings()) {
    if (modelLoaded) return Promise.resolve();
    if (loadingPromise) return loadingPromise;
    $("btnLoad").disabled = true;
    loadingPromise = new Promise((resolve, reject) => {
      loadResolve = resolve;
      loadReject = reject;
    });
    worker.postMessage({
      type: "load",
      lang,
      voice,
      backend,
    });
    return loadingPromise;
  }

  async function handleSpeakClick() {
    const text = $("textInput").value.trim();
    if (!text) return;

    const settings = getSettings();
    // Replay can take over while the audio context is resuming.
    const jobId = ++activeJobId;
    replayAudio.pause();
    clearStreamPlayback();
    // Unlock iOS Safari AudioContext synchronously inside user gesture!
    unlockAudioSync();

    $("btnSpeak").disabled = true;
    try {
      await ensureAudioOutput();
      if (signal.aborted || jobId !== activeJobId) return;
      await ensureModelLoaded(settings);
      if (signal.aborted || jobId !== activeJobId) return;
    } catch (_) {
      if (signal.aborted || jobId !== activeJobId) return;
      $("btnSpeak").disabled = false;
      return;
    }

    streamedChunks = [];
    waveLevels = new Array(56).fill(0.06);
    drawWave();

    isSynthesizing = true;
    syncStopButton();
    $("metrics").hidden = false;
    $("statTtfa").textContent = "…";
    $("statSpeed").textContent = "…";

    worker.postMessage({
      type: "speak",
      id: jobId,
      text,
      ...settings,
      temp: Number($("tempInput").value) || 0.25,
      seed: 470,
    });
  }

  function stopSpeech() {
    activeJobId += 1;
    $("btnSpeak").disabled = false;
    if (isSynthesizing) {
      isSynthesizing = false;
      worker?.postMessage({ type: "cancel" });
      setStatus("Synthesis stopped.", false);
      drawWave();
    }
    clearStreamPlayback();
  }

  drawWave();
  initWorker();

  $("btnLoad").onclick = () => {
    unlockAudioSync();
    ensureModelLoaded().catch(() => {});
  };
  $("btnSpeak").onclick = handleSpeakClick;
  $("btnStop").onclick = () => {
    if (!replayAudio.paused) {
      replayAudio.pause();
      replayAudio.currentTime = 0;
    }
    stopSpeech();
  };
  $("btnClearCache").onclick = () => worker?.postMessage({ type: "clearCache" });

  replayAudio.preload = "auto";
  replayAudio.addEventListener("loadedmetadata", handOffStream, { signal });
  replayAudio.addEventListener(
    "play",
    () => {
      // Speak may have paused the WAV before this event reached us.
      if (!replayAudio.paused) stopSpeech();
    },
    { signal },
  );
  replayAudio.addEventListener("pause", syncStopButton, { signal });
  replayAudio.addEventListener("ended", syncStopButton, { signal });

  $("textInput").addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter" && !$("btnSpeak").disabled) {
      e.preventDefault();
      handleSpeakClick();
    }
  });
  window.addEventListener("resize", drawWave, { signal });
  signal.addEventListener("abort", () => {
    worker?.terminate();
    loadReject?.(signal.reason);
    replayAudio.pause();
    playerNode?.disconnect();
    audioCtx?.close();
    if (lastWavUrl) URL.revokeObjectURL(lastWavUrl);
  });
}
