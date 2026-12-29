// Pokka Mini 1.0 Web Worker — runs pure-Rust WASM SIMD128 + WebGPU off the main thread.
import init, {
  PokkaWasm,
  cancel_synthesis,
  has_simd128,
  pokka_version,
} from './pkg/pokka_wasm.js';

const HF_BASE = 'https://huggingface.co/bgub/pokka/resolve/main/pokka-mini-web';
const CACHE_NAME = 'pokka-mini-web-v1.0';

let wasmReady = false;
let engine = null;
let loadedDicts = new Set();
let loadedVoices = new Set();

function post(type, payload = {}) {
  self.postMessage({ type, ...payload });
}

async function openCacheSafe() {
  try {
    if (typeof caches !== 'undefined') return await caches.open(CACHE_NAME);
  } catch (_) {}
  return null;
}

async function fetchCachedBytes(path, onProgress = null) {
  const url = `${HF_BASE}/${path}`;
  const cache = await openCacheSafe();

  if (cache) {
    try {
      const hit = await cache.match(url);
      if (hit && hit.ok) {
        const buf = new Uint8Array(await hit.arrayBuffer());
        if (onProgress) onProgress(1, buf.byteLength, buf.byteLength, true);
        return buf;
      }
    } catch (_) {}
  }

  const resp = await fetch(url, { mode: 'cors' });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${path}`);

  const total = Number(resp.headers.get('content-length') || 0);
  if (!resp.body || !onProgress) {
    const ab = await resp.arrayBuffer();
    const bytes = new Uint8Array(ab);
    if (cache) {
      cache.put(url, new Response(bytes.slice(), { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {});
    }
    if (onProgress) onProgress(1, bytes.byteLength, bytes.byteLength, false);
    return bytes;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastReport = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastReport > 60 || (total > 0 && loaded >= total)) {
      lastReport = now;
      onProgress(total > 0 ? loaded / total : 0, loaded, total, false);
    }
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.byteLength;
  }
  if (cache) {
    cache.put(url, new Response(out.slice(), { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {});
  }
  onProgress(1, loaded, total || loaded, false);
  return out;
}

async function fetchCachedText(path) {
  const bytes = await fetchCachedBytes(path);
  return new TextDecoder('utf-8').decode(bytes);
}

async function ensureLanguageAssets(lang, voice) {
  const jobs = [];

  if (lang === 'en') {
    if (!loadedDicts.has('en_us')) {
      loadedDicts.add('en_us');
      jobs.push(fetchCachedBytes('assets/en_us.json.gz').then((b) => engine.load_en_us_dict(b)));
    }
    if (!loadedDicts.has('en_gb')) {
      loadedDicts.add('en_gb');
      jobs.push(fetchCachedBytes('assets/en_gb.json.gz').then((b) => engine.load_en_gb_dict(b)));
    }
    if (!loadedDicts.has('en_pos')) {
      loadedDicts.add('en_pos');
      jobs.push(fetchCachedBytes('assets/en_pos.bin.gz').then((b) => engine.load_en_pos(b)));
    }
  } else if (lang === 'fr' && !loadedDicts.has('fr')) {
    loadedDicts.add('fr');
    jobs.push(fetchCachedBytes('assets/fr_ipa.json.gz').then((b) => engine.load_fr_dict(b)));
  } else if (lang === 'zh' && !loadedDicts.has('zh')) {
    loadedDicts.add('zh');
    jobs.push(fetchCachedBytes('assets/zh_phrases.json.gz').then((b) => engine.load_zh_dict(b)));
  } else if (lang === 'ru' && !loadedDicts.has('ru')) {
    loadedDicts.add('ru');
    jobs.push(fetchCachedBytes('assets/ru_stress.json.gz').then((b) => engine.load_ru_dict(b)));
  }

  if (voice && !loadedVoices.has(voice)) {
    loadedVoices.add(voice);
    jobs.push(
      fetchCachedBytes(`voices/presets/${voice}.safetensors`).then((b) => engine.add_voice(voice, b)),
    );
  }

  if (jobs.length) await Promise.all(jobs);
}

async function handleInit() {
  if (!wasmReady) {
    await init();
    wasmReady = true;
  }
  const cache = await openCacheSafe();
  let cached = false;
  if (cache) {
    try {
      cached = Boolean(await cache.match(`${HF_BASE}/model.safetensors`));
    } catch (_) {}
  }
  post('capabilities', {
    version: pokka_version(),
    simd128: has_simd128(),
    hasNavigatorGpu: typeof navigator !== 'undefined' && Boolean(navigator.gpu),
    cached,
  });
}

async function handleLoad({ lang = 'en', voice = 'en-us-f', backend = 'webgpu' } = {}) {
  if (!wasmReady) {
    await init();
    wasmReady = true;
  }
  if (engine) {
    await ensureLanguageAssets(lang, voice);
    post('loaded', {
      hasWebGpu: engine.has_webgpu(),
      adapter: engine.has_webgpu() ? 'WebGPU' : 'WASM SIMD128',
      backend,
      elapsedMs: 0,
      fromCache: true,
    });
    return;
  }

  const t0 = performance.now();
  let fromCache = false;
  post('progress', { pct: 2, stage: 'Fetching config & tokenizer…' });

  // Fetch config, tokenizer, and weights in parallel; let modelBytes be GC'd ASAP after parsing
  const [cfgTxt, tokTxt] = await Promise.all([
    fetchCachedText('config.json'),
    fetchCachedText('tokenizer-v5.json'),
  ]);

  let modelBytes = await fetchCachedBytes('model.safetensors', (frac, got, tot, hit) => {
    fromCache = hit;
    const pct = Math.max(4, Math.min(82, 4 + frac * 78));
    const mbGot = (got / 1e6).toFixed(1);
    const mbTot = ((tot || 131976892) / 1e6).toFixed(1);
    post('progress', {
      pct,
      stage: hit
        ? `Loading cached weights (${mbTot} MB)…`
        : `Downloading Pokka Mini (${mbGot} / ${mbTot} MB)…`,
    });
  });

  post('progress', { pct: 85, stage: 'Loading weights into WebAssembly…' });
  engine = new PokkaWasm(cfgTxt, modelBytes, tokTxt);
  modelBytes = null; // Release JS buffer before GPU upload to minimize mobile peak RAM

  post('progress', { pct: 90, stage: 'Loading pronunciation assets…' });
  await ensureLanguageAssets(lang, voice);

  let adapter = 'WASM SIMD128 (CPU)';
  let hasWebGpu = false;
  let gpuError = null;
  if (backend === 'webgpu' && typeof navigator !== 'undefined' && navigator.gpu) {
    try {
      post('progress', { pct: 94, stage: 'Compiling WebGPU compute shaders…' });
      adapter = await engine.init_webgpu();
      hasWebGpu = true;
    } catch (err) {
      gpuError = String(err);
      hasWebGpu = false;
    }
  }

  post('progress', { pct: 100, stage: 'Ready' });
  post('loaded', {
    hasWebGpu,
    adapter,
    backend,
    gpuError,
    elapsedMs: performance.now() - t0,
    fromCache,
  });
}

async function handleSpeak(msg) {
  if (!engine) throw new Error('Model not loaded');
  const { id, text, lang, voice, variety, temp, seed, backend } = msg;

  post('status', { id, stage: 'Preparing language assets…' });
  await ensureLanguageAssets(lang, voice);

  if (backend === 'webgpu' && !engine.has_webgpu() && typeof navigator !== 'undefined' && navigator.gpu) {
    try {
      post('status', { id, stage: 'Compiling WebGPU compute shaders…' });
      await engine.init_webgpu();
      post('backend', { hasWebGpu: true });
    } catch (_) {
      post('backend', { hasWebGpu: false });
    }
  }

  const useGpu = backend === 'webgpu' && engine.has_webgpu();
  const t0 = performance.now();
  let firstChunkMs = null;
  let totalSamples = 0;

  const onChunk = (pcm) => {
    if (!pcm || pcm.length === 0) return;
    if (firstChunkMs === null) {
      firstChunkMs = performance.now() - t0;
    }
    totalSamples += pcm.length;
    const copy = new Float32Array(pcm);
    self.postMessage(
      { type: 'chunk', id, pcm: copy, ttfaMs: firstChunkMs },
      [copy.buffer],
    );
  };

  const onWords = (jsonStr) => {
    if (!jsonStr) return;
    try {
      post('words', { id, payload: JSON.parse(jsonStr) });
    } catch (_) {}
  };

  post('status', { id, stage: useGpu ? 'Streaming on WebGPU…' : 'Streaming on WASM SIMD128 CPU…' });
  let resJson;
  if (useGpu) {
    resJson =
      typeof engine.stream_text_gpu_aligned === 'function'
        ? await engine.stream_text_gpu_aligned(
            text,
            lang,
            voice,
            variety || undefined,
            temp,
            4,
            seed,
            onChunk,
            onWords,
          )
        : await engine.stream_text_gpu(
            text,
            lang,
            voice,
            variety || undefined,
            temp,
            4,
            seed,
            onChunk,
          );
  } else {
    resJson =
      typeof engine.stream_text_cpu_aligned === 'function'
        ? engine.stream_text_cpu_aligned(
            text,
            lang,
            voice,
            variety || undefined,
            temp,
            4,
            seed,
            onChunk,
            onWords,
          )
        : engine.stream_text_cpu(
            text,
            lang,
            voice,
            variety || undefined,
            temp,
            4,
            seed,
            onChunk,
          );
  }

  const elapsedMs = performance.now() - t0;
  post('done', {
    id,
    resJson,
    backend: useGpu ? 'WebGPU' : 'WASM SIMD128',
    ttfaMs: firstChunkMs,
    elapsedMs,
    totalSamples,
  });
}

async function handleClearCache() {
  try {
    if (typeof caches !== 'undefined') await caches.delete(CACHE_NAME);
  } catch (_) {}
  post('cacheCleared', {});
}

self.onmessage = async (e) => {
  const msg = e.data || {};
  try {
    if (msg.type === 'init') await handleInit();
    else if (msg.type === 'load') await handleLoad(msg);
    else if (msg.type === 'speak') await handleSpeak(msg);
    else if (msg.type === 'cancel') cancel_synthesis();
    else if (msg.type === 'clearCache') await handleClearCache();
  } catch (err) {
    post('error', { id: msg.id, message: err?.message || String(err) });
  }
};
