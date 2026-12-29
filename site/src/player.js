// Square-root scaled absolute peaks for equal intervals of each WAV.
import peaks from "./peaks.json";
// Sample metadata ships with the page. Only the audio loads on demand.
import data from "./manifest.json";
// Precomputed word timestamps ([u16Start, u16End, startCs, endCs]) keyed by clip.wav.
import timestamps from "./timestamps.json";

// Pokka 1.0 listening room
const $ = (id) => document.getElementById(id);
const models = {
  pokka_421m: "Pokka",
  pokka_mini_12l: "Pokka Mini",
  kokoro_82m: "Kokoro-82M",
};
const modelKeys = Object.keys(models);
const pokka = modelKeys.slice(0, 2);
const esc = (text) =>
  String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
export const time = (seconds) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
export const icon = (playing) =>
  `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${
    playing ? "M5 4h5v16H5zm9 0h5v16h-5z" : "M6 3.8v16.4L20 12z"
  }"/></svg>`;

// Precomputed peaks keep all 109 tracks scrubbable without downloading audio on page load.
export function waveform({ id, label, clip }, large = false) {
  const samples = atob(peaks[clip.wav]);
  const count = large ? samples.length : Math.min(112, samples.length);
  const step = samples.length / count;
  let bars = "";
  for (let i = 0; i < count; i++) {
    const height = Math.max(3, samples.charCodeAt(Math.floor(i * step)) / 2.55);
    bars += `M${i + 0.5} ${50 - height / 2}v${height}`;
  }
  return `<div class="wave" data-wave="${id}">
  <svg viewBox="0 0 ${count} 100" preserveAspectRatio="none" aria-hidden="true">
    <path id="${id}-bars" d="${bars}"/>
    <use href="#${id}-bars"/>
  </svg>
  <input type="range" min="0" max="1000" step="1" value="0" data-seek-id="${id}"
    aria-label="Seek ${esc(label)}" aria-valuetext="0:00 of ${time(Math.round(clip.duration_s))}">
</div>`;
}

function renderRangeWithWords(text, rangeStart, rangeEnd, words) {
  let out = "";
  let cursor = rangeStart;
  for (let i = 0; i < words.length; i++) {
    const [u0, u1] = words[i];
    if (u1 <= rangeStart) continue;
    if (u0 >= rangeEnd) break;
    const s0 = Math.max(cursor, Math.min(rangeEnd, u0));
    const s1 = Math.max(s0, Math.min(rangeEnd, u1));
    if (s0 > cursor) out += esc(text.slice(cursor, s0));
    if (s1 > s0) out += `<span class="w" data-w="${i}">${esc(text.slice(s0, s1))}</span>`;
    cursor = s1;
  }
  if (cursor < rangeEnd) out += esc(text.slice(cursor, rangeEnd));
  return out;
}

function syncedMarkup(text, wav, opts = {}) {
  const words = timestamps[wav];
  const src = String(text ?? "");
  if (opts.paragraphs) {
    const parts = [];
    const re = /\n\n+/g;
    let pos = 0;
    let match;
    while ((match = re.exec(src)) !== null) {
      const end = match.index;
      parts.push(`<p>${words?.length ? renderRangeWithWords(src, pos, end, words) : esc(src.slice(pos, end))}</p>`);
      pos = end + match[0].length;
    }
    if (pos < src.length) {
      parts.push(`<p>${words?.length ? renderRangeWithWords(src, pos, src.length, words) : esc(src.slice(pos))}</p>`);
    }
    return parts.join("");
  }
  const inner = words?.length ? renderRangeWithWords(src, 0, src.length, words) : esc(src);
  return opts.quote ? `“${inner}”` : inner;
}

export const makeTrack = (id, clip, title, meta, sync = null) => ({
  id,
  clip,
  title,
  meta,
  label: `${title}, ${meta}`,
  sync,
});

const [us, , uk] = data.kokoro_comparison;
const { fr, ja } = data.capabilities.cross_lingual[1].clips;
const mobyBook = data.audiobooks.find((b) => b.id === "en_moby_dick_opening" && b.model === pokka[0]);
const heroTracks = [
  makeTrack("hero_us", us.clips.pokka_421m, "American English", "Pokka", {
    key: "hero",
    text: us.text,
    lang: us.language,
    quote: true,
  }),
  makeTrack("hero_uk", uk.clips.pokka_mini_12l, "British English", "Pokka Mini", {
    key: "hero",
    text: uk.text,
    lang: uk.language,
    quote: true,
  }),
  makeTrack("hero_book", mobyBook, "Moby-Dick", "Audiobook", {
    key: "hero",
    text: mobyBook.text,
    lang: mobyBook.language,
  }),
  makeTrack("hero_fr", fr, "English to French", "Voice clone", {
    key: "hero",
    text: fr.text,
    lang: fr.lang,
  }),
  makeTrack("hero_ja", ja, "English to Japanese", "Voice clone", {
    key: "hero",
    text: ja.text,
    lang: ja.lang,
  }),
];

const previewHTML = (t) => `${waveform(t, true)}
    <div class="scale"><span id="previewTime">0:00</span><span>${time(Math.round(t.clip.duration_s))}</span></div>
    <div id="previewQuote" class="preview-quote" data-sync-key="hero" data-sync-track="${t.id}" data-sync-wav="${esc(t.clip.wav)}" lang="${t.sync.lang}" dir="auto">${syncedMarkup(t.sync.text, t.clip.wav, t.sync)}</div>`;

// Prerendered with the page, so the player has its final size and content on first paint.
export const samplerHTML =
  `<div id="preview">${previewHTML(heroTracks[0])}</div>` +
  heroTracks
    .map(
      (t, i) => `
    <button class="track sampler-row" data-play-id="${t.id}" aria-label="Play ${t.label}" aria-pressed="false" aria-current="${i === 0}">
      <span class="transport">${icon(false)}</span>
      <span>${t.title}</span><small>${t.meta}</small><span class="time">${time(Math.round(t.clip.duration_s))}</span>
    </button>`,
    )
    .join("");

// The transport belongs to this route. Never let a late media event update a new visit.
/** @returns {undefined} */
export function bindPlayer(_node, signal) {
  const tracks = new Map(heroTracks.map((t) => [t.id, t]));
  function track(id, clip, title, meta, sync = null) {
    const info = makeTrack(id, clip, title, meta, sync);
    tracks.set(id, info);
    return info;
  }

  function playButton(t) {
    return `<button class="play-btn" data-play-id="${t.id}" aria-label="Play ${esc(t.label)}" aria-pressed="false">${icon(false)}</button>`;
  }

  function player(t) {
    return `<div class="player" data-clip-bar="${t.id}">${playButton(t)}${waveform(t)}
    <span class="time" data-time-id="${t.id}">${time(Math.round(t.clip.duration_s))}</span></div>`;
  }

  function setPlaying(button, playing, title) {
    if (button.getAttribute("aria-pressed") !== String(playing)) {
      button.setAttribute("aria-pressed", playing);
      (button.querySelector(".transport") || button).innerHTML = icon(playing);
    }
    button.setAttribute("aria-label", `${playing ? "Pause" : "Play"} ${title}`);
    button.closest(".track")?.classList.toggle("is-playing", playing);
  }

  // A single owner for the dock, every inline player and every pending media event.
  // Each source gets a distinct element so a late seek/error cannot affect the next one.
  const playback = {
    rate: 1,
    current: null,
    raf: null,

    stopLoop() {
      if (this.raf !== null) {
        cancelAnimationFrame(this.raf);
        this.raf = null;
      }
    },

    startLoop() {
      if (this.raf !== null) return;
      const tick = () => {
        this.raf = null;
        if (signal.aborted || !this.current) return;
        const { t, audio, failed } = this.current;
        const playing = !failed && !audio.paused && !audio.ended;
        if (!playing) return;
        paintWords(t, true, audio.currentTime);
        this.raf = requestAnimationFrame(tick);
      };
      this.raf = requestAnimationFrame(tick);
    },

    release() {
      this.stopLoop();
      if (!this.current) return;
      const { audio, events, t } = this.current;
      this.current = null;
      events.abort();
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      if (!signal.aborted) paintTrack(t, false, 0, t.clip.duration_s);
    },

    close() {
      this.release();
      $("playerDock").hidden = true;
    },

    start(t, position = 0) {
      this.release();
      if (t.id.startsWith("hero_")) selectPreview(t);
      const audio = new Audio();
      const events = new AbortController();
      const session = { audio, events, t, position, failed: false };
      this.current = session;
      const on = (name, fn) => audio.addEventListener(name, fn, { signal: events.signal });
      on("loadedmetadata", () => {
        if (session.position > 0) audio.currentTime = Math.min(session.position, audio.duration);
        this.sync();
      });
      on("error", () => this.fail(session));
      on("ended", () => {
        if (audio.ended) {
          this.stopLoop();
          audio.currentTime = 0;
          this.sync();
        }
      });
      on("pause", () => {
        this.stopLoop();
        this.sync();
      });
      for (const event of ["play", "playing"]) {
        on(event, () => {
          this.sync();
          this.startLoop();
        });
      }
      for (const event of ["timeupdate", "seeked"]) {
        on(event, () => this.sync());
      }
      audio.preload = "metadata";
      audio.src = t.clip.wav;
      audio.defaultPlaybackRate = audio.playbackRate = this.rate;
      $("playerDock").hidden = false;
      const download = $("dockDownload");
      download.href = audio.src;
      download.download = audio.src.split("/").pop();
      this.resume();
    },

    fail(session) {
      if (session !== this.current) return;
      this.stopLoop();
      session.failed = true;
      session.audio.pause();
      this.sync();
    },

    resume() {
      const session = this.current;
      session.audio.play().catch((error) => {
        if (error.name !== "AbortError") this.fail(session);
      });
      this.sync();
    },

    toggle(t = this.current?.t) {
      if (!t) return;
      const s = this.current;
      if (s?.t.id !== t.id || s.failed) this.start(t);
      else if (s.audio.paused) this.resume();
      else {
        s.audio.pause();
        this.sync();
      }
    },

    seek(t, fraction) {
      this.seekSeconds(t, fraction * (this.current?.t.id === t.id ? this.current.audio.duration || t.clip.duration_s : t.clip.duration_s));
    },

    seekSeconds(t, seconds, playIfPaused = false) {
      const s = this.current;
      if (s?.t.id !== t.id || s.failed) {
        this.start(t, seconds);
        return;
      }
      const dur = s.audio.duration || t.clip.duration_s;
      s.position = Math.max(0, Math.min(dur, seconds));
      if (s.audio.readyState >= 1) s.audio.currentTime = s.position;
      if (playIfPaused && s.audio.paused) this.resume();
      else this.sync();
    },

    sync() {
      if (!this.current) return;
      const { t, audio, position, failed } = this.current;
      const elapsed = audio.readyState ? audio.currentTime : position;
      const duration = audio.duration || t.clip.duration_s;
      const playing = !failed && !audio.paused && !audio.ended;
      paintTrack(t, playing, elapsed, duration);
      setPlaying($("dockPlayBtn"), playing, t.label);
      if ($("dockTitle").textContent !== t.title) $("dockTitle").textContent = t.title;
      const status = failed ? "Play to retry" : t.meta;
      if (failed) $("dockTitle").textContent = "Playback failed";
      if ($("dockMeta").textContent !== status) $("dockMeta").textContent = status;
      $("dockCurrent").textContent = time(elapsed);
      $("dockDuration").textContent = time(Math.round(duration));
      updateRange($("dockBar"), elapsed, duration);
      $("dockDownload").hidden = !!t.blind;
    },
  };

  function updateRange(range, elapsed, duration) {
    range.value = Math.round((elapsed / duration) * 1000);
    range.setAttribute("aria-valuetext", `${time(elapsed)} of ${time(Math.round(duration))}`);
    range.parentElement.style.setProperty("--progress", `${range.value / 10}%`);
  }

  let lastWordState = { key: "", wav: "", active: -1, spoken: -1 };
  function paintWords(t, playing, elapsed) {
    if (!t.sync) return;
    const box = document.querySelector(`[data-sync-key="${t.sync.key}"]`);
    if (!box) return;
    const words = timestamps[t.clip.wav];
    if (!words?.length) return;
    if (box.dataset.syncWav !== t.clip.wav) {
      box.innerHTML = syncedMarkup(t.sync.text, t.clip.wav, t.sync);
      box.dataset.syncWav = t.clip.wav;
      box.dataset.syncTrack = t.id;
      lastWordState = { key: "", wav: "", active: -1, spoken: -1 };
    }
    if (!playing && elapsed <= 0) {
      box.classList.remove("is-synced");
      for (const el of box.querySelectorAll(".w.active, .w.spoken")) {
        el.classList.remove("active", "spoken");
      }
      if (lastWordState.key === t.sync.key) {
        lastWordState = { key: "", wav: "", active: -1, spoken: -1 };
      }
      return;
    }
    box.classList.add("is-synced");
    const cs = elapsed * 100;
    let active = -1;
    let spoken = -1;
    for (let i = 0; i < words.length; i++) {
      const [, , t0, t1] = words[i];
      if (cs >= t0 && cs < t1) {
        active = i;
        break;
      }
      if (cs >= t1) {
        spoken = i;
        const next = words[i + 1];
        if (next && cs < next[2] && next[2] - t1 < 14) {
          active = i;
        }
      } else {
        break;
      }
    }
    if (
      lastWordState.key === t.sync.key &&
      lastWordState.wav === t.clip.wav &&
      lastWordState.active === active &&
      lastWordState.spoken === spoken
    ) {
      return;
    }
    const prevActive = lastWordState.key === t.sync.key && lastWordState.wav === t.clip.wav ? lastWordState.active : -1;
    lastWordState = { key: t.sync.key, wav: t.clip.wav, active, spoken };
    const spans = box.querySelectorAll(".w");
    for (let i = 0; i < spans.length; i++) {
      const el = spans[i];
      const isActive = i === active;
      const isSpoken = !isActive && i <= (active >= 0 ? active - 1 : spoken);
      el.classList.toggle("active", isActive);
      el.classList.toggle("spoken", isSpoken);
    }
    if (active >= 0 && active !== prevActive && box.scrollHeight > box.clientHeight + 4) {
      const wordEl = spans[active];
      if (wordEl) {
        const boxRect = box.getBoundingClientRect();
        const wordRect = wordEl.getBoundingClientRect();
        const relTop = wordRect.top - boxRect.top + box.scrollTop;
        const relBottom = relTop + wordRect.height;
        if (relTop < box.scrollTop + 6 || relBottom > box.scrollTop + box.clientHeight - 6) {
          box.scrollTo?.({
            top: Math.max(0, relTop - box.clientHeight * 0.3),
            behavior: "smooth",
          });
        }
      }
    }
  }

  function paintTrack(t, playing, elapsed, duration) {
    paintWords(t, playing, elapsed);
    const button = document.querySelector(`[data-play-id="${t.id}"]`);
    if (!button) return;
    setPlaying(button, playing, t.label);
    const range = document.querySelector(`[data-seek-id="${t.id}"]`);
    if (range) updateRange(range, elapsed, duration);
    const timer = document.querySelector(`[data-time-id="${t.id}"]`);
    if (timer) timer.textContent = time(playing || elapsed ? elapsed : Math.round(duration));
    if (t.id === previewId) $("previewTime").textContent = time(elapsed);
  }

  // A selection change should never leave a hidden clip playing. Unrelated sections keep playing.
  function refresh() {
    const id = playback.current?.t.id;
    if (!id) return;
    if (!document.querySelector(`[data-play-id="${id}"]`)) playback.close();
    else {
      playback.current.t = tracks.get(id);
      playback.sync();
    }
  }

  function setupPlayback() {
    document.addEventListener(
      "click",
      (event) => {
        const button = event.target.closest("[data-play-id]");
        if (button) {
          playback.toggle(tracks.get(button.dataset.playId));
          return;
        }
        const wordEl = event.target.closest(".w[data-w]");
        if (wordEl) {
          const box = wordEl.closest("[data-sync-key]");
          if (!box) return;
          const key = box.dataset.syncKey;
          const wav = box.dataset.syncWav;
          const idx = Number(wordEl.dataset.w);
          const entry = timestamps[wav]?.[idx];
          if (!entry) return;
          const t =
            playback.current?.t.sync?.key === key
              ? playback.current.t
              : tracks.get(box.dataset.syncTrack);
          if (t) playback.seekSeconds(t, entry[2] / 100, true);
        }
      },
      { signal },
    );
    document.addEventListener(
      "input",
      ({ target }) => {
        if (target.dataset.seekId || target.id === "dockBar") {
          const t = target.dataset.seekId ? tracks.get(target.dataset.seekId) : playback.current?.t;
          if (t) playback.seek(t, target.valueAsNumber / 1000);
        }
      },
      { signal },
    );
    document.addEventListener(
      "keydown",
      (event) => {
        if (event.target.matches("input[type=range]")) {
          if (event.key === " " || event.key === "Enter") {
            event.preventDefault();
            if (!event.repeat) playback.toggle(tracks.get(event.target.dataset.seekId));
          }
        } else if (event.code === "Space" && playback.current && event.target === document.body) {
          event.preventDefault();
          if (!event.repeat) playback.toggle();
        }
      },
      { signal },
    );
    $("dockPlayBtn").onclick = () => playback.toggle();
    $("dockCloseBtn").onclick = () => {
      const button = document.querySelector(`[data-play-id="${playback.current.t.id}"]`);
      playback.close();
      button?.focus({ preventScroll: true });
    };
    $("dockSpeedBtn").onclick = () => {
      const speeds = [1, 1.25, 1.5, 0.85];
      playback.rate = speeds[(speeds.indexOf(playback.rate) + 1) % speeds.length];
      const { audio } = playback.current;
      audio.defaultPlaybackRate = audio.playbackRate = playback.rate;
      $("dockSpeedBtn").textContent = `${playback.rate}×`;
    };
  }

  let previewId = heroTracks[0].id;
  function selectPreview(t) {
    if (previewId === t.id) return;
    previewId = t.id;
    $("preview").innerHTML = previewHTML(t);
    for (const row of document.querySelectorAll(".sampler-row")) {
      row.setAttribute("aria-current", String(row.dataset.playId === t.id));
    }
  }

  function choices(id, entries, selected, change) {
    const parent = $(id);
    parent.innerHTML = entries
      .map(
        ([value, label]) =>
          `<button data-choice="${value}" aria-pressed="${value === selected}">${esc(label)}</button>`,
      )
      .join("");
    showSelection(parent);
    parent.onclick = (event) => {
      const btn = event.target.closest("[data-choice]");
      if (!btn) return;
      change(btn.dataset.choice);
      $(id).querySelector(`[data-choice="${btn.dataset.choice}"]`)?.focus({ preventScroll: true });
    };
  }

  // Keep the chosen item visible inside a scrolling list without moving the page.
  function showSelection(list) {
    const button = list.querySelector("[aria-pressed=true]");
    if (!button || list.scrollHeight <= list.clientHeight) return;
    const bounds = list.getBoundingClientRect();
    const item = button.getBoundingClientRect();
    if (item.top < bounds.top) list.scrollTop += item.top - bounds.top - 4;
    if (item.bottom > bounds.bottom) list.scrollTop += item.bottom - bounds.bottom + 4;
  }

  function modelSwitch(id, selected, change) {
    choices(
      id,
      pokka.map((key) => [key, models[key]]),
      selected,
      change,
    );
  }

  const compare = { index: 0, revealed: false, order: [...modelKeys] };
  function resetComparison() {
    compare.revealed = false;
    compare.order = [...modelKeys];
    if ($("blindTestToggle").checked) {
      for (let i = compare.order.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [compare.order[i], compare.order[j]] = [compare.order[j], compare.order[i]];
      }
    }
    if (playback.current?.t.id.startsWith("ab_")) playback.close();
    renderComparison();
  }

  function renderComparison() {
    const blind = $("blindTestToggle").checked;
    const hidden = blind && !compare.revealed;
    $("revealBlindBtn").hidden = !hidden;
    const prompts = data.kokoro_comparison;
    const labels = ["Conversation", "Narration", "UK male", "UK female", "Pronunciation", "Long form"];
    choices(
      "kokoroTabs",
      prompts.map((_, i) => [String(i), labels[i]]),
      String(compare.index),
      (value) => {
        compare.index = Number(value);
        resetComparison();
      },
    );
    const item = prompts[compare.index];
    const firstKey = compare.order[0];
    const firstClip = item.clips[firstKey];
    const sync = { key: "kokoro", text: item.text, lang: item.language, quote: true };
    const quoteEl = $("kokoroPromptText");
    quoteEl.dataset.syncKey = "kokoro";
    quoteEl.dataset.syncTrack = `ab_${compare.index}_${firstKey}`;
    quoteEl.dataset.syncWav = firstClip.wav;
    quoteEl.lang = item.language;
    quoteEl.dir = "auto";
    quoteEl.classList.remove("is-synced");
    quoteEl.innerHTML = syncedMarkup(item.text, firstClip.wav, sync);
    $("kokoroCards").innerHTML = compare.order
      .map((key, i) => {
        const clip = item.clips[key];
        const letter = "ABC"[i];
        const name = hidden ? `Model ${letter}` : `${blind ? letter + " · " : ""}${models[key]}`;
        const t = track(`ab_${compare.index}_${key}`, clip, name, hidden ? "Blind test" : clip.voice, sync);
        t.blind = hidden;
        return `<article class="track comparison">
      <div><h4>${name}</h4><small>${hidden ? "Blind test" : esc(clip.voice)}</small></div>
      ${player(t)}
    </article>`;
      })
      .join("");
    refresh();
  }

  function renderBenchmarks() {
    // Release medians from docs/benchmarks.md: first audio in ms, speed vs. real time.
    const release = {
      pokka_421m: [35.5, 24.6],
      pokka_mini_12l: [15.1, 75.4],
      kokoro_82m: [222.9, 32.5],
    };
    const rows = modelKeys.map((key) => release[key]);
    $("kokoroCharts").innerHTML = `<div class="charts">${["Time to first audio", "Generation speed"]
      .map((title, col) => {
        const max = Math.max(...rows.map((row) => row[col]));
        return `<div><h4>${title}</h4>${rows
          .map(
            (row, i) => `
        <div class="measurement"><span>${models[modelKeys[i]]}</span>
        <div><i style="width:${(100 * row[col]) / max}%"></i></div>
        <span>${Math.round(row[col])}${col ? "×" : " ms"}</span></div>`,
          )
          .join("")}</div>`;
      })
      .join("")}</div>`;
  }

  function line(t, heading, description = "") {
    return `<article class="track line"><div><h4>${esc(heading)}</h4>
    ${description}</div>${player(t)}</article>`;
  }

  let language = "en";
  let filter = "all";
  const normalize = (s) => s.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "");
  function renderLanguages() {
    const query = normalize($("langSearch").value.trim());
    const languages = data.languages.filter(
      (l) =>
        (filter === "all" || l.tier === filter) &&
        [l.name, l.native_name, l.lang, l.variety || ""].some((s) => normalize(s).includes(query)),
    );
    const selected = languages.find((l) => l.lang === language) || languages[0];
    document
      .querySelectorAll("[data-filter]")
      .forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.filter === filter)));
    if (!selected) {
      $("langGrid").innerHTML =
        '<p role="status">No matches in this group.</p><button id="resetSearch">Show all languages</button>';
      $("resetSearch").onclick = () => {
        filter = "all";
        $("langSearch").value = "";
        renderLanguages();
        $("langSearch").focus();
      };
      $("langStage").innerHTML = "";
      refresh();
      return;
    }
    language = selected.lang;
    $("langGrid").innerHTML = languages
      .map(
        (l) => `<button data-lang="${l.lang}" aria-pressed="${l === selected}">
    <span>${esc(l.name)}</span><small lang="${l.lang}" dir="auto">${esc(l.native_name)}</small></button>`,
      )
      .join("");
    showSelection($("langGrid"));
    const avail = pokka.filter((key) => selected.clips[key]);
    const firstKey = avail[0];
    const firstClip = selected.clips[firstKey];
    const sync = { key: "lang", text: selected.text, lang: language };
    $("langStage").innerHTML = `<h3>${esc(selected.name)}</h3>
    <blockquote class="quote" data-sync-key="lang" data-sync-track="lang_${language}_${firstKey}" data-sync-wav="${esc(firstClip.wav)}" lang="${language}" dir="auto">${syncedMarkup(selected.text, firstClip.wav, sync)}</blockquote>
    ${selected.text === selected.translation ? "" : `<p>${esc(selected.translation)}</p>`}
    ${avail
      .map((key) => {
        const c = selected.clips[key];
        const t = track(`lang_${language}_${key}`, c, `${selected.name} · ${models[key]}`, c.voice, sync);
        return line(t, models[key]);
      })
      .join("")}`;
    refresh();
  }

  function renderAccents(key = pokka[0]) {
    modelSwitch("accentModelSwitch", key, renderAccents);
    const first = data.accents[0];
    const firstClip = first.clips[key];
    const sync = { key: "accent", text: first.text, lang: first.language, quote: true };
    const accentEl = $("accentSentence");
    accentEl.dataset.syncKey = "accent";
    accentEl.dataset.syncTrack = `accent_${first.id}_${key}`;
    accentEl.dataset.syncWav = firstClip.wav;
    accentEl.lang = first.language;
    accentEl.dir = "auto";
    accentEl.classList.remove("is-synced");
    accentEl.innerHTML = syncedMarkup(first.text, firstClip.wav, sync);
    $("accentCards").innerHTML = data.accents
      .map((a) => {
        const c = a.clips[key];
        const label = a.label.split(" (")[0];
        return line(track(`accent_${a.id}_${key}`, c, label, models[key], sync), label);
      })
      .join("");
    refresh();
  }

  const cap = { tab: "cross_lingual", speaker: 1, mic: 0, model: pokka[0] };
  function renderCapabilities() {
    document
      .querySelectorAll("[data-tab]")
      .forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tab === cap.tab)));
    const panel = $("capContent");
    const items = data.capabilities[cap.tab];
    if (cap.tab === "cross_lingual") {
      const speaker = items[cap.speaker];
      panel.innerHTML =
        `<div class="split"><p>One English voice in six languages, using Pokka.</p>
      <div class="switch" id="xlSpeakerSwitch" role="group" aria-label="English voice"></div></div>` +
        Object.values(speaker.clips)
          .map((c) => {
            const id = `xl_${speaker.speaker_id}_${c.lang}`;
            const sync = { key: id, text: c.text, lang: c.lang };
            return line(
              track(id, c, c.name, speaker.label, sync),
              c.name,
              `<p data-sync-key="${id}" data-sync-track="${id}" data-sync-wav="${esc(c.wav)}" lang="${c.lang}" dir="auto">${syncedMarkup(c.text, c.wav, sync)}</p>`,
            );
          })
          .join("");
      choices(
        "xlSpeakerSwitch",
        items.map((s, i) => [String(i), s.label.split(" —")[0]]),
        String(cap.speaker),
        (value) => {
          cap.speaker = Number(value);
          renderCapabilities();
        },
      );
    } else if (cap.tab === "denoise_ab") {
      const item = items[cap.mic];
      const ref = item.reference;
      const { raw, denoised } = item.clips[cap.model];
      const reference = (prefix) => ({ wav: ref[`${prefix}_wav`], duration_s: ref.duration_s });
      const sync = { key: "denoise", text: item.text, lang: item.language, quote: true };
      const samples = [
        ["Original recording", reference("raw"), null],
        ["Cleaned recording", reference("denoised"), null],
        ["Clone from original", raw, sync],
        ["Clone from cleaned", denoised, sync],
      ];
      panel.innerHTML =
        `<div class="split"><p>Cleaning a noisy recording with DeepFilterNet before cloning it.</p>
      <div class="switch" id="denoiseModelSwitch" role="group" aria-label="Denoising model"></div></div>
      <div class="tabs" id="denoiseCaseTabs" role="group" aria-label="Recording conditions"></div>
      <blockquote class="quote" data-sync-key="denoise" data-sync-track="mic_${cap.mic}_3_${cap.model}" data-sync-wav="${esc(denoised.wav)}" lang="${item.language}" dir="auto">${syncedMarkup(item.text, denoised.wav, sync)}</blockquote>` +
        samples
          .map(([name, c, trackSync], i) =>
            line(
              track(
                `mic_${cap.mic}_${i}_${cap.model}`,
                c,
                name,
                i < 2 ? item.source : models[cap.model],
                trackSync,
              ),
              name,
            ),
          )
          .join("");
      modelSwitch("denoiseModelSwitch", cap.model, (key) => {
        cap.model = key;
        renderCapabilities();
      });
      choices(
        "denoiseCaseTabs",
        [
          ["0", "Laptop mic"],
          ["1", "Room reverb"],
          ["2", "Background noise"],
        ],
        String(cap.mic),
        (value) => {
          cap.mic = Number(value);
          renderCapabilities();
        },
      );
    } else {
      panel.innerHTML = items
        .map((item) => {
          const ref = item.reference;
          const syncKey = `clone_${item.id}`;
          const sync = { key: syncKey, text: item.text, lang: item.language, quote: true };
          const defaultClip = item.clips[pokka[0]];
          return `<div class="studio"><h3>${item.variety === "en-GB" ? "British" : "American"} English</h3>
        <blockquote class="quote" data-sync-key="${syncKey}" data-sync-track="clone_${item.id}_${pokka[0]}" data-sync-wav="${esc(defaultClip.wav)}" lang="${item.language}" dir="auto">${syncedMarkup(item.text, defaultClip.wav, sync)}</blockquote>
        ${line(track(`ref_${item.id}`, ref, "Original speaker", item.variety), "Original speaker", `<small>${esc(item.source.replace("human reference ", ""))}</small>`)}
        ${pokka
          .map((key) => {
            const c = item.clips[key];
            return line(track(`clone_${item.id}_${key}`, c, models[key], item.variety, sync), models[key]);
          })
          .join("")}</div>`;
        })
        .join("");
    }
    refresh();
  }

  function renderBooks(id = data.audiobooks[0].id, key = pokka[0]) {
    const versions = data.audiobooks.filter((b) => b.id === id);
    const book = versions.find((b) => b.model === key) || versions[0];
    const multiple = versions.length > 1;
    const list = [...new Map(data.audiobooks.map((b) => [b.id, b])).values()];
    choices(
      "bookList",
      list.map((b) => [
        b.id,
        b.title.split(" —")[0] + (b.id === "en_moby_dick_opening" ? " · Opening A/B" : ""),
      ]),
      id,
      (value) => renderBooks(value),
    );
    const sync = { key: "book", text: book.text, lang: book.language, paragraphs: true };
    const t = track(
      `book_${book.clip_id}`,
      book,
      book.title.split(" —")[0],
      `${models[book.model]} · ${book.voice}`,
      sync,
    );
    $("bookReader").innerHTML = `
    <h3>${multiple ? "Moby-Dick — Opening paragraph" : esc(book.title)}</h3>
    <p>${esc(book.author)} (${book.year}) · <a href="${esc(book.source_url)}">${esc(book.source.replace(/ \(.*/, ""))}</a></p>
    ${multiple ? '<div id="mobyAbSwitch" class="switch" role="group" aria-label="Narrator model"></div>' : ""}
    ${line(t, models[book.model])}
    <div class="prose" data-sync-key="book" data-sync-track="${t.id}" data-sync-wav="${esc(book.wav)}" lang="${book.language}" dir="auto" tabindex="0" role="region" aria-label="Excerpt">
      ${syncedMarkup(book.text, book.wav, sync)}
    </div>`;
    if (multiple) modelSwitch("mobyAbSwitch", key, (next) => renderBooks(id, next));
    refresh();
  }

  function setupControls() {
    for (const button of document.querySelectorAll("[data-copy]")) {
      let timeout;
      signal.addEventListener("abort", () => clearTimeout(timeout));
      button.setAttribute("aria-live", "polite");
      button.onclick = async () => {
        clearTimeout(timeout);
        const code = $(button.dataset.copy);
        try {
          await navigator.clipboard.writeText(code.textContent);
          if (signal.aborted) return;
          button.textContent = "Copied";
        } catch {
          if (signal.aborted) return;
          const range = document.createRange();
          range.selectNodeContents(code);
          const selection = window.getSelection();
          selection.removeAllRanges();
          selection.addRange(range);
          button.textContent = document.execCommand("copy") ? "Copied" : "Selected for copying";
        }
        timeout = setTimeout(() => {
          button.textContent = "Copy";
        }, 1800);
      };
    }
  }

  function init() {
    setupControls();
    setupPlayback();
    $("blindTestToggle").onchange = resetComparison;
    $("revealBlindBtn").onclick = () => {
      compare.revealed = true;
      renderComparison();
      $("blindTestToggle").focus({ preventScroll: true });
    };
    renderComparison();
    renderBenchmarks();
    $("langFilters").onclick = (event) => {
      const btn = event.target.closest("[data-filter]");
      if (!btn) return;
      filter = btn.dataset.filter;
      renderLanguages();
    };
    $("langSearch").oninput = () => {
      renderLanguages();
    };
    $("langGrid").onclick = (event) => {
      const btn = event.target.closest("[data-lang]");
      if (!btn) return;
      language = btn.dataset.lang;
      renderLanguages();
      $("langGrid").querySelector(`[data-lang="${language}"]`).focus({ preventScroll: true });
      playback.toggle(tracks.get(`lang_${language}_${pokka[0]}`));
    };
    renderLanguages();
    renderAccents();
    $("capTabs").onclick = (event) => {
      const button = event.target.closest("[data-tab]");
      if (!button) return;
      cap.tab = button.dataset.tab;
      renderCapabilities();
    };
    renderCapabilities();
    renderBooks();
  }

  signal.addEventListener("abort", () => playback.release());
  init();
}
