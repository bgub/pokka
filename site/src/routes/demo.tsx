import { pageMeta } from "../meta";
import { useCallback, useStableEvent, useState } from "@bgub/fig";
import { on } from "@bgub/fig-dom";
import { Select } from "../components/Select";
import { LANGUAGES } from "../languages";
import { createFileRoute } from "@tanstack/solid-router";
import { bindSynthesizer } from "../synthesizer.js";
import styles from "../demo.css?url";

export const Route = createFileRoute("/demo")({
  component: Demo,
  head: () => ({
    meta: pageMeta(
      "/demo",
      "Live Browser Demo — Pokka Mini 1.1 (WebGPU + WASM)",
      "Try Pokka Mini 1.1 directly in your browser. 100% on-device multilingual text to speech powered by pure Rust WebGPU and WebAssembly SIMD128 — zero servers, works on desktop and mobile.",
    ),
    links: [{ rel: "stylesheet", href: styles, precedence: "page" }],
  }),
});
const languages = Object.fromEntries(LANGUAGES.map((l) => [l.code, l.label]));
const engines = { webgpu: "WebGPU (fastest)", cpu: "WebAssembly (CPU)" };

function Demo() {
  const [language, setLanguage] = useState(LANGUAGES[0]);
  const [voiceIndex, setVoiceIndex] = useState("0");
  const [backend, setBackend] = useState("webgpu");
  const [text, setText] = useState(language.samples[0].text);
  // Portuguese shares a voice ID between two varieties, so ID alone is ambiguous.
  const voice = language.voices[Number(voiceIndex)];
  const voices = Object.fromEntries(language.voices.map((v, i) => [String(i), v.label]));
  function chooseLanguage(code: string) {
    const next = LANGUAGES.find((l) => l.code === code)!;
    setLanguage(next);
    setVoiceIndex("0");
    setText(next.samples[0].text);
  }

  const getSettings = useStableEvent(() => ({
    lang: language.code,
    voice: voice.id,
    variety: "variety" in voice ? voice.variety : "",
    backend,
  }));
  const mount = useCallback(
    (node: HTMLElement, signal: AbortSignal): undefined => {
      bindSynthesizer(node, signal, getSettings, () => setBackend("cpu"));
    },
    [getSettings],
  );

  return (
    <main bind={mount}>
      <section class="wrap demo-hero">
        <h1>
          Try Pokka Mini
          <br />
          in your browser
        </h1>
        <p>Type in any of 14 languages. It runs on your device, and nothing is sent to a server.</p>
        <p class="runtime">
          <span id="badgeGpu">Checking WebGPU…</span>
        </p>
      </section>

      <section class="wrap demo-section">
        <div class="demo-studio">
          <div class="composer">
            <div class="fields">
              <div class="field">
                <label for="langSelect-field-trigger">Language</label>
                <div class="select" id="langSelect">
                  <Select
                    id="langSelect"
                    label="Language"
                    items={languages}
                    value={language.code}
                    onChange={chooseLanguage}
                  />
                </div>
              </div>
              <div class="field">
                <label for="voiceSelect-field-trigger">Studio voice</label>
                <div class="select" id="voiceSelect">
                  <Select
                    id="voiceSelect"
                    label="Studio voice"
                    items={voices}
                    value={voiceIndex}
                    onChange={setVoiceIndex}
                  />
                </div>
              </div>
            </div>

            <div class="script">
              <div id="presetBar" class="tabs" role="group" aria-label="Example prompts">
                {language.samples.map((sample) => (
                  <button
                    type="button"
                    key={sample.label}
                    aria-pressed={sample.text === text ? "true" : "false"}
                    mix={on("click", () => setText(sample.text))}
                  >
                    {sample.label}
                  </button>
                ))}
              </div>
              <textarea
                id="textInput"
                value={text}
                mix={on("input", (e) => setText((e.currentTarget as HTMLTextAreaElement).value))}
                lang={language.code}
                dir="auto"
                rows={5}
                aria-label="Text to speak"
                placeholder="Type anything you want Pokka Mini to say…"
              ></textarea>
            </div>

            <div class="fields">
              <div class="field">
                <label for="backendSelect-field-trigger">Engine</label>
                <div class="select" id="backendSelect">
                  <Select
                    id="backendSelect"
                    label="Engine"
                    items={engines}
                    value={backend}
                    onChange={setBackend}
                  />
                </div>
              </div>
              <div class="field">
                <label for="tempInput">Temperature</label>
                <input id="tempInput" type="number" value="0.25" step="0.05" min="0" max="1" />
              </div>
            </div>

            <div class="action-bar">
              <button id="btnSpeak" type="button" class="button">
                <svg class="solid" viewBox="0 0 20 20" aria-hidden="true">
                  <path d="M5 3.5 17 10 5 16.5z" />
                </svg>
                Speak
              </button>
              <button id="btnStop" type="button" class="button outline" disabled>
                Stop
              </button>
              <small class="shortcut">
                <kbd>⌘</kbd> or <kbd>Ctrl</kbd> + <kbd>Enter</kbd>
              </small>
            </div>
          </div>

          <div class="monitor">
            <div id="monitorStatus" class="monitor-status" role="status">
              Press Speak to load Pokka Mini and stream audio.
            </div>
            <div id="transcript" class="transcript" hidden aria-label="Live spoken transcript"></div>
            <canvas id="waveCanvas" aria-hidden="true"></canvas>
            <div id="replayBar" class="replay-bar" hidden>
              <audio id="replayAudio" controls></audio>
              <a id="downloadWav" class="link" download="pokka-mini-browser.wav">
                Download WAV
              </a>
            </div>
            <dl id="metrics" class="metrics" hidden>
              <div>
                <dt>First audio</dt>
                <dd id="statTtfa">—</dd>
              </div>
              <div>
                <dt>Speed</dt>
                <dd id="statSpeed">—</dd>
              </div>
            </dl>
            <div class="load">
              <div class="load-copy">
                <strong id="loadTitle">One-time 132 MB download</strong>
                <small id="loadSub">Works offline after that.</small>
              </div>
              <button id="btnLoad" type="button" class="button outline">
                Load now
              </button>
              <button id="btnClearCache" type="button" class="link" hidden>
                Clear cache
              </button>
              <div id="progressWrap" class="progress-track" hidden>
                <div id="progressFill" class="progress-fill"></div>
              </div>
            </div>
          </div>
        </div>

        <p class="compat">
          Fastest with WebGPU: Chrome, Edge, or Safari 26 and later. Other browsers use the CPU. For all
          25 languages and voice cloning, <a href="/#quickstart">run Pokka locally</a>.
        </p>
      </section>
    </main>
  );
}
