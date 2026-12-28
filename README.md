# Pokka 1.1

**Pokka** is a compact, fast, streaming multilingual text-to-speech family covering **25 languages** with **zero-shot voice cloning** and **40 built-in studio voices**, powered by a single unified **Rust runtime** (native Metal, WebGPU, CPU SIMD, and browser WASM — zero PyTorch or MLX inference dependency).

**Pokka 1.1** is a drop-in quality upgrade in the same two Q8 tiers — **Pokka** (`421M`, all 25 languages, `497 MB` Q8) and **Pokka Mini** (`91M` backbone / `120M` with vocoder, top 15 languages, `162 MB` Q8 / `143 MB` web slim) — alongside canonical **PyTorch FP32** checkpoints and a standalone streaming **Pokka Vocos** vocoder for Kyutai Mimi latents on HuggingFace ([`bgub/pokka`](https://huggingface.co/bgub/pokka)).

**What's new in Pokka 1.1:**
- **Stronger zero-shot voice cloning:** Decoupled voice/text `B=1` distillation + 10s-crop Flow-DPO lifts Seed-TTS-Eval EN (`N=128`) WavLM-Large similarity by **`+0.0333`** on Pokka (`0.5343 → 0.5676`, UTMOS `4.063 → 4.107`) and **`+0.0409`** on Pokka Mini (`0.4946 → 0.5355`, matching Pokka 1.0 421M at 1/4 the size), plus **`+0.146` UTMOS** across 8 non-English languages with zero caps.
- **10s VAD-packed voice encoding:** `encode_voice` now accepts recordings up to `30 s`, trims silence/pauses via built-in Rust VAD, and packs up to `10 s` of active speech (`max_seconds=10.0`).
- **Smoother long-form continuity:** Multi-sentence paragraphs keep Chunk 0 short for instant streaming TTFA, then merge subsequent sentences (`merge_after_0`) to reduce pitch/loudness resets across chunks.

🎧 **Listen to live samples & blind comparisons:** [**pokka.bgub.dev**](https://pokka.bgub.dev)

This open-source work was sponsored by **[General Translation](https://generaltranslation.com)**, the best tool for internationalizing your apps and websites.

## Why use Pokka?

- **Lightweight & self-contained:** `162 MB` (**Pokka Mini**) or `497 MB` (**Pokka**) on disk includes the Q8 transformer, pre-fused `Q8_64` flow head, Q8 **Pokka Vocos** vocoder, FP16 Mimi voice encoder, tokenizer, pure-Rust English POS heteronym tagger, pronunciation dictionaries, and built-in studio voices. Zero cloud calls, zero PyTorch or MLX dependency for inference.
- **Ultra-fast with low-latency streaming:** On an Apple M4 Pro, **Pokka Mini runs at `75.4×` real-time (`15.1 ms` TTFA; `78.5×` / `8.7 ms` on paragraphs)** on Metal and **`39.7×` real-time** on pure-Rust CPU; **Pokka runs at `24.6×` real-time (`35.5 ms` TTFA)** on Metal and **`9.7×` real-time** on pure-Rust CPU — plus **`17.6×` RT WebGPU** and in-browser **WASM SIMD128** (`143 MB` slim bundle).
- **Strong multilingual & zero-shot quality:** `4.325` EN Studio UTMOS22 (`11.85 dB` Praat HNR, `12.25 ¢` pitch curvature), `2.88%` 21-language MiniMax macro error (`2.78%` for Pokka Mini on its 14 languages, with `0` cap-hits in 2,100 clips; `2.08%` Cantonese CER), and `0.97%` Seed-TTS-Eval EN WER (`0.5676` WavLM-Large SV on Pokka 1.1, `0.5355` on Pokka Mini 1.1).
- **Clean, zero-GPL pronunciation frontend:** Covers 25 languages (including `en-US` / `en-GB` / `en-AU`, `pt-BR` / `pt-PT`, and 5 Arabic varieties) with deterministic text normalization (numbers, currencies, calendar dates, unit codes, abbreviations), a built-in `1.29 MB` Averaged Perceptron English POS tagger (`98.9%` heteronym accuracy across 731 Misaki heteronyms, `0.005 ms` Rust overhead), and phonetic/stress rules.
- **Zero-shot voice cloning + 40 built-in voices:** Clone a voice from a 5–10 second recording (with automatic VAD silence trimming on clips up to 30 s), including across languages, or choose from 40 pre-encoded studio voices. Voice encoding takes approximately 7.6 ms on Metal.

## Where it doesn't try to compete

Pokka 1.1 is built for **fast, clean, everyday local speech** — reading articles/books, voice assistants, accessibility, and on-device apps. It is **not** trying to compete with frontier multi-billion-parameter cloud or voice-acting models on:

- **Theatrical emotion & acting control:** It reads naturally and conversationally, but does not take stage directions (`[whispering]`, `[crying]`, `[shouting]`), sing, or generate non-speech sound effects.
- **Full-duplex audio dialog:** It is a text-to-speech model, not an end-to-end speech-to-speech LLM.
- **Unbounded single-shot prompts:** Because English uses phonetic tokens (`~5.5` tokens/word), long paragraphs should go through `tts.generate(...)` / `tts.stream(...)` (which automatically chunk at sentence boundaries) rather than a single 1,000-token call.
- **Uniform parity across every language:** All 25 languages are intelligible and usable, but English and the major European/CJK languages have the highest naturalness compared to lower-resource tail languages.

## Quickstart

Python uses the unified Rust runtime (`pokka._native`) by default. It tries native Metal on Apple Silicon, then a hardware WebGPU adapter, then CPU. Use `tts.backend` to see which one loaded, or pass `backend="metal"`, `"wgpu"`, or `"cpu"` explicitly. All backends share the exact same Q8 bundles.

Prebuilt wheels are available on PyPI for macOS (Apple Silicon), Linux (`x86_64` and `aarch64`), and Windows (`x64`) on Python 3.12+:

```bash
pip install pokka-tts
```

*(Installing from source via `pip install git+https://github.com/bgub/pokka.git` requires Rust and Cargo.)*

For Japanese, install the optional CJK extra (`pip install "pokka-tts[cjk]"`, or `pyopenjtalk-plus`). Mandarin and Cantonese pronunciation data and the English POS heteronym tagger ship with the bundle and native extension.

### CLI

Synthesize speech directly from the command line (downloads `pokka-q8` from `bgub/pokka` on first run):

```bash
# Default Pokka (25 languages, 497 MB)
pokka "In 2026, lightweight speech models can finally run locally at real-time speed." -o out.wav

# Pokka Mini (15 languages, 162 MB, 75x RT on M4 Pro) with a specific studio voice
pokka --mini -v en-gb-m "Hello from Pokka Mini." -o mini.wav

# Clone a voice from a 5–10 second clip (automatically trims silence up to 30 s)
pokka -v my_voice.wav "Hello in my cloned voice!" -o cloned.wav

# List all built-in studio voices
pokka --list-voices
```

### Python API

Pass a local directory or download a bundle directly from `bgub/pokka`:

```python
import soundfile as sf
from pokka import PokkaTTS

# Downloads just pokka-q8/ (497 MB); use variant="mini" for Pokka Mini (162 MB, 75x RT)
tts = PokkaTTS.from_pretrained("bgub/pokka", variant="pokka")

# Use a built-in studio voice (by ID, language, or variety like "en-GB" / "en-AU")
wav, info = tts.generate(
    "In 2026, lightweight speech models can finally run locally at real-time speed.",
    lang="en",
    voice="en-gb-m",
    variety="en-GB",
    temp=0.25,
)
sf.write("out.wav", wav, tts.SAMPLE_RATE)

# Clone a voice from a 5–10 second clip on any backend (~7.6 ms on Metal; trims silence automatically)
# custom_voice = tts.encode_voice("my_voice.wav")
# wav, info = tts.generate("Hello in my cloned voice!", lang="en", voice=custom_voice)
```

The Rust backends load the Mimi encoder on first use. On Apple Silicon, the Metal backend runs Mimi voice encoding on the GPU (`~7.6 ms`). CPU and WebGPU use the portable CPU encoder. The slim web bundle (`variant="web"`) omits the Mimi encoder and accepts built-in presets or saved `[frames, 32]` voice latents.

To stream PCM on CPU (or Metal/WebGPU), use the same API:

```python
tts = PokkaTTS.from_pretrained("bgub/pokka", variant="mini", backend="cpu")
with sf.SoundFile("stream.wav", "w", samplerate=tts.SAMPLE_RATE, channels=1) as output:
    for samples in tts.stream("The first audio arrives before the sentence ends."):
        output.write(samples)
```

Or download a bundle explicitly with `huggingface-cli`:

```bash
# Pokka (25 languages, 497 MB)
huggingface-cli download bgub/pokka --include "pokka-q8/*" --local-dir ./weights

# Or Pokka Mini (15 languages, 162 MB, 75x RT Metal / 40x RT CPU)
huggingface-cli download bgub/pokka --include "pokka-mini-q8/*" --local-dir ./weights

# Or slim WebGPU/WASM/CPU bundle (15 languages, 143 MB)
huggingface-cli download bgub/pokka --include "pokka-mini-web/*" --local-dir ./weights
```

## Model Variants (`bgub/pokka`)

| Subfolder | Format | Size | Languages | Notes |
|---|---|---:|---|---|
| `pokka-q8/` | Q8 + Pokka Vocos Q8 | **497 MB** | All **25** | Best quality (`24.6× RT` Metal / `9.7× RT` CPU, `35.5 ms` TTFA, 40 voices) |
| `pokka-mini-q8/` | Q8 + Pokka Vocos Q8 | **162 MB** | Top **15** | Fastest (`75.4× RT` Metal / `39.7× RT` CPU, `15.1 ms` TTFA, 30 voices) |
| `pokka-mini-web/` | Slim Q8 + Pokka Vocos Q8 | **143 MB** | Top **15** | Portable CPU (`40.2× RT`), WebGPU (`17.6× RT`), & browser WASM bundle (no Mimi enc) |
| `pokka-pytorch/` | PyTorch FP32 | **1.68 GB** | All **25** | Canonical 421M weights for CUDA/CPU inference, fine-tuning, custom Q4/Q8 export |
| `pokka-mini-pytorch/` | PyTorch FP32 | **440 MB** | Top **15** | Canonical 91M Pokka Mini weights for CUDA/CPU inference & custom export |
| `pokka-vocos/` | PyTorch FP32 | **115 MB** | Universal | Standalone streaming **Pokka Vocos** vocoder for 32-dim Mimi latents |
| `voices/` | `.safetensors` | **370 KB** | All **25** | All 40 studio voice presets + `voices.json` + attribution |
| `frontend/` | Tokenizer + POS + dicts | **10.3 MB** | All **25** | Shared tokenizer, pin metadata, `en_pos.bin.gz`, and phonetic dictionaries |

## Benchmarks at a Glance (Apple M4 Pro)

| Model | Size | Languages | Voice Cloning | M4 TTFA (`3-sent`) | M4 Metal / CPU Speed | EN Studio (`N=50`) WER / UTMOS | Seed-TTS-Eval (`200+200`) EN WER / WavLM SIM | MiniMax Shared-14 (`N=2,100`) / All-21 Macro Error |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| **Pokka (`pokka-q8`)** | **497 MB** | **25** | **Yes** (`7.6 ms`) | **37.0 ms** | **24.6×** / **9.7× RT** | 1.32% *(0.81% prose)* / **4.325** | **1.40%** / **0.9338** | 3.36% / **2.88%** |
| **Pokka Mini (`pokka-mini-q8`)** | **162 MB** | **15** | **Yes** (`7.6 ms`) | **8.7 ms** | **75.4×** / **39.7× RT** | 1.20% *(0.54% prose)* / **4.061** | **1.49%** / 0.9238 | **2.78%** *(0 caps)* / — |
| **Pokka Mini Web (`pokka-mini-web`)** | **143 MB** | **15** | Presets | **8.3 ms** | **72.4×** / **40.2× RT** | **1.08%** *(0.40% prose)* / **4.027** | — | — |
| **Kokoro-82M (MLX BF16)** | 355 MB\* | 8 | No | 532.8 ms | 32.5× / 13.6× RT | **0.84%** *(0.67% prose)* / **4.398** | 1.91% / N/A | N/A *(8 langs)* |

*\*`mlx-community/Kokoro-82M-bf16` is `327.1 MB` weights + `28.2 MB` for 54 voices (`355.3 MB`), excluding external text frontends (`~84 MB` EN `misaki`/`spacy`/`espeak`; `~436 MB` for all 8 languages incl. `unidic_lite`, `pypinyin_dict`, `jieba` → `~791 MB` total assets) and MLX/PyTorch. Pokka bundles include all frontends and studio voices with a `7.8 MB` native Rust runtime.*

See **[`docs/benchmarks.md`](https://github.com/bgub/pokka/blob/main/docs/benchmarks.md)** for full 21-language MiniMax (`N=150/lang`, with Qwen3-TTS, Pocket TTS and Kokoro), Seed-TTS-Eval (`200 EN + 200 ZH`), Metal/WebGPU/CPU/WASM speed & hardware-ceiling breakdowns, and Pokka Vocos evaluations.

**Languages:**
- **Shared 15 (Pokka + Pokka Mini):** `en` (`en-US`, `en-GB`, `en-AU`), `es`, `fr`, `de`, `it`, `pt` (`pt-BR`, `pt-PT`), `ru`, `ar` (`ar-MSA`, `ar-EG`, `ar-LEV`, `ar-GLF`, `ar-MAG`), `zh`, `ja`, `ko`, `hi`, `cs`, `uk`, `fa`.
- **Pokka-Only 10:** `tr`, `id`, `pl`, `nl`, `vi`, `yue`, `sv`, `ur`, `th`, `bn`.

## Repository Layout

```text
pokka/           # Installable library: unified Rust inference wrapper, multilingual frontend + POS tagger, vocoder, data, train_lib
rust/            # Unified Rust Metal, WebGPU, CPU, PyO3 (`pokka._native`), CLI (`pokka-cli`), and browser WASM runtimes
training/        # Pretraining, dataset consolidation & data controls, YAML configs, Slurm scripts
post-training/   # Annealing, CFG sweep, B=1 distillation, Pokka Vocos, POS tagger build, voice curation, Q4/Q8 & HF export
tests/           # Unit, bundle export, frontend/POS heteronym, vocoder, Rust, and parity tests
docs/            # Architecture, benchmarks, training guide, voice cast & attributions
```

## Documentation

Read the docs at [pokka.bgub.dev/docs](https://pokka.bgub.dev/docs), or here:

- **[Get started](https://github.com/bgub/pokka/blob/main/docs/getting-started.md)**, **[Python](https://github.com/bgub/pokka/blob/main/docs/python.md)** and **[Command line](https://github.com/bgub/pokka/blob/main/docs/cli.md)**
- **[Voices and cloning](https://github.com/bgub/pokka/blob/main/docs/voices.md)** — All 40 voices, recording tips and attributions ([`docs/voice-attribution.md`](https://github.com/bgub/pokka/blob/main/docs/voice-attribution.md)).
- **[Languages](https://github.com/bgub/pokka/blob/main/docs/languages.md)** — Codes, accents and dialects.
- **[Architecture](https://github.com/bgub/pokka/blob/main/docs/architecture.md)** — Pokka (421M), Pokka Mini (91M backbone), Full RoPE Prefix-LM + LSD flow head, Pokka Vocos, and unified multilingual frontend + POS tagger.
- **[Benchmarks](https://github.com/bgub/pokka/blob/main/docs/benchmarks.md)** — M4 Pro Metal/CPU/WebGPU latency & throughput, Seed-TTS-Eval, MiniMax 21-language eval, and Pokka Vocos evaluations.
- **[Training & Export Guide](https://github.com/bgub/pokka/blob/main/docs/training.md)** — Pretraining (`700k` Pokka / `400k` Pokka Mini), data controls, clean annealing, `B=1` distillation, Pokka Vocos training, and pure-NumPy Q4/Q8 bundle export.

## License

Pokka is an independent research project. The source code and model weights are released under the [Apache License 2.0](https://github.com/bgub/pokka/blob/main/LICENSE), to the extent of the rights held by the authors.

Pokka incorporates [Kyutai Mimi](https://huggingface.co/kyutai/mimi) (`CC-BY-4.0`). Third-party components and voice presets retain their respective licenses. See [Voice Attribution](https://github.com/bgub/pokka/blob/main/docs/voice-attribution.md) for details.

Pokka is provided as-is, without warranties of any kind. Users are responsible for determining the suitability of the model for their intended use and respecting applicable laws and third-party rights.
