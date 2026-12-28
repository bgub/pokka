# Pokka 1.1 Benchmarks

Unless a section says otherwise, benchmarks were measured locally on an **Apple M4 Pro (16-core GPU, 48 GB unified RAM)** using the unified pure-Rust runtime (`pokka._native`) with sentence/paragraph chunking (`merge_after_0` for long-form continuity) and zero-latency chunk-edge silence trimming enabled.

- **Inference Settings:** Q8 transformer (`group_size=64`), pre-fused `Q8_64` `flow_net` (with FP32 activations/modulation/accumulation — `-63 MB` on disk vs FP32 with parity in 50-sentence A/B: `4.303` vs `4.314` UTMOS22, `29/50` clip wins), Q8 **Pokka Vocos** (`0.21 ms/f` on Metal `c=4`, `lookahead=2`), FP16 encoder-only Mimi (`7.6 ms` on Metal), `mimi_chunk_frames=4`, `temp=0.25`.
- **Scoring Stack:** `mlx-community/whisper-large-v3-turbo` for space-delimited & general multilingual WER/CER, official Seed-TTS-Eval **`funasr/paraformer-zh`** for Mandarin (`zh`) CER, **`FunAudioLLM/SenseVoiceSmall`** (`language="yue"`) for Cantonese (`yue`) CER & Jyutping PER, **UTMOS22 strong** (`tarepan/SpeechMOS:v1.2.0`), **Praat HNR** (`dB`) & **Pitch Curvature** (`cents`), **`microsoft/wavlm-base-plus-sv`** / **WavLM-Large-SV** (`microsoft/wavlm-base-plus-sv` in Sections 3–4; `microsoft/wavlm-large` SV + SpeechBrain ECAPA-TDNN in Section 0) cosine similarity for zero-shot speaker preservation.

---

## 0. Pokka 1.1 vs. Pokka 1.0: Voice Cloning & Long-Form Continuity

Pokka 1.1 is a drop-in upgrade (identical bundle sizes, speeds, and runtime API) combining decoupled voice/text `B=1` distillation, 10s-crop Flow-DPO speaker-fidelity polish, `10 s` VAD-packed reference voice encoding (trimming dead air from clips up to `30 s`), and `merge_after_0` long-form chunking (keeping Chunk 0 short for fast TTFA while merging subsequent sentences within each paragraph).

### Zero-Shot Cloning Head-to-Head (WavLM-Large SV, ECAPA-TDNN, UTMOS22, Whisper WER)

Evaluated on 128 unseen Seed-TTS-Eval EN speakers (`N=128`), 8 high-SNR clean voices (`Clean-8`), and 8 non-English languages (`es`, `fr`, `de`, `ru`, `ar`, `ja`, `zh`, `ko`; `N=32`) at `temp=0.25` with Pokka Vocos:

| Model & Reference | Seed-128 WLM | Seed-128 ECAPA | Seed-128 UTMOS | Seed-128 WER | Clean-8 WLM / UTMOS / F0Δ | Multi-8 WLM / UTMOS | Caps |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pokka 1.0 (`421M`, `5s`)** | 0.5343 | 0.7222 | 4.063 | 0.97% | 0.6737 / 4.117 / 1.44 st | 0.5847 / 3.089 | 0 |
| **Pokka 1.1 (`421M`, `5s`)** | 0.5643 | 0.7298 | **4.134** | 1.12% | 0.7016 / 4.159 / **0.73 st** | **0.5999** / **3.235** | **0** |
| **Pokka 1.1 (`421M`, `10s VAD`)** | **0.5676** *(+0.0333)* | **0.7316** | 4.107 | **0.97%** | **0.7180** / **4.252** / 0.93 st | **0.5999** / **3.235** | **0** |
| **Pokka Mini 1.0 (`91M`, `5s`)** | 0.4946 | 0.7128 | 3.860 | 1.27% | 0.6138 / 3.959 / 1.32 st | 0.5616 / 2.930 | 0 |
| **Pokka Mini 1.1 (`91M`, `5s`)** | 0.5299 | 0.7271 | 3.871 | 1.12% | 0.6497 / 3.949 / 0.84 st | **0.5824** / **2.946** | **0** |
| **Pokka Mini 1.1 (`91M`, `10s VAD`)** | **0.5355** *(+0.0409)* | **0.7321** | **3.879** | **1.05%** | **0.6814** / 3.816 / 1.00 st | **0.5824** / **2.946** | **0** |

- **91M Pokka Mini 1.1 matches or beats 421M Pokka 1.0 on speaker similarity** (`0.5355` vs `0.5343` Seed-128 WavLM-Large, `0.7321` vs `0.7222` ECAPA, `0.6814` vs `0.6737` Clean-8 WLM) at a quarter the size.
- **Zero multilingual regression:** Multi-8 non-English WavLM and UTMOS both climb substantially (`+0.0152` WLM / `+0.146` UTMOS on Flagship; `+0.0208` WLM / `+0.016` UTMOS on Mini) with `0` caps.
- **Long-form continuity (`50 s` multi-paragraph passages, `N=4` voices):** Combining `merge_after_0` chunking with `10 s` VAD-packed references improves full-passage WavLM (`+0.027`), chunk-to-chunk adjacent similarity (`+0.051`), chunk-boundary F0 jump (`-23%`), and chunk-boundary RMS jump (`-31%`) while keeping Chunk 0 TTFA unchanged.

---

## 1. Pokka vs. Kokoro-82M Head-to-Head *(1.0 baseline measurements)*

### Capabilities & Latency Matrix (Apple M4 Pro)

| Capability / Metric | Pokka (`pokka-q8`) | Pokka Mini (`pokka-mini-q8`) | Pokka Mini Web (`pokka-mini-web`) | Kokoro-82M (MLX BF16) |
|---|---:|---:|---:|---:|
| **Disk Size (Weights / Total)** | `486.6 / 497.2 MB` | **`151.5 / 162.0 MB`** | **`132.0 / 142.5 MB`** | `327.1 / 355.3 MB`\* *(+84–436 MB frontends)* |
| **Languages** | **25** *(en-US/GB/AU, 5 AR, pt-BR/PT)* | **15** *(Shared-15)* | **15** *(Shared-15)* | 8 *(GPL `espeak-ng` for 5)* |
| **Zero-Shot Voice Cloning** | **Yes** *(`7.6 ms` Metal Mimi)* | **Yes** *(`7.6 ms` Metal Mimi)* | Presets / saved latents | No *(54 fixed voices only)* |
| **Built-In Studio Voices** | **40** *(CC0 / CC-BY / Apache-2.0)* | **30** *(CC0 / CC-BY / Apache-2.0)* | **30** *(CC0 / CC-BY / Apache-2.0)* | 54 |
| **True Streaming Audio** | **Yes** *(frame-by-frame Vocos)* | **Yes** *(frame-by-frame Vocos)* | **Yes** *(frame-by-frame Vocos)* | No *(per-utterance)* |
| **Metal `c=4` TTFA (`10w` / `32w` / `3-sent`)** | **29.1 / 53.8 / 37.0 ms** | **14.2 / 20.0 / 8.7 ms** | **14.7 / 19.7 / 8.3 ms** | 115.6 / 388.9 / 532.8 ms |
| **Metal `c=4` `panel_5` TTFA / Speed** | **35.5 ms** / **24.6× RT** | **15.1 ms** / **75.4× RT** | **14.0 ms** / **72.4× RT** | 222.9 ms / 32.5× RT |
| **Pure-Rust CPU `c=4` TTFA / Speed** | **122.8 ms** / **9.7× RT** | **27.5 ms** / **39.7× RT** | **27.5 ms** / **40.2× RT** | 493.0 ms / 13.6× *(PyTorch)* |
| **Rust WebGPU (`wgpu`) `c=4`** | Supported | Supported | **64.5 ms** / **17.6× RT** | Supported (ONNX) |
| **License (Weights + Frontend)** | **Apache-2.0** *(zero GPL)* | **Apache-2.0** *(zero GPL)* | **Apache-2.0** *(zero GPL)* | Apache-2.0 *(GPL non-EN)* |

### English Studio-Preset Quality Shootout (`N=50` sentences)

Evaluated on 50 diverse English sentences (`15` narration, `15` conversational, `15` technical/news, `5` real-world normalization with currencies, percentages, dates, and tricky pronunciations). Pokka models use 5 curated studio voices (`en-us-m`, `en-us-f2`, `en-gb-m`, `en-gb-f`, `en-gb-m2`); Kokoro-82M uses its 4 flagship voices (`af_heart`, `am_michael`, `bm_george`, `bf_emma`).

| Model | All-50 WER | Clean-45 WER | All-50 UTMOS22 | Praat HNR | Pitch Curv | Peak Voice UTMOS |
|---|---:|---:|---:|---:|---:|---:|
| **Pokka (`pokka-q8`)** | 1.32% | 0.81% | **4.325** | **11.85 dB** | **12.25 ¢** | **4.363** (`en-us-f2`) |
| **Pokka Mini (`pokka-mini-q8`)** | 1.20% | **0.54%** | **4.061** | 10.59 dB | 15.46 ¢ | **4.164** (`en-gb-m2`) |
| **Pokka Mini Web (`pokka-mini-web`)** | **1.08%** | **0.40%** | **4.027** | 10.55 dB | 15.61 ¢ | — |
| **Kokoro-82M (MLX BF16)** | **0.84%** | 0.67% | **4.398** | **11.96 dB** | 14.45 ¢ | **4.525** (`af_heart`) |

*Notes:*
- **Pokka (`pokka-q8`)** virtually ties Kokoro-82M on Praat HNR (`11.85` vs `11.96 dB`) while beating Kokoro on pitch smoothness (`12.25` vs `14.45 ¢`).
- **Pokka Mini (`pokka-mini-q8`)** and **Pokka Mini Web (`pokka-mini-web`)** both beat Kokoro-82M on Clean-45 prose WER (`0.54%` / `0.40%` vs `0.67%`).
- **Reliability gates:** Both `pokka-q8` and `pokka-mini-q8` pass **`0/24` EOS Probe** (`eos_threshold=-4.0`) and **`0/12` Edge Stress** (`0` caps; Pokka `3.755` UTMOS, Pokka Mini `3.510` UTMOS).

### Multilingual Shootout: Pokka vs. Qwen3-TTS, Pocket TTS & Kokoro (MiniMax)

The first 50 prompts per language of the MiniMax multilingual test set, read with 3 seeds (`N=150/lang`). Kokoro reads each prompt once (`N=50/lang`). Every model except Kokoro clones the same official MiniMax reference clip, one female speaker per language. Kokoro uses its built-in female voices.

- **Unfinished clips:** A clip that never stops is scored by how long it is allowed to run, and that limit differs by model (`163.8 s` for Qwen3-TTS, `24.0 s` per chunk for Pokka). Per-language errors, SIM and UTMOS therefore cover finished clips only, for every model. "Error, all clips" keeps the unfinished ones.
- **Rivals:** `Qwen/Qwen3-TTS-12Hz-0.6B-Base` ran at BF16 on NVIDIA A100 GPUs in batches of 10, with reference audio and text. Pocket TTS `4.0.1` ran its default per-language checkpoints. Pokka, Pocket TTS and Kokoro generated on the M4 Pro.

| Language | Metric | Pokka | Pokka Mini | Qwen3-TTS 0.6B | Pocket TTS | Kokoro-82M |
|---|---|---:|---:|---:|---:|---:|
| **English (`en`)** | WER | 1.07% | **0.76%** | 1.19% | 1.26% | 1.03% |
| **Spanish (`es`)** | WER | **1.28%** | 1.65% | 1.33% | 3.97% | 1.77% |
| **Italian (`it`)** | WER | 1.58% | 1.92% | 1.84% | 2.62% | **1.22%** |
| **German (`de`)** | WER | 2.80% | **0.40%** | 0.81% | 0.96% | — |
| **Portuguese (`pt`)** | WER | 3.25% | 2.68% | **2.24%** | 5.85% | **2.24%** |
| **Hindi (`hi`)** | CER | 5.14% | 4.48% | — | — | **3.66%** |
| **French (`fr`)** | WER | 4.86% | 4.93% | 5.00% | 7.32% | **3.81%** |
| **Russian (`ru`)** | WER | **5.16%** | 5.63% | 5.92% | — | — |
| **Mandarin (`zh`)** | CER | 1.09% | **0.97%** | 2.32% | — | 1.42% |
| **Korean (`ko`)** | CER | 4.02% | **2.97%** | **2.97%** | — | — |
| **Japanese (`ja`)** | CER | 6.91% | **5.88%** | 7.08% | — | 5.96% |
| **Dutch (`nl`)** | WER | **1.55%** | — | — | 1.72% | — |

Macro averages over the languages each group shares:

| Shared languages | Model | Error | Error, all clips | Unfinished clips | Voice match (SIM) | UTMOS22 |
|---|---|---:|---:|---:|---:|---:|
| **5 languages, all five models** (`en`, `es`, `it`, `pt`, `fr`) | Pokka | 2.41% | 2.67% | 5 / 750 | 0.961 | 3.421 |
|  | Pokka Mini | 2.39% | 2.39% | 0 / 750 | 0.962 | 3.134 |
|  | Qwen3-TTS 0.6B | 2.32% | 17.32% | 8 / 750 | **0.971** | 3.697 |
|  | Pocket TTS | 4.20% | 4.20% | 0 / 750 | 0.942 | 3.401 |
|  | Kokoro-82M | **2.01%** | **2.01%** | 0 / 250 | — | **3.922** |
| **10 languages, Qwen3-TTS** (`en`, `es`, `it`, `de`, `pt`, `fr`, `ru`, `zh`, `ko`, `ja`) | Pokka | 3.20% | 3.33% | 5 / 1,500 | 0.954 | 3.294 |
|  | Pokka Mini | **2.78%** | **2.78%** | 0 / 1,500 | 0.952 | 2.979 |
|  | Qwen3-TTS 0.6B | 3.07% | 11.92% | 13 / 1,500 | **0.968** | **3.562** |
| **8 languages, Kokoro** (`en`, `es`, `it`, `pt`, `hi`, `fr`, `zh`, `ja`) | Pokka | 3.15% | 3.31% | 5 / 1,200 | **0.958** | 3.378 |
|  | Pokka Mini | 2.91% | 2.91% | 0 / 1,200 | 0.956 | 3.019 |
|  | Kokoro-82M | **2.64%** | **2.64%** | 0 / 400 | — | **3.952** |
| **7 languages, Pocket TTS** (`en`, `es`, `it`, `de`, `pt`, `fr`, `nl`) | Pokka | **2.34%** | **2.53%** | 5 / 1,050 | **0.959** | 3.397 |
|  | Pocket TTS | 3.39% | 3.39% | 0 / 1,050 | 0.943 | **3.423** |

- **Kokoro makes the fewest errors on average** across the languages it covers, but can't clone. **Qwen3-TTS has the closest voice match**, and the most clips that never stop.
- **Why Pokka trails Pokka Mini on errors:** most of the gap comes from a few clips that don't stop cleanly (silence, repeated sentences or trailing babble): 14 from Pokka and 1 from Pokka Mini, out of 2,100 each. Without those clips the Shared-14 gap is `0.12 pp` (95% CI `-0.09` to `+0.34`). One Arabic clip alone raises Pokka's Arabic CER from `0.37%` to `3.43%`.

---

## 2. Apple M4 Pro & Cross-Backend Speed Shootout

### Streaming Latency (`TTFA`) & Throughput Across Prompt Lengths (Isolated Subprocesses)

| Engine / Model | Disk Size | Peak RSS | `short_10w` TTFA / Speed | `long_32w` TTFA / Speed | `para_3sent` TTFA / Speed | `panel_5` Median TTFA / Speed |
|---|---:|---:|---:|---:|---:|---:|
| **Pokka Mini (`pokka-mini-q8`, Metal `c=4`)** | 162.0 MB | 943 MiB | **14.2 ms** / **62.1× RT** | **20.0 ms** / **70.3× RT** | **8.7 ms** / **78.5× RT** | **15.1 ms** / **75.4× RT** |
| **Pokka Mini Web (`pokka-mini-web`, Metal `c=4`)** | 142.5 MB | 735 MiB | **14.7 ms** / **59.9× RT** | **19.7 ms** / **71.3× RT** | **8.3 ms** / **77.3× RT** | **14.0 ms** / **72.4× RT** |
| **Pokka Mini (`pokka-mini-q8`, Rust CPU `c=4`)** | 162.0 MB | 845 MiB | **28.9 ms** / **32.9× RT** | **45.3 ms** / **39.1× RT** | **18.7 ms** / **43.0× RT** | **27.5 ms** / **39.7× RT** |
| **Pokka Mini Web (`pokka-mini-web`, Rust CPU `c=4`)** | 142.5 MB | **637 MiB** | **27.5 ms** / **33.4× RT** | **43.8 ms** / **40.6× RT** | **18.6 ms** / **43.1× RT** | **27.5 ms** / **40.2× RT** |
| **Pokka Mini Web (`pokka-mini-web`, WebGPU `c=4`)** | 142.5 MB | 726 MiB | 69.8 ms / **12.4× RT** | 83.2 ms / **15.5× RT** | 37.8 ms / **19.8× RT** | **64.5 ms** / **17.6× RT** |
| **Pokka (`pokka-q8`, Metal `c=4`)** | 497.2 MB | 1,923 MiB | **29.1 ms** / **23.8× RT** | **53.8 ms** / **25.6× RT** | **37.0 ms** / **25.0× RT** | **35.5 ms** / **24.6× RT** |
| **Pokka (`pokka-q8`, Rust CPU `c=4`)** | 497.2 MB | 1,571 MiB | 89.0 ms / **8.9× RT** | 192.2 ms / **10.1× RT** | 114.7 ms / **10.0× RT** | **122.8 ms** / **9.7× RT** |
| *Optional Pokka Q4 (`export_bundle --mode q4`, Metal)* | *312.4 MB* | *~1,500 MiB* | — | — | — | *34.3 ms / 31.2× RT* |
| **Kokoro-82M (MLX BF16)** | 355.3 MB\* | — | 115.6 ms / 30.6× RT | 388.9 ms / 32.9× RT | 532.8 ms / 33.8× RT | 222.9 ms / 32.5× RT |

*\*`mlx-community/Kokoro-82M-bf16` on disk is `327.1 MB` weights (`kokoro-v1_0.safetensors`) + `28.2 MB` for 54 voices (`355.3 MB`), excluding external text frontends (`~84 MB` EN `misaki`/`spacy`/`en_core_web_sm`/`espeakng_loader`; `~436 MB` for all 8 languages adding `unidic_lite` `260.5 MB`, `pypinyin_dict` `44.9 MB`, `jieba` `39.5 MB` → `~791 MB` total assets) and MLX (`256 MB`) / PyTorch (`576 MB`). Pokka bundles are fully self-contained (weights, Vocos, Mimi encoder, POS tagger, dictionaries, and studio voices) with a `7.8 MB` native Rust runtime.*

*Metal Q8 Hardware Efficiency (16-Core M4 Pro, `273 GB/s` DRAM):*
- **`pokka-q8` 28L decode** runs at **`2,078 µs/frame` (`189.1 GB/s`)** — matching/beating Apple MPS's own 112-dispatch FP16 GEMV ceiling (`2,240 µs` scaled to `390 MB`), while fused `matmul_64x32_q8_swiglu` prefill (`12.15 ms` at `M=164`, `4.58 TFLOP/s` effective) runs **9–20% faster than Apple MPS FP16**.
- **`pokka-mini-q8`** runs at **`639 µs/frame`** decode (`75.4× RT` Metal, `39.7× RT` pure-Rust CPU — **faster on CPU alone than Kokoro-82M on Apple Silicon GPU**!).
- **Mimi voice encoding on Metal:** **`7.56 ms`** (`24×` faster than CPU `184 ms`).

### M4 Pro Comparison vs. Open-Source TTS Baselines

| Model | Backend | Disk Size | Median Speed (`×RT`) | Median TTFA | Streaming | Voice Cloning |
|---|---|---:|---:|---:|:---:|:---:|
| **Pokka Mini (`pokka-mini-q8`)** | **Rust Metal** (Q8 + Vocos Q8) | 162.0 MB | **75.4× RT** | **15.1 ms** | Yes | Yes |
| **Pokka Mini (`pokka-mini-q8`)** | **Pure-Rust CPU** (SIMD Q8) | 162.0 MB | **39.7× RT** | **27.5 ms** | Yes | Yes |
| **Kokoro-82M** | MLX (BF16) | 355.3 MB\* | 32.5× RT | 222.9 ms | No | No |
| **Pokka (`pokka-q8`)** | **Rust Metal** (Q8 + Vocos Q8) | 497.2 MB | **24.6× RT** | **35.5 ms** | Yes | Yes |
| **Kyutai Pocket-TTS (100M)** | PyTorch CPU (4 threads) | 236.0 MB | 13.6× RT | 22.8 ms | Yes | Yes |
| **Kokoro-82M** | PyTorch CPU | 355.4 MB\* | 13.6× RT | 493.0 ms | No | No |
| **Pokka (`pokka-q8`)** | **Pure-Rust CPU** (SIMD Q8) | 497.2 MB | **9.7× RT** | **122.8 ms** | Yes | Yes |
| **Qwen3-TTS 1.7B** | MLX (BF16) | 4,544.2 MB | 1.9× RT | 1,446.5 ms | No | Yes |
| **VoxCPM2** | MLX (BF16) | 4,959.0 MB | 1.7× RT | 1,993.5 ms | No | Yes |
| **OmniVoice** | MLX (BF16) | 2,042.3 MB | 1.4× RT | 2,491.2 ms | No | Yes |

---

## 3. Large-N Zero-Shot Voice Cloning: Seed-TTS-Eval (`200 EN + 200 ZH`)

Uniformly sampled across the full Seed-TTS-Eval test splits (`200 / 1,088` EN + `200 / 2,020` ZH = **400 unique unseen speakers**). Pokka models encode each 5-second prompt wav live via Metal Mimi (`~10 ms`); Kokoro-82M is evaluated on fixed voices (`af_heart` / `zf_xiaobei`) as a non-cloning WER/CER reference. Mandarin `test-zh` is scored with the official Seed-TTS-Eval **`paraformer-zh`** ASR (`whisper-large-v3-turbo` numbers shown in footnotes for continuity).

| Model | EN WER (`N=200`) | EN UTMOS22 *(Ref: 3.531)* | EN WavLM SIM | ZH CER (`N=200`, Paraformer) | ZH UTMOS22 *(Ref: 2.792)* | ZH WavLM SIM | Mean SIM (`N=400`) | Caps (`N=400`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pokka (`pokka-q8`)** | **1.40%** | **4.083** *(+0.552 vs ref)* | **0.9305** | 2.65% | **3.072** *(+0.280 vs ref)* | **0.9371** | **0.9338** | 1 *(0 EN)* |
| **Pokka Mini (`pokka-mini-q8`)** | **1.49%** | **3.882** *(+0.351 vs ref)* | 0.9172 | **2.22%** | 2.791 | 0.9304 | 0.9238 | **0** |
| **Kokoro-82M** *(no cloning)* | 1.91% | 4.502 *(fixed voice)* | N/A | **1.70%** | 3.908 *(fixed voice)* | N/A | N/A | N/A |

- **Both Pokka (`1.40%`) and Pokka Mini (`1.49%`) beat Kokoro-82M (`1.91%`) on Seed-TTS-Eval EN WER** while zero-shot cloning 200 unseen Common Voice speakers.
- **Mandarin (`paraformer-zh`):** Scoring with official `paraformer-zh` brings `pokka-mini-q8` to **`2.22%`** and `pokka-q8` to **`2.65%`** (vs `5.79%`/`6.26%` under Whisper-turbo, which also inflated Kokoro from `1.70%` to `4.87%`). On a targeted 6-sentence Mandarin normalization & polyphone stress suite (`2026/05/12 14:30`, `-5°C`, `¥1,200`, `1/3`, `2个` vs `第2个`, `很长`, `练得`, `谁`, `白切`, `弹吉他`, `还鞘`), `pokka-q8` scores **`0.69%` CER** (`1/145`, single `得`/`的` homophone).
- **Pokka** achieves **`4.083`** EN UTMOS (`+0.552` above noisy Common Voice reference clips), **`3.072`** ZH UTMOS, and **`0.9338`** mean WavLM speaker similarity across all 400 unseen speakers.

---

## 4. Large-N Multilingual Benchmark: MiniMax 21 Languages (`N=150/lang`) + Extra-4

50 prompts per language with 3 seeds (`470`, `1470`, `2470`) = **`3,150` clips** for Pokka (21 languages) and **`2,100` clips** for Pokka Mini (14 supported MiniMax languages). Both run zero-shot voice cloning on official MiniMax native reference clips. Scores cover finished clips. Where clips hit the length limit, the error over all clips and the number of capped clips (`c`) are in parentheses. Whisper `large-v3-turbo`, UTMOS22 and WavLM scoring ran on NVIDIA A100 GPUs for this section.

| Language | Tier | Metric | Pokka Err | Pokka UTMOS | Pokka SIM | Mini Err | Mini UTMOS | Mini SIM | GT Ref UTMOS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Arabic (`ar`)** | Shared-15 | CER | 3.43% | 2.748 | 0.9590 | 0.49% | 2.465 | 0.9551 | 2.441 |
| **Ukrainian (`uk`)** | Shared-15 | WER | 0.58% | 2.972 | 0.9516 | 1.16% | 2.915 | 0.9465 | 2.078 |
| **English (`en`)** | Shared-15 | WER | 1.07% | 4.271 | 0.9603 | 0.76% | 3.903 | 0.9554 | 3.518 |
| **Spanish (`es`)** | Shared-15 | WER | 1.28% *(2.53% all, 2c)* | 3.243 | 0.9514 | 1.65% | 3.067 | 0.9609 | 3.098 |
| **Italian (`it`)** | Shared-15 | WER | 1.58% | 3.149 | 0.9785 | 1.92% | 2.781 | 0.9800 | 2.247 |
| **German (`de`)** | Shared-15 | WER | 2.80% | 3.092 | 0.9469 | 0.40% | 2.921 | 0.9483 | 2.126 |
| **Portuguese (`pt`)** | Shared-15 | WER | 3.25% *(3.32% all, 3c)* | 3.227 | 0.9726 | 2.68% | 3.065 | 0.9684 | 2.558 |
| **Czech (`cs`)** | Shared-15 | WER | 4.48% | 3.160 | 0.9816 | 4.93% | 2.913 | 0.9753 | 2.849 |
| **Hindi (`hi`)** | Shared-15 | CER | 5.14% | 3.333 | 0.9744 | 4.48% | 2.789 | 0.9667 | 3.171 |
| **French (`fr`)** | Shared-15 | WER | 4.86% | 3.217 | 0.9419 | 4.93% | 2.854 | 0.9429 | 2.198 |
| **Russian (`ru`)** | Shared-15 | WER | 5.16% | 2.952 | 0.9205 | 5.63% | 2.709 | 0.9091 | 2.333 |
| **Mandarin (`zh`)** | Shared-15 | CER | 1.09% | 3.249 | 0.9369 | 0.97% | 2.811 | 0.9294 | 2.709 |
| **Korean (`ko`)** | Shared-15 | CER | 4.02% | 3.203 | 0.9754 | 2.97% | 2.792 | 0.9765 | 2.429 |
| **Japanese (`ja`)** | Shared-15 | CER | 6.91% | 3.336 | 0.9510 | 5.88% | 2.884 | 0.9476 | 2.937 |
| **Shared-14 Macro (`N=2,100`)** | **Shared-15** | — | 3.26% *(3.36% all, 5c)* | 3.225 | 0.9573 | 2.78% | 2.919 | 0.9544 | 2.621 |
| **Vietnamese (`vi`)** | Pokka-Only | CER | 0.32% | 3.007 | 0.9098 | — | — | — | 2.063 |
| **Indonesian (`id`)** | Pokka-Only | WER | 0.76% | 2.975 | 0.9623 | — | — | — | 2.321 |
| **Dutch (`nl`)** | Pokka-Only | WER | 1.55% | 3.579 | 0.9635 | — | — | — | 2.964 |
| **Turkish (`tr`)** | Pokka-Only | WER | 1.74% | 3.371 | 0.9424 | — | — | — | 2.871 |
| **Thai (`th`)** | Pokka-Only | CER | 4.69% | 3.039 | 0.9602 | — | — | — | 3.146 |
| **Polish (`pl`)** | Pokka-Only | WER | 0.99% *(2.42% all, 3c)* | 2.481 | 0.9554 | — | — | — | 2.363 |
| **Cantonese (`yue`)** | Pokka-Only | CER | 2.08% | 3.058 | 0.9600 | — | — | — | 2.605 |
| **Flagship-7 Macro (`N=1,050`)** | **Pokka-Only** | — | 1.73% *(1.94% all, 3c)* | 3.073 | 0.9505 | — | — | — | 2.619 |
| **All-21 Macro (`N=3,150`)** | **All-21** | — | 2.75% *(2.88% all, 8c)* | 3.174 | 0.9550 | — | — | — | 2.620 |

- **Extra-4 Flagship Languages (`bn`, `fa`, `sv`, `ur`, `N=24`, `0` caps):** `sv` **`0.00%`** (`3.569` UTMOS), `ur` **`1.23%`** (`3.554`), `fa` **`5.95%`** (`3.638`), `bn` `3.301` UTMOS (`0.9511` SIM; Whisper Bengali ASR baseline); Extra-4 macro **`3.515` UTMOS / `0.9557` SIM / `0` caps**.
- **Native Reference UTMOS Note:** UTMOS22 is trained on English MOS ratings and scores authentic native non-English reference clips at `2.620` mean, below Pokka (`3.174`). Treat it as a comparison between models within a language, not as evidence that Pokka sounds better than native speakers.
- *Mandarin (`zh`) scored with `funasr/paraformer-zh`; Cantonese (`yue`) scored with `FunAudioLLM/SenseVoiceSmall` (`language="yue"`; an earlier 50-clip run scored `2.06%` CER / `1.29%` Jyutping PER after adding `normalize_yue` and the `110`-token Cantonese chunk budget; `0.88%` CER on our Cantonese normalization stress suite). Previous Whisper-turbo scoring inflated Cantonese to `30.07%` by rewriting colloquial Cantonese into Standard Written Chinese.*

---

## 5. Pokka Vocos Streaming Vocoder

**Pokka Vocos** is a 10-layer ConvNeXt streaming vocoder (`dim=640`, `2`-frame bounded lookahead = `160 ms`) trained with clean-anchored multi-tier + 12.5 Hz Nyquist latent jitter and `n_fft=4096` STFT / `2048` phase losses so it decodes predicted TTS Mimi latents cleanly without frame-boundary artifacts:

- **Speed (`Q8`, `group_size=64`):** **`0.21 ms/frame`** (`832 µs` per 4-frame chunk) on M4 Pro Metal.
- **Offline vs. Primed-Streaming Parity (FP32):** `1.22e-05` max absolute error.
- **TTS Acoustic Quality (`EN Studio N=50`):** **`4.325` UTMOS22 / `11.85 dB` HNR / `12.25 ¢` pitch curvature** on Pokka (`pokka-q8`) and **`4.061` UTMOS22 / `10.59 dB` HNR / `15.46 ¢`** on Pokka Mini (`pokka-mini-q8`), with **`3.198` UTMOS / `14.42 dB` HNR** across 21 languages.

---

## 6. Local Speed Eval

From a cloned repository checkout, `post-training/eval_speed.py` measures Pokka and Pokka Mini on your machine and writes JSON summaries plus comparison plots. Each model/backend pair runs in a fresh process using the language fixtures in `tests/fixtures/frontend_v5.json` (one warmup stream, then three timed streams per prompt). Japanese requires the `cjk` extra.

```bash
git clone https://github.com/bgub/pokka.git && cd pokka
pip install -e ".[eval,cjk]"
python post-training/eval_speed.py
```

Results go to `outputs/eval-speed/`: `summary.json`, per-run JSON, and `ttfa.png`, `speed.png`, `rss.png`. Pass `--no-plot` to skip matplotlib or `--backends` to override the platform defaults. These numbers are hardware-specific and are separate from the M4 Pro tables above.
