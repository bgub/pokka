"""Assemble the unified HuggingFace release directory `outputs/hf-release-pokka-1.0/` for `bgub/pokka` (Pokka 1.0).

Single source of truth:
  - Copies `LICENSE` and `docs/{getting-started,python,cli,languages,architecture,benchmarks,training,voices,voice-attribution}.md`
    directly from the repository root so GitHub and HuggingFace never drift.
  - Builds `<out_dir>/README.md` by prepending the HuggingFace YAML model-card
    frontmatter to the repository's `README.md`.

Directory layout:
  outputs/hf-release-pokka-1.0/
  ├── README.md                 # HF frontmatter + approachable repo README
  ├── LICENSE                   # Apache-2.0
  ├── docs/                     # Public docs copied verbatim from repo docs/
  ├── frontend/                 # Shared tokenizer, pin, POS tagger, and permissive dictionary assets
  ├── voices/                   # All 40 studio voice presets + voices.json + ATTRIBUTION.md
  ├── pokka-vocos/              # Standalone streaming Pokka Vocos Mimi vocoder (115 MB FP32 + config.json)
  ├── pokka-pytorch/            # Pokka 1.0 (421M, cfg=1.7 B=1) PyTorch FP32 (1.68 GB) + model.yaml
  ├── pokka-mini-pytorch/       # Pokka Mini 1.0 (91M native, cfg=1.9 B=1) PyTorch FP32 (440 MB) + model_mini.yaml
  ├── pokka-q8/                 # Self-contained Q8 Pokka 1.0 bundle (497 MB, 25 langs, 40 voices)
  ├── pokka-mini-q8/            # Self-contained Q8 Pokka Mini 1.0 bundle (162 MB, 15 langs, 30 voices)
  └── pokka-mini-web/           # Slim Pokka Mini 1.0 bundle for Rust CPU, WebGPU & browser WASM (143 MB)
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from pokka.constants import (
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
)
from pokka.inference.export import load_vocos_config

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RELEASE_DIR = REPO_ROOT / "outputs" / "hf-release-pokka-1.0"
VOCOS_SRC = REPO_ROOT / "outputs" / "vocos-v3" / "vocos-v3-ema-step-030000.safetensors"
EVAL_BUNDLES_DIR = REPO_ROOT / "outputs" / "pokka-1.1-release-eval" / "bundles"
FLAG_BUNDLE_SRC = EVAL_BUNDLES_DIR / "pokka-1.1-q8"
MINI_BUNDLE_SRC = EVAL_BUNDLES_DIR / "pokka-mini-1.1-q8"
WEB_BUNDLE_SRC = EVAL_BUNDLES_DIR / "pokka-mini-1.1-web"
VOICES_SRC = FLAG_BUNDLE_SRC / "voices"
PUBLIC_DOCS = (
    "getting-started.md",
    "python.md",
    "cli.md",
    "languages.md",
    "architecture.md",
    "benchmarks.md",
    "training.md",
    "voices.md",
    "voice-attribution.md",
)

HF_FRONTMATTER = """---
license: apache-2.0
library_name: pokka
pipeline_tag: text-to-speech
language:
  - en
  - es
  - fr
  - de
  - it
  - pt
  - ru
  - ar
  - zh
  - ja
  - ko
  - hi
  - cs
  - uk
  - fa
  - tr
  - id
  - pl
  - nl
  - vi
  - yue
  - sv
  - ur
  - th
  - bn
tags:
  - text-to-speech
  - tts
  - multilingual
  - rust
  - metal
  - webgpu
  - wasm
  - apple-silicon
  - voice-cloning
  - mimi
  - vocos
  - flow-matching
---

"""


def _reset_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def _copy_tree_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _clean_voices_registry(voices_json_path: Path, version: str = "pokka-1.0-studio-cast") -> dict:
    reg = json.loads(voices_json_path.read_text(encoding="utf-8"))
    cleaned_voices = []
    for entry in reg["voices"]:
        ec = {k: v for k, v in entry.items() if k != "previews"}
        if "models" in ec:
            ec["models"] = [
                "pokka" if "421m" in m else "pokka-mini" if "mini" in m else m
                for m in ec["models"]
            ]
        if ec.get("vocoder") == "vocos-v3-30k-ema-q8":
            ec["vocoder"] = "pokka-vocos-q8"
        cleaned_voices.append(ec)
    return {**reg, "version": version, "voices": cleaned_voices}


def _stage_bundle(src: Path, dst: Path, bundle_version: str) -> None:
    _copy_tree_clean(src, dst)
    cfg_path = dst / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["model_type"] = "pokka"
    cfg["version"] = bundle_version
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    voices_dir = dst / "voices"
    if (voices_dir / "voices.json").is_file():
        reg_clean = _clean_voices_registry(voices_dir / "voices.json")
        (voices_dir / "voices.json").write_text(
            json.dumps(reg_clean, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if voices_dir.is_dir():
        shutil.copy2(REPO_ROOT / "docs" / "voice-attribution.md", voices_dir / "ATTRIBUTION.md")


def stage_release(release_dir: Path = DEFAULT_RELEASE_DIR) -> None:
    release_dir.mkdir(parents=True, exist_ok=True)

    # 1. Shared frontend/ (tokenizer, pin, POS tagger, permissive dictionaries)
    fe_dst = _reset_dir(release_dir / "frontend")
    shutil.copy2(V5_TOKENIZER_PATH, fe_dst / "tokenizer-v5.json")
    shutil.copy2(V5_FRONTEND_PIN_PATH, fe_dst / "frontend-pin.json")
    shutil.copytree(V5_ASSETS_DIR, fe_dst / "assets")

    # 2. Shared voices/ (40 presets + cleaned voices.json + ATTRIBUTION.md)
    v_dst = _reset_dir(release_dir / "voices")
    (v_dst / "presets").mkdir()
    reg_clean = _clean_voices_registry(VOICES_SRC / "voices.json")
    for entry in reg_clean["voices"]:
        st_src = VOICES_SRC / entry["preset_file"]
        shutil.copy2(st_src, v_dst / "presets" / st_src.name)
    (v_dst / "voices.json").write_text(
        json.dumps(reg_clean, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(REPO_ROOT / "docs" / "voice-attribution.md", v_dst / "ATTRIBUTION.md")

    # 3. Standalone pokka-vocos/ (streaming Pokka Vocos)
    voc_dst = _reset_dir(release_dir / "pokka-vocos")
    shutil.copy2(VOCOS_SRC, voc_dst / "pokka-vocos.safetensors")
    _, v_cfg = load_vocos_config(VOCOS_SRC)
    voc_cfg = {
        "name": "pokka-vocos",
        "version": "1.0.0",
        "arch": "causal_vocos",
        "config": dict(v_cfg),
        "recommended_quantization": {"mode": "q8", "group_size": 64},
    }
    (voc_dst / "config.json").write_text(json.dumps(voc_cfg, indent=2) + "\n", encoding="utf-8")

    # 4. PyTorch model configs (weights staged in pokka*-pytorch/model.safetensors)
    pt_flag_dir = release_dir / "pokka-pytorch"
    pt_mini_dir = release_dir / "pokka-mini-pytorch"
    pt_flag_dir.mkdir(parents=True, exist_ok=True)
    pt_mini_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "training" / "configs" / "model_421m_v51.yaml", pt_flag_dir / "model.yaml")
    shutil.copy2(
        REPO_ROOT / "training" / "configs" / "model_mini_12l_native_v2.yaml",
        pt_mini_dir / "model_mini.yaml",
    )

    # 5. Self-contained Pokka 1.0 Q8 & slim WebGPU/WASM bundles
    _stage_bundle(FLAG_BUNDLE_SRC, release_dir / "pokka-q8", "pokka-1.0-q8")
    _stage_bundle(MINI_BUNDLE_SRC, release_dir / "pokka-mini-q8", "pokka-mini-1.0-q8")
    if WEB_BUNDLE_SRC.is_dir():
        _stage_bundle(WEB_BUNDLE_SRC, release_dir / "pokka-mini-web", "pokka-mini-1.0-web")

    # 6. Single-source-of-truth README.md, LICENSE, and public docs/ copied from repo root
    shutil.copy2(REPO_ROOT / "LICENSE", release_dir / "LICENSE")
    docs_dst = _reset_dir(release_dir / "docs")
    for doc_name in PUBLIC_DOCS:
        shutil.copy2(REPO_ROOT / "docs" / doc_name, docs_dst / doc_name)
    repo_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    (release_dir / "README.md").write_text(HF_FRONTMATTER + repo_readme, encoding="utf-8")

    # Print inventory
    total_bytes = 0
    print(f"\n=== Staged HuggingFace Release: {release_dir} ===")
    for sub in sorted(release_dir.iterdir()):
        if sub.is_file():
            sz = sub.stat().st_size
            total_bytes += sz
            print(f"  {sub.name:32s} {sz/1e6:8.2f} MB")
        else:
            sz = sum(f.stat().st_size for f in sub.rglob("*") if f.is_file())
            n_files = sum(1 for f in sub.rglob("*") if f.is_file())
            total_bytes += sz
            print(f"  {sub.name + '/':32s} {sz/1e6:8.2f} MB  ({n_files} files)")
    print(f"  {'TOTAL':32s} {total_bytes/1e6:8.2f} MB ({total_bytes/1e9:.2f} GB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage Pokka 1.0 HuggingFace release directory.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_RELEASE_DIR,
        help=f"Output release directory (default: {DEFAULT_RELEASE_DIR})",
    )
    args = parser.parse_args()
    stage_release(args.out_dir)


if __name__ == "__main__":
    main()
