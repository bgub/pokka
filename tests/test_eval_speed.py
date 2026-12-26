from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_eval_speed():
    spec = importlib.util.spec_from_file_location(
        "pokka_eval_speed", REPO_ROOT / "post-training/eval_speed.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_cases_filters_mini_languages():
    eval_speed = load_eval_speed()
    fixtures = REPO_ROOT / "tests/fixtures/frontend_v5.json"
    mini = eval_speed.load_cases(fixtures, "mini")
    pokka = eval_speed.load_cases(fixtures, "pokka")
    assert {case["lang"] for case in mini} == eval_speed.MINI
    assert len(pokka) == 25
    assert len(mini) == 15


def test_plot_writes_comparison_charts(tmp_path: Path):
    pytest.importorskip("matplotlib")
    eval_speed = load_eval_speed()
    summary = {
        "device": "Test Device",
        "results": [
            {
                "variant": "mini",
                "backend": "cpu",
                "median_ttfa_ms": 20.0,
                "median_speed_xrt": 30.0,
                "peak_rss_mib": 400.0,
            },
            {
                "variant": "pokka",
                "backend": "cpu",
                "median_ttfa_ms": 80.0,
                "median_speed_xrt": 8.0,
                "peak_rss_mib": 900.0,
            },
        ],
    }
    eval_speed.plot(summary, tmp_path)
    for name in ("ttfa.png", "speed.png", "rss.png"):
        path = tmp_path / name
        assert path.is_file()
        assert path.stat().st_size > 0
