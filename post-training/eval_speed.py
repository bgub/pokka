"""Measure Pokka and Pokka Mini streaming speed, then write JSON summaries and comparison plots."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

try:
    import resource
except ImportError:
    resource = None

import numpy as np

MINI = {"en", "es", "fr", "de", "it", "pt", "ru", "ar", "zh", "ja", "ko", "hi", "cs", "uk", "fa"}
VARIANTS = ("mini", "pokka")
BACKENDS = ("metal", "cuda", "wgpu", "cpu")
ROOT = Path(__file__).resolve().parents[1]


def device_name():
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def peak_rss_mib():
    if resource is None:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def load_cases(path, variant):
    cases = json.loads(Path(path).read_text())
    if variant == "mini":
        return [case for case in cases if case["lang"] in MINI]
    return cases


def stream(tts, case, seed=0):
    start = perf_counter()
    chunks = tts.stream(case["text"], lang=case["lang"], variety=case["variety"], seed=seed)
    head = next(chunks)
    ttfa = perf_counter() - start
    pcm = np.concatenate([head, *chunks])
    wall = perf_counter() - start
    if not len(head) or not np.isfinite(pcm).all() or not np.any(pcm):
        raise RuntimeError(f"empty or invalid audio for {case['lang']}")
    return ttfa * 1000, len(pcm) / tts.SAMPLE_RATE / wall, len(pcm) / tts.SAMPLE_RATE


def run_worker(args):
    from pokka import PokkaTTS

    tts = PokkaTTS.from_pretrained(args.model, variant=args.variant, backend=args.backend)
    rows = []
    for case in load_cases(args.fixtures, args.variant):
        stream(tts, case, seed=args.seed)
        timings = [stream(tts, case, seed=args.seed) for _ in range(args.runs)]
        rows.append(
            {
                "language": case["lang"],
                "ttfa_ms": median(t[0] for t in timings),
                "speed_xrt": median(t[1] for t in timings),
                "audio_s": median(t[2] for t in timings),
            }
        )
        print(
            f"{args.variant} {tts.backend} {case['lang']} "
            f"{rows[-1]['ttfa_ms']:.1f} ms {rows[-1]['speed_xrt']:.1f}x",
            flush=True,
        )
    summary = {
        "backend": tts.backend,
        "variant": args.variant,
        "languages": len(rows),
        "runs": args.runs,
        "peak_rss_mib": peak_rss_mib(),
        "median_ttfa_ms": median(r["ttfa_ms"] for r in rows),
        "median_speed_xrt": median(r["speed_xrt"] for r in rows),
        "rows": rows,
    }
    out = args.output / f"{args.variant}_{tts.backend}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}), flush=True)


def worker_command(args, variant, backend):
    return [
        sys.executable,
        "-P",
        str(Path(__file__).resolve()),
        "--worker",
        "--model",
        args.model,
        "--variant",
        variant,
        "--backend",
        backend,
        "--runs",
        str(args.runs),
        "--seed",
        str(args.seed),
        "--fixtures",
        str(args.fixtures),
        "--output",
        str(args.output),
    ]


def collect(args):
    results = []
    for variant in args.variants:
        for backend in args.backends:
            print(f"running {variant} {backend}", flush=True)
            path = args.output / f"{variant}_{backend}.json"
            path.unlink(missing_ok=True)
            completed = subprocess.run(worker_command(args, variant, backend))
            if completed.returncode != 0 or not path.exists():
                print(f"skipping {variant} {backend}", flush=True)
                continue
            results.append(json.loads(path.read_text()))
    if not results:
        raise SystemExit("no successful runs")
    summary = {
        "device": device_name(),
        "model": args.model,
        "runs": args.runs,
        "results": results,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def grouped_bars(summary, metric, ylabel, path, lower_better):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    backends = []
    for row in summary["results"]:
        if row["backend"] not in backends:
            backends.append(row["backend"])
    index = np.arange(len(backends))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for offset, variant, label in ((-width / 2, "mini", "Pokka Mini"), (width / 2, "pokka", "Pokka")):
        values = []
        for backend in backends:
            match = next(
                (
                    row[metric]
                    for row in summary["results"]
                    if row["variant"] == variant and row["backend"] == backend
                ),
                None,
            )
            values.append(np.nan if match is None else match)
        ax.bar(index + offset, values, width, label=label)
    ax.set_xticks(index, backends)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{summary['device']}: {ylabel}")
    ax.legend()
    if lower_better:
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot(summary, output):
    try:
        grouped_bars(summary, "median_ttfa_ms", "Time to first audio (ms)", output / "ttfa.png", True)
        grouped_bars(summary, "median_speed_xrt", "Speed (x real time)", output / "speed.png", False)
        grouped_bars(summary, "peak_rss_mib", "Peak RSS (MiB)", output / "rss.png", True)
    except ImportError as exc:
        raise SystemExit('plotting requires matplotlib; pip install "pokka-tts[eval]"') from exc


def default_backends():
    return ["metal", "cpu", "wgpu"] if sys.platform == "darwin" else ["cuda", "cpu", "wgpu"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="bgub/pokka")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=default_backends())
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixtures", type=Path, default=ROOT / "tests/fixtures/frontend_v5.json")
    parser.add_argument("--output", type=Path, default=Path("outputs/eval-speed"))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    if args.worker and (args.variant is None or args.backend is None):
        parser.error("--worker requires --variant and --backend")
    return args


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        run_worker(args)
        return
    summary = collect(args)
    if not args.no_plot:
        plot(summary, args.output)
    for row in summary["results"]:
        rss = "n/a" if row["peak_rss_mib"] is None else f"{row['peak_rss_mib']:.0f} MiB"
        print(
            f"{row['variant']:5} {row['backend']:5} "
            f"{row['median_ttfa_ms']:.1f} ms  {row['median_speed_xrt']:.1f}x  "
            f"{rss}",
            flush=True,
        )


if __name__ == "__main__":
    main()
