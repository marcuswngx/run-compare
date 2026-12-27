"""Compare two runs from the command line.

uv run compare.py runA.mp4 runB.mp4 --start-a 0:12.4 --end-a 3:05 --start-b 0:08 --end-b 3:01.5
"""

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from PIL import Image

import pipeline

BLUE, RED = "#2a78d6", "#e34948"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def seconds(text):
    """'83.5' or '1:23.5' -> 83.5"""
    try:
        parts = [float(p) for p in text.split(":")]
    except ValueError:
        parts = []
    if not 1 <= len(parts) <= 3 or min(parts) < 0:
        raise argparse.ArgumentTypeError(f"'{text}' is not a time. Use 83.5 or 1:23.5")
    return sum(p * 60 ** k for k, p in enumerate(reversed(parts)))


def landmark(text):
    a, sep, b = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"'{text}' should look like 1:02.3=1:04.1 (time in A = time in B)")
    return seconds(a), seconds(b)


def clock(t, digits=1):
    t = round(t, digits)
    width = 3 + digits if digits else 2
    return f"{int(t // 60)}:{t % 60:0{width}.{digits}f}"


def draw_gap(result, path):
    t, gap = result.time_a, result.gap
    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=160)
    ax.fill_between(t, gap, 0, where=gap >= 0, interpolate=True, color=BLUE, alpha=.18, lw=0)
    ax.fill_between(t, gap, 0, where=gap <= 0, interpolate=True, color=RED, alpha=.18, lw=0)
    ax.plot(t, gap, color=INK, lw=2)
    ax.axhline(0, color=MUTED, lw=1)
    low, high = min(gap.min(), -.25), max(gap.max(), .25)
    pad = (high - low) * .12
    ax.set_ylim(low - pad, high + pad)
    ax.set_xlim(0, t[-1])
    ax.text(.008, .97, "above zero: A is ahead", transform=ax.transAxes, va="top", color=MUTED)
    ax.text(.008, .03, "below zero: B is ahead", transform=ax.transAxes, va="bottom", color=MUTED)
    ax.annotate(f"{gap[-1]:+.1f} s", (t[-1], gap[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", color=INK, weight="bold", annotation_clip=False)
    ax.set_title("Time gap at the same spot on track\n", loc="left", color=INK, weight="bold")
    ax.text(0, 1.03, "Line going up: A is gaining. Line going down: B is gaining. Flat: same speed.",
            transform=ax.transAxes, color=MUTED)
    ax.set_xlabel("Run A time since the start gate", color=MUTED)
    ax.set_ylabel("Gap (seconds)", color=MUTED)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: clock(v, 0)))
    if t[-1] > 40:
        ax.xaxis.set_major_locator(plt.MultipleLocator(10 if t[-1] <= 150 else 30))
    ax.grid(color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_matrix(sim, result, path):
    n, m = sim.shape
    fig, ax = plt.subplots(figsize=(8, 8), dpi=130)
    ax.imshow(sim.T, origin="lower", aspect="auto", cmap="Blues", interpolation="nearest",
              extent=(0, n / pipeline.FPS, 0, m / pipeline.FPS),
              vmin=np.percentile(sim, 5), vmax=np.percentile(sim, 99.8))
    ax.plot(result.time_a, result.time_b, color=RED, lw=1.2)
    ax.set_title("Dark = the two cameras see the same thing\n", loc="left", color=INK, weight="bold")
    ax.text(0, 1.015, "The red line is the chosen match. It should sit on a dark diagonal streak.",
            transform=ax.transAxes, color=MUTED)
    ax.set_xlabel("Run A time (s)", color=MUTED)
    ax.set_ylabel("Run B time (s)", color=MUTED)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def grab(video, t):
    """One picture at a video time, or None if there isn't one there."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{max(t, 0):.3f}", "-i", str(video),
         "-map", "0:v:0", "-frames:v", "1", "-vf", "scale=640:-2", "-f", "image2pipe", "-c:v", "png", "-"],
        capture_output=True)
    return Image.open(BytesIO(out.stdout)).convert("RGB") if out.stdout else None


def draw_check(args, result, path, rows=8):
    times = np.linspace(0, result.time_a[-1], rows + 2)[1:-1]
    jobs = []
    for t in times:
        b = result.b_at(t) + args.start_b
        jobs += [(args.run_a, t + args.start_a), (args.run_b, b - 1), (args.run_b, b), (args.run_b, b + 1)]
    with ThreadPoolExecutor(4) as pool:
        shots = list(pool.map(lambda job: grab(*job), jobs))
    ratio = next((s.height / s.width for s in shots if s), 9 / 16)
    fig, axes = plt.subplots(rows, 4, figsize=(16, rows * (4 * ratio + .32)), dpi=100, squeeze=False,
                             layout="constrained")
    heads = ["RUN A", "B, 1 second earlier", "B, MATCHED", "B, 1 second later"]
    for k, ax in enumerate(axes.flat):
        shot, (_, t) = shots[k], jobs[k]
        if shot:
            ax.imshow(shot)
        ax.set_xticks([])
        ax.set_yticks([])
        matched = k % 4 == 2
        ax.spines[:].set(color=BLUE if matched else "white", linewidth=4 if matched else 0)
        ax.set_title(f"{heads[k % 4]}   {clock(t)}", loc="left", fontsize=11, color=INK,
                     weight="bold" if k % 4 in (0, 2) else "normal")
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def report_landmarks(args, result):
    print("\nLandmark check (times as shown in the video player)")
    errors = []
    for a, b in args.check:
        if not args.start_a <= a <= args.end_a:
            print(f"  A {clock(a, 2)}  is outside the trimmed run, skipped")
            continue
        found = result.b_at(a - args.start_a) + args.start_b
        errors.append(abs(found - b))
        print(f"  A {clock(a, 2)}  you said B {clock(b, 2)}  matched B {clock(found, 2)}  off by {found - b:+.2f} s")
    if errors:
        print(f"  Typical error {np.median(errors):.2f} s, worst {max(errors):.2f} s")


def main():
    p = argparse.ArgumentParser(description="Compare two runs of the same track.")
    p.add_argument("run_a", type=Path)
    p.add_argument("run_b", type=Path)
    for side in "ab":
        p.add_argument(f"--start-{side}", type=seconds, default=0.0, help=f"start gate in video {side.upper()}")
        p.add_argument(f"--end-{side}", type=seconds, help=f"finish line in video {side.upper()}")
    p.add_argument("--model", choices=pipeline.MODELS, default="small")
    p.add_argument("--band", type=float, default=8.0, help="how many seconds the match may stray (default 8)")
    p.add_argument("--check", type=landmark, action="append", default=[], metavar="A=B",
                   help="a landmark you timed yourself in both videos, e.g. 1:02.3=1:04.1. Repeatable")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    if args.band <= 0:
        p.error("--band must be above 0")

    for side in "ab":
        video = getattr(args, f"run_{side}")
        if not video.is_file():
            raise pipeline.PipelineError(f"No such file: {video}")
        length = pipeline.video_duration(video)
        start, end = getattr(args, f"start_{side}"), getattr(args, f"end_{side}")
        end = length if end is None else end
        if end > length + .1:
            raise pipeline.PipelineError(f"--end-{side} is past the end of the video ({clock(length)}).")
        if end - start < 5:
            raise pipeline.PipelineError(f"Run {side.upper()} is under 5 seconds after trimming.")
        setattr(args, f"end_{side}", min(end, length))

    began = time.time()
    print("Loading the vision model (the first time, it downloads it)")
    model, device = pipeline.load_model(args.model)
    print(f"Running on {'the Apple GPU' if device == 'mps' else 'the CPU'}")
    embeddings = []
    for side in "ab":
        def progress(done, total):
            print(f"\r  Run {side.upper()}: {done}/{total} frames", end="", flush=True)
        embeddings.append(pipeline.embed_video(
            getattr(args, f"run_{side}"), getattr(args, f"start_{side}"), getattr(args, f"end_{side}"),
            model, device, progress))
        print()

    result, sim = pipeline.align(*embeddings, band_s=args.band)
    args.out.mkdir(parents=True, exist_ok=True)
    draw_gap(result, args.out / "gap.png")
    draw_matrix(sim, result, args.out / "matrix.png")
    draw_check(args, result, args.out / "check.png")

    len_a, len_b = args.end_a - args.start_a, args.end_b - args.start_b
    total = len_b - len_a
    print(f"\nRun A  {clock(len_a, 2)}\nRun B  {clock(len_b, 2)}")
    print(f"Total gap  {abs(total):.2f} s, " + ("A" if total >= 0 else "B") + " is faster")
    hi, lo = result.gap.argmax(), result.gap.argmin()
    for k, name in ((hi, "A"), (lo, "B")):
        if abs(result.gap[k]) >= .05 and (result.gap[k] > 0) == (name == "A"):
            print(f"{name}'s biggest lead  {abs(result.gap[k]):.1f} s, at {clock(result.time_a[k])} into run A")
    if args.check:
        report_landmarks(args, result)
    if result.band_hit > .02:
        print(f"\nWARNING: the match hit its limit for {result.band_hit:.0%} of the run, so it may be wrong there."
              f" Check the trims, then try --band {args.band * 2:g}")
    print(f"\nSaved in {args.out.resolve()}: gap.png, check.png, matrix.png  ({time.time() - began:.0f} s)")


if __name__ == "__main__":
    try:
        main()
    except pipeline.PipelineError as e:
        sys.exit(f"\nError: {e}")
    except FileNotFoundError as e:
        if e.filename in ("ffmpeg", "ffprobe"):
            sys.exit("\nError: ffmpeg is not installed. Run: brew install ffmpeg")
        raise
