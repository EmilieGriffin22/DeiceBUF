# Turn a DeiceBUF episode trace into an MP4 and/or GIF.
#
# Frames are drawn in parallel (one Renderer per worker process) to PNGs in a temp
# folder, then ffmpeg encodes them. Needs ffmpeg on PATH.
#
#   python visualizer/make_video.py results/viz/traces/storms_gate_FCFSPolicy_ep1378.pkl.gz
#   python visualizer/make_video.py TRACE --gif --ticks 0:120 --tps 6
#   python visualizer/make_video.py TRACE --preview          # quick half-size draft
#   python visualizer/make_video.py TRACE_GATE TRACE_PAD     # side by side, one clock
#
# Pacing: --tps is simulated minutes per second of video. The default 7.5 at 30 fps
# gives 4 frames per minute, so a 360-minute episode plays in 48 s.

import argparse
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "envs", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_DIR = ROOT / "results" / "viz" / "videos"

_worker = {}


def make_renderer(trace_paths, theme: str, titles=None):
    import render as R
    from episode_trace import EpisodeTrace
    traces = [EpisodeTrace.load(p) for p in trace_paths]
    if len(traces) == 1:
        return R.Renderer(traces[0], theme)
    from compare import CompareRenderer
    return CompareRenderer(traces, theme, titles)


def _init_worker(trace_paths, theme: str, dpi: float, titles):
    import matplotlib
    matplotlib.use("Agg")
    _worker["r"] = make_renderer(trace_paths, theme, titles)
    _worker["fig"] = _worker["r"].new_figure()
    _worker["dpi"] = dpi


def _draw_one(job):
    i, tau, path = job
    fig = _worker["fig"]
    fig.clear()
    _worker["r"].draw(fig, tau)
    fig.savefig(path, dpi=_worker["dpi"], facecolor=fig.get_facecolor())
    return i


def frame_times(t0: float, t1: float, fps: float, tps: float, hold_start: float, hold_end: float):
    # Simulated time for every video frame, holds included (as repeats of the end frames).
    n_move = max(1, int(round((t1 - t0) / tps * fps)))
    taus = [t0 + (t1 - t0) * k / n_move for k in range(n_move + 1)]
    return [t0] * int(round(hold_start * fps)) + taus + [t1] * int(round(hold_end * fps))


def render_frames(trace_paths, taus: list[float], frame_dir: Path, theme="dark", dpi=100.0,
                  workers: int | None = None, titles=None) -> None:
    # Draw each distinct tau once; repeats (holds) are file copies.
    unique, first = [], {}
    for i, t in enumerate(taus):
        key = round(t, 6)
        if key not in first:
            first[key] = i
            unique.append((i, t, str(frame_dir / f"f{i:05d}.png")))
    workers = workers or max(1, min(len(unique), (os.cpu_count() or 2) - 1))
    start, done = time.time(), 0
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker,
                                      initargs=([str(p) for p in trace_paths], theme, dpi, titles)) as pool:
        for _ in pool.imap_unordered(_draw_one, unique, chunksize=4):
            done += 1
            if done % 50 == 0 or done == len(unique):
                el = time.time() - start
                print(f"\r  drawn {done}/{len(unique)} frames  ({el:.0f}s, ~{el / done * (len(unique) - done):.0f}s left)",
                      end="", flush=True)
    print()
    for i, t in enumerate(taus):
        src = first[round(t, 6)]
        if src != i:
            shutil.copyfile(frame_dir / f"f{src:05d}.png", frame_dir / f"f{i:05d}.png")


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise SystemExit("ffmpeg not found on PATH (winget install Gyan.FFmpeg)")
    return exe


def encode_mp4(frame_dir: Path, fps: float, out: Path, crf: int = 18) -> Path:
    subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", str(frame_dir / "f%05d.png"),
                    "-c:v", "libx264", "-preset", "slow", "-crf", str(crf), "-tune", "animation",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
    return out


def encode_gif(frame_dir: Path, fps: float, out: Path, gif_fps: float = 15, width: int = 960) -> Path:
    # Two-pass palette: far smaller and cleaner than a fixed 256-colour GIF.
    vf = f"fps={gif_fps},scale={width}:-1:flags=lanczos"
    palette = frame_dir / "palette.png"
    subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frame_dir / "f%05d.png"),
                    "-vf", f"{vf},palettegen=max_colors=192:stats_mode=diff", str(palette)], check=True)
    subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frame_dir / "f%05d.png"),
                    "-i", str(palette), "-lavfi",
                    f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    "-loop", "0", str(out)], check=True)
    return out


def _parse_ticks(s: str, horizon: int):
    a, _, b = s.partition(":")
    return float(a or 0), float(b or horizon)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render a DeiceBUF trace to MP4 / GIF")
    ap.add_argument("traces", type=Path, nargs="+", help="one trace, or several of the same episode side by side")
    ap.add_argument("--titles", nargs="+", default=None, help="column titles for side-by-side")
    ap.add_argument("--ticks", default=None, help="start:end in simulated minutes (default whole episode)")
    ap.add_argument("--tps", type=float, default=7.5, help="simulated minutes per second of video")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--hold-start", type=float, default=1.0, help="seconds to hold the first frame")
    ap.add_argument("--hold-end", type=float, default=3.0, help="seconds to hold the last frame")
    ap.add_argument("--theme", default="dark", choices=["dark", "light"])
    ap.add_argument("--mp4", action="store_true", help="write an MP4 (default if neither format is given)")
    ap.add_argument("--gif", action="store_true", help="write a GIF (960 px wide, 15 fps)")
    ap.add_argument("--gif-width", type=int, default=960)
    ap.add_argument("--gif-fps", type=float, default=15)
    ap.add_argument("--preview", action="store_true", help="half-size, 15 fps draft")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None, help="output path without extension")
    ap.add_argument("--keep-frames", type=Path, default=None, help="also copy the PNG frames here")
    a = ap.parse_args(argv)

    # Build the renderer once here so a bad path or mismatched episodes fails now,
    # with a clear message, instead of inside every worker (where the pool would
    # keep restarting crashed workers and hang).
    missing = [str(p) for p in a.traces if not p.exists()]
    if missing:
        raise SystemExit("trace not found: " + ", ".join(missing)
                         + "\nrecord it first with visualizer/episode_trace.py")
    try:
        renderer = make_renderer(a.traces, a.theme, a.titles)
    except ValueError as e:
        raise SystemExit(str(e))
    tr = renderer.rs[0].tr if hasattr(renderer, "rs") else renderer.tr
    t0, t1 = _parse_ticks(a.ticks, tr.horizon) if a.ticks else (0.0, float(tr.horizon))
    t1 = min(t1, float(tr.horizon))
    fps, dpi = (15.0, 50.0) if a.preview else (a.fps, 100.0)
    want_mp4 = a.mp4 or not a.gif
    taus = frame_times(t0, t1, fps, a.tps, a.hold_start, a.hold_end)

    if len(a.traces) > 1:
        from compare import compare_stem
        stem = compare_stem(a.traces)
    else:
        stem = a.traces[0].name.replace(".pkl.gz", "")
    if a.ticks:
        stem += f"_t{int(t0)}-{int(t1)}"
    if a.theme != "dark":
        stem += f"_{a.theme}"
    if a.preview:
        stem += "_preview"
    out = a.out or OUT_DIR / stem
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"{stem}: minutes {t0:g}-{t1:g}, {len(taus)} frames at {fps:g} fps "
          f"({len(taus) / fps:.1f} s of video)")
    with tempfile.TemporaryDirectory(prefix="deicebuf_frames_") as tmp:
        tmp = Path(tmp)
        render_frames(a.traces, taus, tmp, a.theme, dpi, a.workers, a.titles)
        if want_mp4:
            p = encode_mp4(tmp, fps, out.with_suffix(".mp4"))
            print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")
        if a.gif:
            p = encode_gif(tmp, fps, out.with_suffix(".gif"), a.gif_fps, a.gif_width)
            print(f"  {p}  ({p.stat().st_size / 1e6:.1f} MB)")
        if a.keep_frames:
            a.keep_frames.mkdir(parents=True, exist_ok=True)
            for f in tmp.glob("f*.png"):
                shutil.copyfile(f, a.keep_frames / f.name)


if __name__ == "__main__":
    main()