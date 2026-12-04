"""Export an observed trajectory to MP4 (requires matplotlib and system FFmpeg)."""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, writers
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba

from .core import read_run


def export(source, output, mode="delta", fps=24):
    header, frames = read_run(source)
    if not frames:
        raise ValueError("No frames")
    if not writers.is_available("ffmpeg"):
        raise RuntimeError("Install FFmpeg and make it available on PATH")
    graph = header["graph"]
    scale = header["scales"][mode]
    act_scale = header["scales"]["activation"]
    def project(xyz):
        x, y, z = xyz
        return (x + 0.35*z, y + 0.28*z)
    positions = {n["id"]: project(n["xyz"]) for n in graph["nodes"]}
    coords = [positions[n["id"]] for n in graph["nodes"]]
    segments = [(positions[e["source"]], positions[e["target"]]) for e in graph["edges"]]
    fig, (ax, chart) = plt.subplots(1, 2, figsize=(12, 5), facecolor="#101820",
                                    gridspec_kw={"width_ratios": [3, 2]})
    for panel in (ax, chart):
        panel.set_facecolor("#101820")
        panel.tick_params(colors="#d9e4ef")
        for spine in panel.spines.values():
            spine.set_color("#536779")
    ax.set_xlim(-0.6, max(x for x, _ in coords) + 0.6)
    ax.set_ylim(-1.7, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    edges = LineCollection(segments)
    ax.add_collection(edges)
    nodes = ax.scatter([x for x, _ in coords], [y for _, y in coords], c="#fbbf24",
                       zorder=3)
    for n in graph["nodes"]:
        x, y = positions[n["id"]]
        ax.text(x, y-0.13, n["label"], fontsize=6, color="#d9e4ef", ha="center")
    chart.set_xlim(0, max(1, frames[-1]["step"]))
    chart.set_ylim(0, 1.02)
    chart.set_xlabel("Optimizer step", color="#d9e4ef")
    chart.set_ylabel("Fixed probe accuracy", color="#d9e4ef")
    curve, = chart.plot([], [], color="#2dd4bf", linewidth=2)
    chart.grid(alpha=0.2)
    title = fig.suptitle("", color="#d9e4ef")
    fig.text(.05, .03, f"Edge color: blue positive / coral negative | fixed full scale: {scale:g}"
             " | node size: mean absolute activation | no interpolation",
             color="#d9e4ef", fontsize=9)
    writer = FFMpegWriter(fps=fps, codec="h264", extra_args=["-pix_fmt", "yuv420p"])
    xs, ys = [], []
    try:
        with writer.saving(fig, str(output), dpi=110):
            for frame in frames:
                values = frame[mode]
                if values is None:
                    values = [0.0] * len(segments)
                amounts = [min(1.0, abs(v)/scale) for v in values]
                edges.set_linewidths([0.25 + 3*a for a in amounts])
                edges.set_colors([to_rgba("#38bdf8" if v >= 0 else "#fb7185",
                                          .06+.85*a) for v,a in zip(values, amounts)])
                nodes.set_sizes([15+90*min(1, abs(a)/act_scale) for a in frame["activation"]])
                xs.append(frame["step"])
                ys.append(frame["metrics"]["eval_accuracy"])
                curve.set_data(xs, ys)
                subtitle = "unavailable at initialization" if frame[mode] is None else (
                    f"saturated {sum(abs(v)>scale for v in values)}/{len(values)}"
                )
                title.set_text(f"DPSN | step {frame['step']} | {mode} | {subtitle}")
                writer.grab_frame(facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--mode", choices=["weight", "gradient", "delta"], default="delta")
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    export(args.source, args.output, args.mode, args.fps)


if __name__ == "__main__":
    main()
