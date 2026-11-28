"""Plot results.csv from bench.py.

  python plot.py results.csv --outdir figures

Writes three figures:
  throughput.png  throughput vs batch size, one panel per op/variant/kernel
  latency.png     p50 and p99 latency per backend at one batch size
  accuracy.png    mean MSE vs the FP64 reference per backend (log scale)
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Fixed categorical order: a backend keeps its color in every figure.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150,
})


def case_label(r):
    if r["op"] == "gaussian":
        return f"Gaussian {r['variant']} {r['ksize']}x{r['ksize']}"
    return "Sobel 3x3"


def colors_for(backends):
    return {b: PALETTE[i % len(PALETTE)] for i, b in enumerate(backends)}


def throughput(df, cmap, out):
    cases = df.drop_duplicates(["op", "variant", "ksize"])
    n = len(cases)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.4), sharey=False, squeeze=False)
    for ax, (_, c) in zip(axes[0], cases.iterrows()):
        sub = df[(df.op == c.op) & (df.variant == c.variant) & (df.ksize == c.ksize)]
        for b, g in sub.groupby("backend", sort=False):
            g = g.sort_values("batch")
            ax.plot(g.batch, g.throughput_img_s, color=cmap[b], lw=2, marker="o", ms=5, label=b)
        ax.set_xscale("log", base=2)
        ax.set_title(case_label(c), color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("batch size")
    axes[0][0].set_ylabel("throughput (img/s)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(len(l), 6), bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def latency(df, cmap, out, batch):
    sub = df[df.batch == batch]
    cases = sub.drop_duplicates(["op", "variant", "ksize"])
    n = len(cases)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6), squeeze=False)
    for ax, (_, c) in zip(axes[0], cases.iterrows()):
        s = sub[(sub.op == c.op) & (sub.variant == c.variant) & (sub.ksize == c.ksize)]
        y = np.arange(len(s))
        ax.barh(y, s.lat_p99_ms, height=0.6, color=[cmap[b] for b in s.backend], alpha=0.35,
                label="p99")
        ax.barh(y, s.lat_p50_ms, height=0.6, color=[cmap[b] for b in s.backend], label="p50")
        ax.set_yticks(y, s.backend)
        ax.invert_yaxis()
        ax.set_title(case_label(c), color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel(f"latency per batch of {batch} (ms)")
    fig.text(0.01, -0.02, "solid = p50, light = p99", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def accuracy(df, cmap, out):
    acc = df.groupby(["op", "variant", "ksize", "backend"], sort=False).mse_mean.max().reset_index()
    cases = acc.drop_duplicates(["op", "variant", "ksize"])
    n = len(cases)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.4), squeeze=False)
    for ax, (_, c) in zip(axes[0], cases.iterrows()):
        s = acc[(acc.op == c.op) & (acc.variant == c.variant) & (acc.ksize == c.ksize)]
        y = np.arange(len(s))
        ax.barh(y, s.mse_mean.clip(lower=1e-18), height=0.6, color=[cmap[b] for b in s.backend])
        ax.set_xscale("log")
        ax.set_yticks(y, s.backend)
        ax.invert_yaxis()
        ax.set_title(case_label(c), color=TEXT, fontsize=10, loc="left")
        ax.set_xlabel("MSE vs FP64 reference")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--latency-batch", type=int, default=1)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    os.makedirs(a.outdir, exist_ok=True)
    cmap = colors_for(list(dict.fromkeys(df.backend)))
    throughput(df, cmap, os.path.join(a.outdir, "throughput.png"))
    lb = a.latency_batch if a.latency_batch in set(df.batch) else int(df.batch.min())
    latency(df, cmap, os.path.join(a.outdir, "latency.png"), lb)
    accuracy(df, cmap, os.path.join(a.outdir, "accuracy.png"))
    print(f"wrote figures to {a.outdir}/")


if __name__ == "__main__":
    main()
