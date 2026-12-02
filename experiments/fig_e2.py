# -*- coding: utf-8 -*-
"""论文图 5-1（可读性版）：E2 的装配 / 纯 LU 求解 / 峰值内存，三面板一行。

尺寸按最终排版宽度设计（图宽 ≈ 论文正文宽 6.4 in），字号 7–8 pt 直接可读。
数据全部来自 results JSON（与表 3/4/5 同源）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
F = ROOT / "figures"


def main() -> int:
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6})

    a = json.loads((R / "exp02a_dense_time.json").read_text(encoding="utf-8"))
    b = json.loads((R / "exp02b_solve_scaling_multi.json").read_text(encoding="utf-8"))
    c = json.loads((R / "exp02c_dense_memory.json").read_text(encoding="utf-8"))

    pts = sorted((int(n), v["t_assemble"]["min"]) for n, v in a["assemble_solve"].items())
    ns = np.array([p[0] for p in pts], float)
    ts = np.array([p[1] for p in pts], float)
    keep = ns != 3200
    slope = np.polyfit(np.log(ns[keep]), np.log(ts[keep]), 1)[0]

    bp = sorted(b["per_point"], key=lambda p: p["n"])
    bn = np.array([p["n"] for p in bp], float)
    bt = np.array([p["t_min_s"] for p in bp], float)
    bslope = np.polyfit(np.log(bn), np.log(bt), 1)[0]

    cp = sorted(c["points"], key=lambda p: p["n_seg"])
    cn = np.array([p["n_seg"] for p in cp], float)
    cmib = np.array([p["peak_b"] for p in cp], float) / 2**20

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), constrained_layout=True)

    axes[0].loglog(ns, ts, "o-", ms=3, color="tab:blue")
    xs = np.linspace(ns.min(), ns.max(), 50)
    fit = np.polyfit(np.log(ns[keep]), np.log(ts[keep]), 1)
    axes[0].loglog(xs, np.exp(np.polyval(fit, np.log(xs))), "--", lw=0.8, color="gray",
                   label=f"fit $N^{{{slope:.2f}}}$")
    axes[0].set_title("assembly time")
    axes[0].set_xlabel("$N$")
    axes[0].set_ylabel("s")
    axes[0].legend(loc="upper left")

    axes[1].loglog(bn, bt, "s-", ms=3, color="tab:orange")
    axes[1].set_title(f"pure LU solve ($N^{{{bslope:.2f}}}$)")
    axes[1].set_xlabel("$N$")
    axes[1].set_ylabel("s")

    axes[2].loglog(cn, cmib, "^-", ms=3, color="tab:green")
    axes[2].axhline(4 * 1024, ls="--", lw=0.8, color="tab:red", label="4 GiB")
    axes[2].set_title("peak memory")
    axes[2].set_xlabel("$N$")
    axes[2].set_ylabel("MiB")
    axes[2].legend(loc="lower right")

    for ax in axes:
        ax.grid(alpha=0.3, which="major")
        ax.minorticks_off()
    F.mkdir(exist_ok=True)
    out = F / "fig_e2_time_memory.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"wrote {out}")
    print(f"assembly fit N^{slope:.4f}; solve fit N^{bslope:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
