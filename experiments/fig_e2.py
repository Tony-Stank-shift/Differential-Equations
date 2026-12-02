# -*- coding: utf-8 -*-
"""论文图 5-1：E2 的装配 / 纯 LU 求解 / 内存（三面板，全部来自 results JSON）。

为什么重画（5.2–5.6 审计）：
  旧 `figures/exp02a_dense_time.png` 的 solve 面板用的是 `assemble_solve[*].t_solve`
  （含装配、N≤8000），而论文表 4 用的是 `exp02b` 的纯 LU（N≤14000）——两套数据，
  图里还标着 N^2.319 / 50–498 GFLOP/s，与正文 1.70 / 32–458 冲突。
本脚本统一从三个 JSON 取数，画一张与表 3/4/5 一一对应的图。

运行：python experiments/fig_e2.py
输出：figures/fig_e2_time_memory.png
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
    a = json.loads((R / "exp02a_dense_time.json").read_text(encoding="utf-8"))
    b = json.loads((R / "exp02b_solve_scaling_multi.json").read_text(encoding="utf-8"))
    c = json.loads((R / "exp02c_dense_memory.json").read_text(encoding="utf-8"))

    # 装配：min 时间；拟合剔除被负载污染的 N=3200（与正文一致）
    pts = [(int(n), v["t_assemble"]["min"]) for n, v in a["assemble_solve"].items()]
    pts.sort()
    ns = np.array([p[0] for p in pts], float)
    ts = np.array([p[1] for p in pts], float)
    keep = ns != 3200
    slope = np.polyfit(np.log(ns[keep]), np.log(ts[keep]), 1)[0]

    # 纯 LU：exp02b
    bp = sorted(b["per_point"], key=lambda p: p["n"])
    bn = np.array([p["n"] for p in bp], float)
    bt = np.array([p["t_min_s"] for p in bp], float)
    bslope = np.polyfit(np.log(bn), np.log(bt), 1)[0]

    # 内存：exp02c
    cp = sorted(c["points"], key=lambda p: p["n_seg"])
    cn = np.array([p["n_seg"] for p in cp], float)
    cmib = np.array([p["peak_b"] for p in cp], float) / 2**20

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.3))

    axes[0].loglog(ns, ts, "o-", color="tab:blue")
    xs = np.linspace(ns.min(), ns.max(), 50)
    axes[0].loglog(xs, np.exp(np.polyval(np.polyfit(np.log(ns[keep]), np.log(ts[keep]), 1), np.log(xs))),
                   "--", color="gray", lw=1, label=f"fit N^{slope:.3f} (N=3200 excluded)")
    axes[0].set_title("assembly time (min) vs N")
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("time (s)")
    axes[0].legend(fontsize=8)

    axes[1].loglog(bn, bt, "s-", color="tab:orange")
    axes[1].set_title(f"pure LU solve (exp02b), N^{bslope:.2f}")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("time (s)")

    axes[2].loglog(cn, cmib, "^-", color="tab:green")
    axes[2].axhline(4 * 1024, ls="--", color="tab:red", lw=1, label="4 GiB")
    axes[2].set_title("dense peak memory vs N (exp02c)")
    axes[2].set_xlabel("N")
    axes[2].set_ylabel("peak (MiB)")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    F.mkdir(exist_ok=True)
    out = F / "fig_e2_time_memory.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"wrote {out}")
    print(f"assembly fit N^{slope:.4f}（剔 3200，{keep.sum()} 点）; solve fit N^{bslope:.4f}（{bn.size} 点）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
