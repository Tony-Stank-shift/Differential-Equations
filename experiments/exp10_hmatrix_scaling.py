# -*- coding: utf-8 -*-
"""E4：H 矩阵组装 / matvec 时间 vs N（exp10）。

补的是 4.4 之前一直空着的 E4：README 只写了"H 矩阵模块完成"，没有**同 N 对照**的扩展性数据。

口径：
  · N ∈ {800, 1600, 3200}，ka=100、leaf=32、η=2、ε=1e-6（与 E5/E6 的主配置一致）；
  · 稠密侧：装配 Z（只测一次）→ `np.linalg.solve` 时间（min of 3）→ matvec 时间；
  · H 侧：`build_hmatrix`（ACA ε=1e-6）时间（min of 3）→ matvec 时间（median of 20）；
  · 误差：H·x vs Z·x 相对 2-范数（7 个向量，均值/最大）；
  · 幂律：对时间 vs N 做 log-log 最小二乘，报斜率与残差。
  · ⚠️ 不测"用 H 迭代求解"（GMRES 未实现）——本表只能叫"组装 + matvec"，不能叫"求解"。

运行：python experiments/exp10_hmatrix_scaling.py
输出：results/exp10_hmatrix_scaling.json、figures/exp10_hmatrix_scaling.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from cluster import build_cluster_tree                       # noqa: E402
from hmatrix import build_hmatrix, dense_provider            # noqa: E402
from mom import assemble_impedance, circle_geometry          # noqa: E402
import exp08_endtoend as e8                                  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
N_LIST = (800, 1600, 3200)
KA = 100.0
LEAF = 32
K = 1.0
ETA = 2.0
EPS = 1e-6
REPEATS = 3
MATVEC_REPEATS = 20


def time_call(fn, arg, repeats: int) -> float:
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(arg)
    return (time.perf_counter() - t0) / repeats


def time_min(fn, repeats: int = REPEATS):
    ts = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return out, float(min(ts)), ts


def fit_power(ns, ts):
    ns = np.asarray(ns, dtype=float)
    ts = np.asarray(ts, dtype=float)
    slope, intercept = np.polyfit(np.log(ns), np.log(ts), 1)
    pred = intercept + slope * np.log(ns)
    resid = float(np.max(np.abs(pred - np.log(ts))))
    return {"slope": float(slope), "intercept": float(intercept), "max_abs_resid_log": resid,
            "points": [int(n) for n in ns]}


def main() -> int:
    rows = []
    for n_seg in N_LIST:
        print(f"\n[N={n_seg}] 装配 Z ...", flush=True)
        geom = circle_geometry(KA, n_seg)
        t0 = time.perf_counter()
        z = assemble_impedance(K, geom)
        t_asm = time.perf_counter() - t0
        z = np.asarray(z)
        tree = build_cluster_tree(geom, leaf_size=LEAF)
        xs = e8.make_vectors(n_seg, seed=0)

        # 稠密：solve + matvec
        rhs = np.asarray(xs[0]).copy()
        _, t_solve, _ = time_min(lambda: np.linalg.solve(z, rhs))
        t_dm = float(np.median([time_call(lambda v: z @ v, x, MATVEC_REPEATS)
                                for x in xs[:3]]))
        # H：build + matvec
        h, t_build, _ = time_min(lambda: build_hmatrix(
            tree, dense_provider(z), eta=ETA, eps=EPS, max_rank=None))
        t_hm = float(np.median([time_call(h.matvec, x, MATVEC_REPEATS) for x in xs[:3]]))
        m = e8.metrics(h, z, xs, forced_rank=False)
        st = h.storage()
        rows.append({"n_segments": n_seg, "assemble_s": float(t_asm),
                     "dense_solve_s": float(t_solve), "dense_matvec_s": t_dm,
                     "h_build_s": float(t_build), "h_matvec_s": t_hm,
                     "entries": int(st["total_entries"]),
                     "compression": float(st["compression_vs_dense"]),
                     "max_rank": int(st["max_rank"]),
                     "err_mean": m["mean"], "err_max": m["max"],
                     "unconverged": int(st["unconverged_blocks"])})
        print(f"  asm {t_asm:.2f}s  dense solve {t_solve:.3f}s  H build {t_build:.3f}s  "
              f"H matvec {t_hm * 1e3:.2f}ms  comp {st['compression_vs_dense']:.2f}x  "
              f"err {m['mean']:.2e}", flush=True)

    ns = [r["n_segments"] for r in rows]
    fits = {
        "dense_solve": fit_power(ns, [r["dense_solve_s"] for r in rows]),
        "h_build": fit_power(ns, [r["h_build_s"] for r in rows]),
        "h_matvec": fit_power(ns, [r["h_matvec_s"] for r in rows]),
        "entries": fit_power(ns, [r["entries"] for r in rows]),
    }
    out = {"meta": {"ka": KA, "leaf": LEAF, "eta": ETA, "eps": EPS,
                    "repeats": REPEATS, "matvec_repeats": MATVEC_REPEATS,
                    "note": "H 侧只测组装+matvec；不测迭代求解（GMRES 未实现）",
                    "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "rows": rows, "fits": fits}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp10_hmatrix_scaling.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(rows)
    print("\n  幂律（log-log 最小二乘）：")
    for k, f in fits.items():
        print(f"    {k:<12s} N^{f['slope']:.3f}（max|resid log| {f['max_abs_resid_log']:.3f}）")
    print("\n  已写入 results/exp10_hmatrix_scaling.json / figures/exp10_hmatrix_scaling.png")
    return 0


def make_figure(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ns = [r["n_segments"] for r in rows]
    axes[0].plot(ns, [r["assemble_s"] for r in rows], "o-", label="assemble Z")
    axes[0].plot(ns, [r["dense_solve_s"] for r in rows], "s-", label="dense solve")
    axes[0].plot(ns, [r["h_build_s"] for r in rows], "^-", label="H build")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("N")
    axes[0].set_ylabel("time (s)")
    axes[0].set_title("assembly / build time vs N")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    axes[1].plot(ns, [r["dense_matvec_s"] * 1e3 for r in rows], "s-", label="dense matvec")
    axes[1].plot(ns, [r["h_matvec_s"] * 1e3 for r in rows], "^-", label="H matvec")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("N")
    axes[1].set_ylabel("matvec time (ms)")
    axes[1].set_title("matvec time vs N")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "exp10_hmatrix_scaling.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
