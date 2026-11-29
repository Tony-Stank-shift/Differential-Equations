# -*- coding: utf-8 -*-
"""4.4 稳健性补测（exp09）：多 N × 多 seed。

为什么补（4.4 复核指出）：
  · 4.4 只有 N=1600、单 seed；
  · ka=150 有 67% 的块几何在训练集（只是频率外推）；
  · N=3200 不在 exp05 网格里 ⇒ 真正的几何留出。

口径（沿用 D40）：
  · fixed：eps=0 + cap=r（至多 r 步）；ACA：ε 自适应；NN：几何特征预测秩 + margin；
  · 误差 = ||Hx−Zx||/||Zx||（5 随机复向量 + ones + 1−i，均值/最大）；
  · build_time = 2 次中位数；NN 另记批量推理时间；
  · 等存储：每个 NN 点取 ACA 中 entries ≤ 它的最小误差点，按 (N,ka,seed,margin) 报。

运行：python experiments/exp09_robustness.py [--quick]
输出：results/exp09_robustness_{full,quick}.json、figures/exp09_robustness_{full,quick}.png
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

from cluster import build_cluster_tree                                    # noqa: E402
from hmatrix import build_hmatrix, dense_provider                         # noqa: E402
from mom import assemble_impedance, circle_geometry                       # noqa: E402
import exp05_label_dataset as ds                                          # noqa: E402
import exp08_endtoend as e8                                               # noqa: E402
from nnrank import predict_continuous, prepare_data, train_model          # noqa: E402
from features import SCALE_FEATURES                                       # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = RESULTS / "exp05_labels_full.npz"
LEAF = 32
K = 1.0
ETA = 2.0
N_LIST_FULL = (800, 1600, 3200)
N_LIST_QUICK = (800, 1600)
KA_LIST_FULL = (100.0, 150.0)
KA_LIST_QUICK = (100.0,)
SEEDS = (0, 1, 2)
FIXED_RANKS = (4, 6, 8, 10, 12)
EPS_LIST = (1e-2, 1e-4, 1e-6, 1e-8, 1e-9)
MARGINS = (0, 1, 2)
REPEATS = 2


def feature_matrix(geom, n_seg: int, ka: float, lows, mu, sd) -> np.ndarray:
    """一批低秩块的几何特征一次算完并标准化（批量推理，避免逐块 torch 调用）。"""
    rows = []
    for b in lows:
        f = ds.block_features(geom, ka, n_seg, LEAF, b.rows, b.cols)
        vec = np.array([f[k] for k in ds.FEATURES], dtype=np.float64)
        for j, name in enumerate(ds.FEATURES):
            if name in SCALE_FEATURES:
                vec[j] = np.log1p(vec[j])
        rows.append((vec - mu) / sd)
    return np.asarray(rows, dtype=np.float32)


def preds_all_margins(model, F: np.ndarray) -> np.ndarray:
    """一次批量预测；返回 (n_blocks, n_margins) 的整数秩（clip 由调用方做）。"""
    pred = predict_continuous(model, F)
    out = np.zeros((F.shape[0], len(MARGINS)), dtype=np.int64)
    for j, m in enumerate(MARGINS):
        out[:, j] = np.rint(pred + m).astype(np.int64)
    return out


def timed_build(fn):
    """构建 REPEATS 次取中位数。"""
    times = []
    h = None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        h = fn()
        times.append(time.perf_counter() - t0)
    return h, float(np.median(times)), times


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    if not DATA.exists():
        print(f"缺少 {DATA}；先跑 exp05")
        return 1
    d = prepare_data(DATA, seed=0)
    X, y = d["X"], d["y"]
    mu = d["mu"].astype(np.float64)
    sd = d["sd"].astype(np.float64)

    models = {}
    print("训练 NN（3 seeds）...", flush=True)
    for seed in SEEDS:
        t0 = time.perf_counter()
        model, hist = train_model(X[d["train"]], y[d["train"]], X[d["val"]], y[d["val"]],
                                  seed=seed, epochs=60 if quick else 200)
        models[seed] = model
        print(f"  seed {seed}: best_ep {hist['best_epoch']}  ({time.perf_counter() - t0:.0f}s)",
              flush=True)

    n_list = N_LIST_QUICK if quick else N_LIST_FULL
    ka_list = KA_LIST_QUICK if quick else KA_LIST_FULL
    out = {"meta": {"leaf": LEAF, "eta": ETA, "seeds": list(SEEDS),
                    "fixed_ranks": list(FIXED_RANKS), "eps_list": list(EPS_LIST),
                    "margins": list(MARGINS), "repeats": REPEATS,
                    "note": "N=3200 不在 exp05 网格 ⇒ 几何留出；build_time 2 次中位数；"
                            "NN 记批量推理时间；等存储见 equal_storage",
                    "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "geometries": []}
    for n_seg in n_list:
        for ka in ka_list:
            print(f"\n[N={n_seg} ka={ka:g}] 装配 Z ...", flush=True)
            xs = e8.make_vectors(n_seg)
            geom = circle_geometry(ka, n_seg)
            z = assemble_impedance(K, geom)
            tree = build_cluster_tree(geom, leaf_size=LEAF)
            z_dense = np.asarray(z)
            struct = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=1e-6, max_rank=None)
            lows = [b for b in struct.blocks if b.kind == "lowrank"]
            F = feature_matrix(geom, n_seg, ka, lows, mu, sd)
            idx = {(int(b.rows[0]), int(b.cols[0])): i for i, b in enumerate(lows)}
            pts = {"fixed": [], "aca": [], "nn": []}

            for r in FIXED_RANKS:
                h, dt, raw = timed_build(lambda r=r: build_hmatrix(
                    tree, dense_provider(z), eta=ETA, eps=0.0, max_rank=r))
                m = e8.metrics(h, z_dense, xs, forced_rank=True)
                m.update({"r": int(r), "build_time": dt, "build_times": raw})
                pts["fixed"].append(m)

            for eps in EPS_LIST:
                h, dt, raw = timed_build(lambda eps=eps: build_hmatrix(
                    tree, dense_provider(z), eta=ETA, eps=eps, max_rank=None))
                m = e8.metrics(h, z_dense, xs, forced_rank=False)
                m.update({"eps": float(eps), "build_time": dt, "build_times": raw})
                pts["aca"].append(m)

            for seed in SEEDS:
                t_inf = time.perf_counter()
                caps = preds_all_margins(models[seed], F)
                infer_time = time.perf_counter() - t_inf
                for j, margin in enumerate(MARGINS):
                    def cap_m(rows, cols, caps=caps, idx=idx, j=j):
                        i = idx[(int(rows[0]), int(cols[0]))]
                        return int(np.clip(caps[i, j], 1, min(rows.size, cols.size)))

                    h, dt, raw = timed_build(lambda: build_hmatrix(
                        tree, dense_provider(z), eta=ETA, eps=0.0, max_rank=cap_m))
                    m = e8.metrics(h, z_dense, xs, forced_rank=True)
                    m.update({"seed": int(seed), "margin": int(margin),
                              "build_time": dt, "build_times": raw,
                              "infer_time": float(infer_time)})
                    pts["nn"].append(m)
                print(f"  seed {seed}: NN 点完成（margins {MARGINS}）", flush=True)

            equal = []
            for m in pts["nn"]:
                cand = [a for a in pts["aca"] if a["entries"] <= m["entries"]]
                if cand:
                    best = min(cand, key=lambda a: a["mean"])
                    equal.append({"seed": m["seed"], "margin": m["margin"],
                                  "nn_entries": m["entries"], "nn_err": m["mean"],
                                  "aca_eps": best["eps"], "aca_entries": best["entries"],
                                  "aca_err": best["mean"],
                                  "nn_over_aca": m["mean"] / best["mean"]})
            agg = []
            for margin in MARGINS:
                sub = [m for m in pts["nn"] if m["margin"] == margin]
                errs = [m["mean"] for m in sub]
                agg.append({"margin": margin,
                            "err_mean": float(np.mean(errs)),
                            "err_min": float(np.min(errs)), "err_max": float(np.max(errs)),
                            "entries_mean": float(np.mean([m["entries"] for m in sub])),
                            "build_time_mean": float(np.mean([m["build_time"] for m in sub])),
                            "infer_time_mean": float(np.mean([m["infer_time"] for m in sub]))})
            out["geometries"].append({"n_segments": n_seg, "ka": ka, "points": pts,
                                      "equal_storage": equal, "nn_agg": agg,
                                      "n_lowrank_blocks": len(lows)})
            print(f"  完成：{len(pts['fixed'])} fixed / {len(pts['aca'])} ACA / "
                  f"{len(pts['nn'])} NN 点", flush=True)

    RESULTS.mkdir(exist_ok=True)
    tag = "quick" if quick else "full"
    (RESULTS / f"exp09_robustness_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(out, tag)
    summarize(out)
    print(f"\n  已写入 results/exp09_robustness_{tag}.json / figures/exp09_robustness_{tag}.png")
    return 0


def summarize(out: dict) -> None:
    print("\n  跨 N/seed 汇总（NN m=2 等存储比 NN/ACA）：")
    ratios = [e["nn_over_aca"] for g in out["geometries"] for e in g["equal_storage"]
              if e["margin"] == 2]
    if ratios:
        print(f"    ratio min/median/max = {min(ratios):.2f} / {np.median(ratios):.2f} / {max(ratios):.2f}")
    for g in out["geometries"]:
        a = {x["margin"]: x for x in g["nn_agg"]}
        print(f"    N={g['n_segments']:4d} ka={g['ka']:5.0f}: "
              f"NN m=2 err {a[2]['err_min']:.2e}–{a[2]['err_max']:.2e}（mean {a[2]['err_mean']:.2e}）, "
              f"entries ~{a[2]['entries_mean']:.0f}, infer {a[2]['infer_time_mean']:.2f}s")


def make_figure(out: dict, tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    n_list = sorted({g["n_segments"] for g in out["geometries"]})
    fig, axes = plt.subplots(1, len(n_list), figsize=(5.2 * len(n_list), 4.4), squeeze=False)
    colors = {"fixed": "tab:blue", "aca": "tab:green", "nn": "tab:red"}
    for ax, n in zip(axes[0], n_list):
        for g in out["geometries"]:
            if g["n_segments"] != n:
                continue
            for method in ("fixed", "aca"):
                pts = g["points"][method]
                ax.plot([p["entries"] for p in pts], [p["mean"] for p in pts], "o-",
                        color=colors[method], alpha=0.6,
                        label=f"{method} ka={g['ka']:g}")
            for margin in (0, 2):
                sub = [p for p in g["points"]["nn"] if p["margin"] == margin]
                if sub:
                    ax.plot([np.mean([p["entries"] for p in sub])],
                            [np.mean([p["mean"] for p in sub])], "s",
                            color=colors["nn"], alpha=0.85,
                            label=f"NN m={margin} ka={g['ka']:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"N={n}")
        ax.set_xlabel("stored entries")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6)
    axes[0][0].set_ylabel("matvec rel. error (mean)")
    fig.tight_layout()
    fig.savefig(FIGURES / f"exp09_robustness_{tag}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
