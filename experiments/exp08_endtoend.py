# -*- coding: utf-8 -*-
"""4.4 / E6 端到端：固定秩 / ACA 自适应 / NN 预测 三方对比（exp08）。

验收（台账 4.4）：「误差-耗时曲线三线齐备」。

============================================================================
口径
============================================================================
- 几何：N=1600、leaf=32、η=2、k=1；两个频率：
    ka=100（训练分布内）与 ka=150（**外推**：NN 训练只见过 ka≤100）。
- 参考：稠密 Z（直接 matvec）。
- 三种"秩选择策略"：
  1. **fixed**：每个可容许块**恰好** r 步 ACA（`eps=0, max_rank=r`），r 扫 4..24；
  2. **ACA**：标准自适应，ε 扫 1e-2..1e-7；
  3. **NN**：MLP 用**几何特征**逐块预测秩，块按预测秩**恰好** r 步（`eps=0, max_rank=callable`）；
     外推风险用 margin m∈{0,1,2,3} 当曲线旋钮（预测秩 + m）。
- 指标：H 构建时间（秒）、matvec 时间、存储条目/压缩比、matvec 相对误差
  （5 个随机复向量 + ones + ±1，报均值与最大）。
- NN 只用几何（m,n,kL,距离,半径,角差…），**不看块内容**；这是"免 ACA 搜索"的前提。

运行：python experiments/exp08_endtoend.py [--quick]
输出：results/exp08_endtoend.json、figures/exp08_endtoend.png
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
from nnrank import predict_continuous, prepare_data, train_model          # noqa: E402
from features import SCALE_FEATURES                                       # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = RESULTS / "exp05_labels_full.npz"
N_SEG = 1600
LEAF = 32
K = 1.0
ETA = 2.0
FIXED_RANKS = (4, 6, 8, 10, 12, 16, 20, 24)
EPS_LIST = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
MARGINS = (0, 1, 2, 3)
N_X = 7


def make_vectors(n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    xs = [rng.normal(size=n) + 1j * rng.normal(size=n) for _ in range(5)]
    xs.append(np.ones(n, dtype=complex))
    xs.append(np.ones(n, dtype=complex) * complex(1.0, -1.0))
    return xs


def matvec_error(h, z_dense, xs) -> dict:
    errs = []
    for x in xs:
        ref = z_dense @ x
        err = np.linalg.norm(h.matvec(x) - ref) / np.linalg.norm(ref)
        errs.append(float(err))
    return {"mean": float(np.mean(errs)), "max": float(np.max(errs)), "per_x": errs}


def matvec_time(h, xs) -> float:
    t = time.perf_counter()
    for x in xs:
        h.matvec(x)
    return (time.perf_counter() - t) / len(xs)


def metrics(h, z_dense, xs) -> dict:
    st = h.storage()
    return {"build_time": None, "matvec_time": matvec_time(h, xs),
            "entries": int(st["total_entries"]), "compression": float(st["compression_vs_dense"]),
            "max_rank": int(st["max_rank"]), "median_rank": float(st["median_rank"]),
            "unconverged": int(st["unconverged_blocks"]), **matvec_error(h, z_dense, xs)}


def run_geometry(ka: float, model, mu, sd, xs, quick: bool) -> dict:
    print(f"\n[ka={ka:g}] 装配 Z ...", flush=True)
    geom = circle_geometry(ka, N_SEG)
    z = assemble_impedance(K, geom)
    tree = build_cluster_tree(geom, leaf_size=LEAF)
    z_dense = np.asarray(z)
    points = {"fixed": [], "aca": [], "nn": []}

    # 1) 固定秩
    ranks = FIXED_RANKS[:4] if quick else FIXED_RANKS
    for r in ranks:
        t0 = time.perf_counter()
        h = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=0.0, max_rank=r)
        dt = time.perf_counter() - t0
        m = metrics(h, z_dense, xs)
        m.update({"r": int(r), "build_time": dt})
        points["fixed"].append(m)
        print(f"  fixed r={r:2d}: {dt:6.2f}s  err {m['mean']:.2e}/{m['max']:.2e}  "
              f"comp {m['compression']:.2f}x", flush=True)

    # 2) ACA 自适应
    for eps in (EPS_LIST[:2] if quick else EPS_LIST):
        t0 = time.perf_counter()
        h = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=eps, max_rank=None)
        dt = time.perf_counter() - t0
        m = metrics(h, z_dense, xs)
        m.update({"eps": float(eps), "build_time": dt})
        points["aca"].append(m)
        print(f"  aca eps={eps:.0e}: {dt:6.2f}s  err {m['mean']:.2e}/{m['max']:.2e}  "
              f"comp {m['compression']:.2f}x  unconv {m['unconverged']}", flush=True)

    # 3) NN 预测秩（逐块；特征只来自几何）
    feat_cache: dict[tuple[int, int], int] = {}

    def predict_cap(rows, cols, margin: int) -> int:
        key = (int(rows[0]), int(cols[0]))
        if key not in feat_cache:
            f = ds.block_features(geom, ka, N_SEG, LEAF, rows, cols)
            vec = np.array([f[k] for k in ds.FEATURES], dtype=np.float64)
            # 必须和训练时同一个变换：尺度量 log1p，再按训练集 mu/sd 标准化
            for j, name in enumerate(ds.FEATURES):
                if name in SCALE_FEATURES:
                    vec[j] = np.log1p(vec[j])
            feat_cache[key] = (vec - mu) / sd
        vec = feat_cache[key]
        return int(np.clip(np.rint(predict_continuous(model, vec[None, :].astype(np.float32))[0])
                           + margin, 1, min(rows.size, cols.size)))

    for margin in (MARGINS[:2] if quick else MARGINS):
        caps: dict[tuple[int, int], int] = {}

        def cap_fn(rows, cols, margin=margin):
            caps[(int(rows[0]), int(cols[0]))] = predict_cap(rows, cols, margin)
            return caps[(int(rows[0]), int(cols[0]))]

        t0 = time.perf_counter()
        h = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=0.0, max_rank=cap_fn)
        dt = time.perf_counter() - t0
        m = metrics(h, z_dense, xs)
        m.update({"margin": int(margin), "build_time": dt})
        points["nn"].append(m)
        print(f"  nn  m={margin}: {dt:6.2f}s  err {m['mean']:.2e}/{m['max']:.2e}  "
              f"comp {m['compression']:.2f}x  maxr {m['max_rank']}", flush=True)

    # NN 在目标几何上的秩预测质量（对比逐块真 SVD 秩）
    rng = np.random.default_rng(0)
    picks = rng.choice(len([b for b in h.blocks if b.kind == "lowrank"]), size=60, replace=False) \
        if len([b for b in h.blocks if b.kind == "lowrank"]) > 60 else None
    errs = []
    svd_errs = []
    lows = [b for b in h.blocks if b.kind == "lowrank"]
    sel = picks if picks is not None else range(len(lows))
    for i in sel:
        b = lows[int(i)]
        blk = z[np.ix_(b.rows, b.cols)]
        s = np.linalg.svd(blk, compute_uv=False)
        true_r = int(np.sum(s / s[0] > 1e-6))
        pred = predict_cap(b.rows, b.cols, 0)
        svd_errs.append(pred - true_r)
        errs.append(abs(pred - true_r))
    nn_quality = {"n": len(svd_errs), "mae": float(np.mean(errs)),
                  "under_rate": float(np.mean(np.array(svd_errs) < 0)),
                  "exact": float(np.mean(np.array(svd_errs) == 0))}
    print(f"  NN 秩预测（{nn_quality['n']} 块）：MAE {nn_quality['mae']:.2f}、"
          f"低估 {nn_quality['under_rate']:.1%}、精确 {nn_quality['exact']:.1%}", flush=True)
    return {"ka": ka, "n_segments": N_SEG, "leaf": LEAF, "points": points,
            "nn_quality": nn_quality}


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    if not DATA.exists():
        print(f"缺少 {DATA}；先跑 exp05")
        return 1
    d = prepare_data(DATA, seed=0)
    X, y = d["X"], d["y"]
    print("训练 NN（分量切分，seed 0）...", flush=True)
    t0 = time.perf_counter()
    model, hist = train_model(X[d["train"]], y[d["train"]], X[d["val"]], y[d["val"]],
                              seed=0, epochs=60 if quick else 200)
    print(f"  训练完成 {time.perf_counter() - t0:.0f}s（best_ep {hist['best_epoch']}）", flush=True)
    mu = d["mu"].astype(np.float64)
    sd = d["sd"].astype(np.float64)

    geoms = [100.0] if quick else [100.0, 150.0]
    out = {"meta": {"n_segments": N_SEG, "leaf": LEAF, "eta": ETA,
                    "fixed_ranks": list(FIXED_RANKS), "eps_list": list(EPS_LIST),
                    "margins": list(MARGINS), "n_x": N_X,
                    "note": "fixed/NN 用 eps=0 + 秩上限（恰好 r 步）；ACA 用 ε 自适应；"
                            "NN 特征只来自几何；ka=150 是训练分布外推",
                    "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "nn_train": {"best_epoch": hist["best_epoch"]},
           "geometries": []}
    xs = make_vectors(N_SEG)
    for ka in geoms:
        out["geometries"].append(run_geometry(ka, model, mu, sd, xs, quick))

    RESULTS.mkdir(exist_ok=True)
    tag = "quick" if quick else "full"
    (RESULTS / f"exp08_endtoend_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(out)
    print(f"\n  已写入 results/exp08_endtoend_{tag}.json / figures/exp08_endtoend.png")
    return 0


def make_figure(out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    colors = {"fixed": "tab:blue", "aca": "tab:green", "nn": "tab:red"}
    labels = {"fixed": "fixed rank", "aca": "ACA adaptive", "nn": "NN rank"}
    for g in out["geometries"]:
        for method in ("fixed", "aca", "nn"):
            pts = g["points"][method]
            t = [p["build_time"] for p in pts]
            e = [p["mean"] for p in pts]
            axes[0].plot(t, e, "o-" if method != "nn" else "s-",
                         color=colors[method], alpha=0.55 if g["ka"] != out["geometries"][-1]["ka"] else 1.0,
                         label=f"{labels[method]} (ka={g['ka']:g})")
            axes[1].plot([p["compression"] for p in pts], e, "o-",
                         color=colors[method],
                         alpha=0.55 if g["ka"] != out["geometries"][-1]["ka"] else 1.0)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("H build time (s)")
    axes[0].set_ylabel("matvec rel. error (mean)")
    axes[0].set_title("error vs build time")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("compression vs dense (entries)")
    axes[1].set_ylabel("matvec rel. error (mean)")
    axes[1].set_title("error vs compression")
    axes[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGURES / "exp08_endtoend.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
