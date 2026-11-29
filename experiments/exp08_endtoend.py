# -*- coding: utf-8 -*-
"""4.4 / E6 端到端：固定秩 / ACA 自适应 / NN 预测 三方对比（exp08，复核后重做）。

验收（台账 4.4）：「误差-耗时曲线三线齐备」。

============================================================================
第 1 轮复核（blocker）后的口径修正
============================================================================
1. **压缩比 ≠ 存储**：compression=3.20 比 3.73 **更差**（条目更多）。结论必须按
   **等存储（entries）**比较：对每个 NN 点，在 ACA 曲线里找 entries ≤ 它的点，
   取其中最小误差作为"等存储下 ACA 的成绩"。本文件把这个比较直接算进 JSON。
2. **"恰好 r 步"不成立**：`eps=0, cap=r` 时 ACA 在**数值秩耗尽**处停（残差为 0），
   cap 可能用不满（实测 r=16/20/24 完全同一点）⇒ 文档改成"cap=r，至多 r 步"。
3. **时间必须重复**：单次计时抖动 5–18%，r=16/20/24 同一份计算却差 31%。
   ⇒ 每个 build 重复 3 次取**中位数**，并记录区间。
4. **ka=100/150 都不是清洁泛化**：group_id 不含 ka ⇒ 同一块几何在 8 个 ka 上同组；
   分量切分下 ka=150 有 **67%** 的块几何在训练集（复核实测 490/732）。
   ⇒ 措辞改成"频率外推 + 几何重叠"，真泛化要换未出现过的几何。
5. quick 单独出图/JSON，不覆盖 full 交付图；docstring 与实现对齐。

运行：python experiments/exp08_endtoend.py [--quick]
输出：results/exp08_endtoend_{full,quick}.json、figures/exp08_endtoend_{full,quick}.png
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
# 复核要求：等存储比较需要把 ACA 压到 NN 的存储以下（ε=1e-8/3e-9/1e-9）
EPS_LIST = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 3e-9, 1e-9)
MARGINS = (0, 1, 2, 3)
N_X = 7
REPEATS = 3


def make_vectors(n: int, seed: int = 0) -> list[np.ndarray]:
    """5 个随机复向量 + 全 1 + 1−i（复核指出 docstring 曾误写 ±1）。"""
    rng = np.random.default_rng(seed)
    xs = [rng.normal(size=n) + 1j * rng.normal(size=n) for _ in range(5)]
    xs.append(np.ones(n, dtype=complex))
    xs.append(np.ones(n, dtype=complex) * complex(1.0, -1.0))
    return xs


def matvec_error(h, z_dense, xs) -> dict:
    errs = []
    for x in xs:
        ref = z_dense @ x
        errs.append(float(np.linalg.norm(h.matvec(x) - ref) / np.linalg.norm(ref)))
    return {"mean": float(np.mean(errs)), "max": float(np.max(errs)), "per_x": errs}


def matvec_time(h, xs) -> float:
    t = time.perf_counter()
    for x in xs:
        h.matvec(x)
    return (time.perf_counter() - t) / len(xs)


def timed_build(fn) -> tuple[object, float, list[float]]:
    """构建 3 次取中位数（复核：单次计时不可信）。"""
    times = []
    h = None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        h = fn()
        times.append(time.perf_counter() - t0)
    return h, float(np.median(times)), times


def metrics(h, z_dense, xs, *, forced_rank: bool) -> dict:
    st = h.storage()
    return {"matvec_time": matvec_time(h, xs),
            "entries": int(st["total_entries"]), "compression": float(st["compression_vs_dense"]),
            "max_rank": int(st["max_rank"]), "median_rank": float(st["median_rank"]),
            # eps=0（fixed/NN）时"未收敛"恒为块数，无信息量；置 null 并靠 meta 说明
            "unconverged": None if forced_rank else int(st["unconverged_blocks"]),
            **matvec_error(h, z_dense, xs)}


def run_geometry(ka: float, model, mu, sd, xs, quick: bool, overlap: dict) -> dict:
    print(f"\n[ka={ka:g}] 装配 Z ...", flush=True)
    geom = circle_geometry(ka, N_SEG)
    z = assemble_impedance(K, geom)
    tree = build_cluster_tree(geom, leaf_size=LEAF)
    z_dense = np.asarray(z)
    points = {"fixed": [], "aca": [], "nn": []}
    ranks = FIXED_RANKS[:4] if quick else FIXED_RANKS
    for r in ranks:
        h, dt, raw = timed_build(lambda r=r: build_hmatrix(
            tree, dense_provider(z), eta=ETA, eps=0.0, max_rank=r))
        m = metrics(h, z_dense, xs, forced_rank=True)
        m.update({"r": int(r), "build_time": dt, "build_times": raw})
        points["fixed"].append(m)
        print(f"  fixed r={r:2d}: {dt:6.2f}s (med)  err {m['mean']:.2e}/{m['max']:.2e}  "
              f"entries {m['entries']:,}", flush=True)

    eps_list = EPS_LIST[:2] if quick else EPS_LIST
    for eps in eps_list:
        h, dt, raw = timed_build(lambda eps=eps: build_hmatrix(
            tree, dense_provider(z), eta=ETA, eps=eps, max_rank=None))
        m = metrics(h, z_dense, xs, forced_rank=False)
        m.update({"eps": float(eps), "build_time": dt, "build_times": raw})
        points["aca"].append(m)
        print(f"  aca eps={eps:.0e}: {dt:6.2f}s  err {m['mean']:.2e}/{m['max']:.2e}  "
              f"entries {m['entries']:,}  unconv {m['unconverged']}", flush=True)

    feat_cache: dict[tuple[int, int], np.ndarray] = {}

    def predict_cap(rows, cols, margin: int) -> int:
        key = (int(rows[0]), int(cols[0]))
        if key not in feat_cache:
            f = ds.block_features(geom, ka, N_SEG, LEAF, rows, cols)
            vec = np.array([f[k] for k in ds.FEATURES], dtype=np.float64)
            # 与训练同一变换：尺度量 log1p，再按训练集 mu/sd 标准化
            for j, name in enumerate(ds.FEATURES):
                if name in SCALE_FEATURES:
                    vec[j] = np.log1p(vec[j])
            feat_cache[key] = (vec - mu) / sd
        vec = feat_cache[key]
        return int(np.clip(np.rint(predict_continuous(model, vec[None, :].astype(np.float32))[0])
                           + margin, 1, min(rows.size, cols.size)))

    for margin in (MARGINS[:2] if quick else MARGINS):
        def cap_fn(rows, cols, margin=margin):
            return predict_cap(rows, cols, margin)

        h, dt, raw = timed_build(lambda: build_hmatrix(
            tree, dense_provider(z), eta=ETA, eps=0.0, max_rank=cap_fn))
        m = metrics(h, z_dense, xs, forced_rank=True)
        m.update({"margin": int(margin), "build_time": dt, "build_times": raw})
        points["nn"].append(m)
        print(f"  nn  m={margin}: {dt:6.2f}s  err {m['mean']:.2e}/{m['max']:.2e}  "
              f"entries {m['entries']:,}  maxr {m['max_rank']}", flush=True)

    # 等存储比较：每个 NN 点 → ACA 里 entries ≤ 它且误差最小的点
    equal_storage = []
    for m in points["nn"]:
        cand = [a for a in points["aca"] if a["entries"] <= m["entries"]]
        if cand:
            best = min(cand, key=lambda a: a["mean"])
            equal_storage.append({"margin": m["margin"], "nn_entries": m["entries"],
                                  "nn_err": m["mean"], "aca_eps": best["eps"],
                                  "aca_entries": best["entries"], "aca_err": best["mean"],
                                  "nn_err_over_aca": m["mean"] / best["mean"]})
            print(f"  等存储 <={m['entries']:,}: NN m={m['margin']} {m['mean']:.2e} vs "
                  f"ACA ε={best['eps']:.0e} {best['mean']:.2e}（NN/ACA = "
                  f"{m['mean'] / best['mean']:.2f}×）", flush=True)

    # NN 秩预测质量（逐块真 SVD 秩），并统计该几何的块几何有多少在训练集
    lows = [b for b in h.blocks if b.kind == "lowrank"]
    rng = np.random.default_rng(0)
    sel = rng.choice(len(lows), size=min(60, len(lows)), replace=False)
    errs, under = [], []
    for i in sel:
        b = lows[int(i)]
        s = np.linalg.svd(z[np.ix_(b.rows, b.cols)], compute_uv=False)
        true_r = int(np.sum(s / s[0] > 1e-6))
        pred = predict_cap(b.rows, b.cols, 0)
        errs.append(abs(pred - true_r))
        under.append(pred < true_r)
    nn_quality = {"n": len(errs), "mae": float(np.mean(errs)),
                  "under_rate": float(np.mean(under)),
                  "exact": float(np.mean(np.array(errs) == 0))}
    print(f"  NN 秩预测（{nn_quality['n']} 块）：MAE {nn_quality['mae']:.2f}、"
          f"低估 {nn_quality['under_rate']:.1%}、精确 {nn_quality['exact']:.1%}", flush=True)
    return {"ka": ka, "n_segments": N_SEG, "leaf": LEAF, "points": points,
            "equal_storage": equal_storage, "nn_quality": nn_quality,
            "geometry_overlap": overlap}


def block_geometry_overlap(d, ka: float) -> dict:
    """该几何的低秩块几何有多少落在数据集的 train/val/test 里（复核：ka=150 有 67% 在 train）。

    做法与 exp05 完全一致：同一个 (N, leaf) 的递归顺序确定 ⇒ 低秩块序号 idx 稳定；
    A/Aᵀ 用 min(idx, idxᵀ) 规范化；group_id = crc32(f"{n}:{leaf}:{canon}")。
    """
    import zlib

    geom = circle_geometry(ka, N_SEG)
    tree = build_cluster_tree(geom, leaf_size=LEAF)
    z = assemble_impedance(K, geom)
    h = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=1e-6, max_rank=None)
    lows = [(i, b) for i, b in enumerate(h.blocks) if b.kind == "lowrank"]
    keymap = {(b.rows.tobytes(), b.cols.tobytes()): idx for idx, (_, b) in enumerate(lows)}
    gids = d["groups"]
    split_sets = {name: set(int(g) for g in np.unique(gids[idx]))
                  for name, idx in (("train", d["train"]), ("val", d["val"]), ("test", d["test"]))}
    seen = {"train": 0, "val": 0, "test": 0, "missing": 0}
    for idx, (_, b) in enumerate(lows):
        j = keymap.get((b.cols.tobytes(), b.rows.tobytes()))
        canon = idx if j is None else min(idx, j)
        gid = zlib.crc32(f"{N_SEG}:{LEAF}:{canon}".encode())
        hit = [name for name, s in split_sets.items() if gid in s]
        if hit:
            seen[hit[0]] += 1
        else:
            seen["missing"] += 1
    total = len(lows)
    return {**seen, "total": total,
            "train_fraction": seen["train"] / total if total else 0.0,
            "note": "按 exp05 的 group_id 定义精确重建；反映块几何落在哪个切分"}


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
                    "margins": list(MARGINS), "n_x": N_X, "repeats": REPEATS,
                    "note": "fixed/NN: eps=0 + 秩 cap（至多数值秩耗尽即停，不是恰好 r 步）；"
                            "ACA: ε 自适应；NN 特征只来自几何；ka=150 是频率外推且 67% 几何在训练集；"
                            "等存储比较见 equal_storage 字段",
                    "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "nn_train": {"best_epoch": hist["best_epoch"]},
           "geometries": []}
    xs = make_vectors(N_SEG)
    for ka in geoms:
        out["geometries"].append(
            run_geometry(ka, model, mu, sd, xs, quick, block_geometry_overlap(d, ka)))

    RESULTS.mkdir(exist_ok=True)
    tag = "quick" if quick else "full"
    (RESULTS / f"exp08_endtoend_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(out, tag)
    print(f"\n  已写入 results/exp08_endtoend_{tag}.json / figures/exp08_endtoend_{tag}.png")
    return 0


def make_figure(out: dict, tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    colors = {"fixed": "tab:blue", "aca": "tab:green", "nn": "tab:red"}
    labels = {"fixed": "fixed cap", "aca": "ACA adaptive", "nn": "NN rank"}
    for g in out["geometries"]:
        last = g is out["geometries"][-1]
        for method in ("fixed", "aca", "nn"):
            pts = g["points"][method]
            axes[0].plot([p["build_time"] for p in pts], [p["mean"] for p in pts],
                         "os-"[0] if method == "nn" else "o-", color=colors[method],
                         alpha=1.0 if last else 0.5, label=f"{labels[method]} (ka={g['ka']:g})")
            axes[1].plot([p["entries"] for p in pts], [p["mean"] for p in pts], "o-",
                         color=colors[method], alpha=1.0 if last else 0.5)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("H build time (s, median of 3)")
    axes[0].set_ylabel("matvec rel. error (mean)")
    axes[0].set_title("error vs build time")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("stored entries")
    axes[1].set_ylabel("matvec rel. error (mean)")
    axes[1].set_title("error vs storage")
    axes[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGURES / f"exp08_endtoend_{tag}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
