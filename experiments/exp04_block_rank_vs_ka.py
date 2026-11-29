# -*- coding: utf-8 -*-
"""E5 / 3.4:块秩 vs 电尺寸 ka(exp04)。

============================================================================
问题
============================================================================
H 矩阵的远场块能不能低秩近似,取决于**块的电气尺寸** k·L,而不是段数。
本实验固定:

    · k = 1(波长 2π),半径 a = ka ⇒ 圆周 = 2π·ka;
    · N = 1600 段(**固定**),leaf = 128 段(实际叶宽 123/124,见 JSON 的 leaf_sizes);
    · η = 2、ε = 1e-6(hmatrix 的可容许判据与 ACA 容差)。

于是**分块与 ka 无关**(可容许判据只吃几何),唯一在变的是每块的电气尺寸:
块角孔径 = 2π·(实际叶宽)/N ≈ 0.483 rad ⇒ k·L = 0.483·ka。
⇒ 这是控制变量的干净比较:同一个 123/124 宽的块,ka 越大,它跨越的波长越多。

============================================================================
要回答的两件事(台账 3.4 的验收)
============================================================================
① **秩随 ka 近似线性**:对 ka ≥ 10 的"振荡区"做线性拟合,要求 R² ≥ 0.95 且斜率 > 0;
   ka < 10 的低频平台单独报(不参与拟合,但必须报)。
   ⚠️ **同时拟合 sqrt 与幂律两个对照模型并给 AICc** —— 2026-11-29 复核证明:
   同一批点上 sqrt 明显更好(R²=0.993 vs 0.978),所以结论只能写"近似线性",
   **不能**写成"线性已确立"。另做**真留出**(只用 ka≤100 拟合、预测 150/200)检验外推。
② **退化阈值**:给定固定秩预算 r_max = 10(NN/固定秩路线的典型预算),
   **实测** max_rank=10 的构建,报:
   - 超预算块数 / 块级残差 / matvec 误差(这是"精度开始退化"的直接证据);
   - 中位秩跨过 r_max 的 ka(分位数口径,是**另一种**定义,分开写);
   - 块级 ε 失效与全局 matvec 失效的**实测夹逼区间**。
   ⚠️ 不再给 "r = n/4 ⇒ ka≈641" 这种远外推:复核证明它随模型/区间在 640–2900 之间飘,
   且 ka≈640 时 N=1600 已只有 2.5 段/波长,不可引用。

**分辨率对照**(复核要求):N=3200/leaf=256(同孔径)在 ka=100/200 上与 N=1600
逐位同分布 ⇒ 主表的秩不是离散化污染;并把 ka=400(N=3200,8 段/λ)作为**真样本外**点,
用来检验线性/幂律/sqrt 谁的外推更差。

============================================================================
运行
============================================================================
    python experiments/exp04_block_rank_vs_ka.py --quick     # 3 点冒烟(~1 min)
    python experiments/exp04_block_rank_vs_ka.py             # 完整(~9 min,含分辨率对照)
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cluster import build_cluster_tree                     # noqa: E402
from hmatrix import build_hmatrix, dense_provider          # noqa: E402
from mom import assemble_impedance, circle_geometry        # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

N_SEGMENTS = 1600
LEAF = 128
ETA = 2.0
EPS = 1e-6
EPS_SWEEP = (1e-4, 1e-6, 1e-8)
K = 1.0
KA_LIST = (2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 150.0, 200.0)
QUICK = (10.0, 100.0, 200.0)
FIT_MIN_KA = 10.0
HOLDOUT_MIN_KA = 150.0     # 只用 ka ≤ 100 拟合,150/200 是真留出
RANK_BUDGET = 10
RESOLUTION_N = 3200
RESOLUTION_LEAF = 256
RESOLUTION_KA = (100.0, 200.0, 400.0)
SESSION_TAG = time.strftime("%Y%m%d-%H%M%S")


def env_facts() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def partition_signature(h) -> str:
    """块的 (rows,cols,kind) 签名 —— 用来证明"分块与 ka 无关"。"""
    md = hashlib.sha1()
    for b in h.blocks:
        md.update(np.asarray(b.rows, dtype=np.int64).tobytes())
        md.update(np.asarray(b.cols, dtype=np.int64).tobytes())
        md.update(b.kind.encode())
    return md.hexdigest()[:16]


def rank_stats(ranks: list[int]) -> dict:
    return {
        "median_rank": float(np.median(ranks)) if ranks else 0.0,
        "mean_rank": float(np.mean(ranks)) if ranks else 0.0,
        "max_rank": int(max(ranks)) if ranks else 0,
        "p10_rank": float(np.percentile(ranks, 10)) if ranks else 0.0,
        "p90_rank": float(np.percentile(ranks, 90)) if ranks else 0.0,
    }


def run_one(ka: float, n: int = N_SEGMENTS, leaf: int = LEAF) -> dict:
    geom = circle_geometry(ka, n)
    t0 = time.perf_counter()
    z = assemble_impedance(K, geom)
    t_assemble = time.perf_counter() - t0
    tree = build_cluster_tree(geom, leaf_size=leaf)
    leaf_sizes = sorted(c.size for c in tree.leaves())
    leaf_med = float(np.median(leaf_sizes))
    aperture = 2.0 * np.pi * leaf_med / n

    t0 = time.perf_counter()
    h = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=EPS)
    t_build = time.perf_counter() - t0
    ranks = [r for (m, nn, r, res) in h.block_ranks()]
    st = h.storage()

    # ε 敏感性:同一 Z、同一分块,只换 ACA 容差
    eps_ranks = {}
    for eps in EPS_SWEEP:
        he = h if eps == EPS else build_hmatrix(tree, dense_provider(z), eta=ETA, eps=eps)
        eps_ranks[str(eps)] = float(np.median([r for (m, nn, r, res) in he.block_ranks()]))

    # 固定秩预算 r_max=10 的**实测**退化:限秩后超 ε 的块数/块残差/matvec 误差
    hc = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=EPS, max_rank=RANK_BUDGET)
    stc = hc.storage()
    rng = np.random.default_rng(20261129)
    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    err = float(np.linalg.norm(h.matvec(x) - z @ x) / np.linalg.norm(z @ x))
    err_cap = float(np.linalg.norm(hc.matvec(x) - z @ x) / np.linalg.norm(z @ x))

    # x 无关的逐列最坏(3.3 的口径);只在大 ka 上算,控制时间
    col_worst = float("nan")
    if ka >= 100.0:
        d = h.to_dense() - z
        col = np.linalg.norm(d, axis=0) / np.linalg.norm(z, axis=0)
        col_worst = float(col.max())
        del d

    dense_share = st["dense_entries"] / st["total_entries"]
    return {
        "ka": float(ka),
        "n_segments": int(n),
        "radius": float(ka),
        "leaf_sizes": leaf_sizes,
        "n_leaves": len(leaf_sizes),
        "block_aperture_rad": float(aperture),
        "kL_block": float(aperture * ka),
        **rank_stats(ranks),
        "ranks": [int(r) for r in ranks],
        "lowrank_blocks": st["lowrank_blocks"],
        "dense_blocks": st["dense_blocks"],
        "block_shapes": [list(s) for s in sorted({(m, nn) for (m, nn, r, res) in h.block_ranks()})],
        "partition_sig": partition_signature(h),
        "compression_vs_dense": st["compression_vs_dense"],
        "compression_bytes": st["compression_bytes"],
        "dense_entries_share": float(dense_share),
        "max_block_residual": st["max_block_residual"],
        "unconverged_blocks": st["unconverged_blocks"],
        "matvec_rel_err": err,
        "col_worst_rel_err": col_worst,
        "eps_sweep_median_rank": eps_ranks,
        "capped": {
            "max_rank": RANK_BUDGET,
            "over_budget_blocks": stc["unconverged_blocks"],
            "max_block_residual": stc["max_block_residual"],
            "matvec_rel_err": err_cap,
            "compression_vs_dense": stc["compression_vs_dense"],
        },
        "t_assemble_s": t_assemble,
        "t_build_s": t_build,
    }


# ---------------------------------------------------------------- 拟合/对照
def _ssr(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sum((y - pred) ** 2))


def fit_models(points: list[dict]) -> dict:
    """linear / power / sqrt 三个模型,同一残差空间(秩本身),并给 AICc。

    ⚠️ 复核指出:只报 linear vs power 是**假二选一**;sqrt 在同一批点上更好。
    """
    pts = [p for p in points if p["ka"] >= FIT_MIN_KA]
    ka = np.array([p["ka"] for p in pts])
    r = np.array([p["median_rank"] for p in pts])
    n = len(pts)

    c1, c0 = np.polyfit(ka, r, 1)
    lin_pred = c0 + c1 * ka

    s, b = np.polyfit(np.log(ka), np.log(r), 1)
    pow_pred = np.exp(b) * ka ** s

    # sqrt:r = a·sqrt(ka) + b(线性最小二乘)
    A = np.column_stack([np.sqrt(ka), np.ones_like(ka)])
    a_sq, b_sq = np.linalg.lstsq(A, r, rcond=None)[0]
    sq_pred = a_sq * np.sqrt(ka) + b_sq

    def r2(pred: np.ndarray) -> float:
        ss_tot = float(np.sum((r - r.mean()) ** 2))
        return 1.0 - _ssr(r, pred) / ss_tot if ss_tot > 0 else float("nan")

    def aicc(ssr: float) -> float:
        # k=2 参数;n 点。quick 模式(3 点)时 n-k-1=0,AICc 无定义 -> NaN(不崩)
        k = 2
        if n <= k + 1:
            return float("nan")
        return float(n * np.log(ssr / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1))

    return {
        "linear": {"slope": float(c1), "intercept": float(c0), "r2": r2(lin_pred),
                   "ssr": _ssr(r, lin_pred), "aicc": aicc(_ssr(r, lin_pred)),
                   "max_abs_resid": float(np.max(np.abs(r - lin_pred)))},
        "power": {"loglog_slope": float(s), "scale": float(np.exp(b)), "r2": r2(pow_pred),
                  "ssr": _ssr(r, pow_pred), "aicc": aicc(_ssr(r, pow_pred)),
                  "max_abs_resid": float(np.max(np.abs(r - pow_pred)))},
        "sqrt": {"a": float(a_sq), "b": float(b_sq), "r2": r2(sq_pred),
                 "ssr": _ssr(r, sq_pred), "aicc": aicc(_ssr(r, sq_pred)),
                 "max_abs_resid": float(np.max(np.abs(r - sq_pred)))},
        "points": n,
        "ka_range": [float(ka.min()), float(ka.max())],
    }


def holdout(points: list[dict]) -> dict:
    """真留出:只用 ka ≤ 100 拟合,预测 150/200 —— 复核指出原来的"预测检验"是内插。"""
    train = [p for p in points if p["ka"] <= 100.0]
    test = [p for p in points if p["ka"] >= HOLDOUT_MIN_KA]
    ka = np.array([p["ka"] for p in train])
    r = np.array([p["median_rank"] for p in train])
    c1, c0 = np.polyfit(ka, r, 1)
    s, b = np.polyfit(np.log(ka), np.log(r), 1)
    A = np.column_stack([np.sqrt(ka), np.ones_like(ka)])
    a_sq, b_sq = np.linalg.lstsq(A, r, rcond=None)[0]
    out = []
    for p in test:
        k = p["ka"]
        out.append({
            "ka": k, "measured": p["median_rank"],
            "linear": float(c0 + c1 * k),
            "power": float(np.exp(b) * k ** s),
            "sqrt": float(a_sq * np.sqrt(k) + b_sq),
        })
    return {"train_ka_max": 100.0, "test": out,
            "note": "训练只用 ka≤100;150/200 是真留出(不是内插)"}


def degradation(points: list[dict]) -> dict:
    """退化阈值:三种口径分开写,**全部用实测**,不给远外推。

    (a) 分位数口径:中位秩跨过 r_max=10 的相邻 ka;
    (b) 块级口径:max_rank=10 时首次出现 over_budget_blocks>0;
    (c) 全局口径:max_rank=10 时 matvec 误差首次 >1e-6。
    """
    pts = sorted(points, key=lambda p: p["ka"])

    def first_cross(key, thresh):
        for a, b in zip(pts, pts[1:]):
            if a[key] < thresh <= b[key]:
                t = (thresh - a[key]) / (b[key] - a[key])
                return {"ka_low": a["ka"], "val_low": a[key],
                        "ka_high": b["ka"], "val_high": b[key],
                        "interpolated_ka": a["ka"] + t * (b["ka"] - a["ka"])}
        return None

    block_fail = first_cross("over_budget_blocks", 1)
    global_fail = first_cross("matvec_err_cap", 1e-6)
    return {
        "rank_budget": RANK_BUDGET,
        "median_rank_crossing": first_cross("median_rank", RANK_BUDGET),
        "p90_rank_crossing": first_cross("p90_rank", RANK_BUDGET),
        "block_level_fail": block_fail,
        "global_matvec_fail": global_fail,
        "note": "三种口径分开引用;block_level_fail = max_rank=10 时首块超 ε,"
                "global_matvec_fail = matvec 误差首破 1e-6;不再给 r=n/4 的远外推"
                "(复核证明它随模型/区间在 640–2900 间飘,不可引用)",
    }


def flatten_for_analysis(points: list[dict]) -> list[dict]:
    """把 capped 里的字段提到顶层,方便 first_cross。"""
    out = []
    for p in points:
        q = dict(p)
        q["over_budget_blocks"] = p["capped"]["over_budget_blocks"]
        q["matvec_err_cap"] = p["capped"]["matvec_rel_err"]
        out.append(q)
    return out


def make_figure(points: list[dict], fit: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ka = np.array([p["ka"] for p in points])
    med = np.array([p["median_rank"] for p in points])
    mx = np.array([p["max_rank"] for p in points])
    cap_err = np.array([p["capped"]["matvec_rel_err"] for p in points])
    comp = np.array([p["compression_vs_dense"] for p in points])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    axes[0].plot(ka, med, "o-", label="median rank")
    axes[0].plot(ka, mx, "s--", alpha=0.6, label="max rank")
    xs = np.linspace(FIT_MIN_KA, ka.max(), 60)
    lin = fit["linear"]
    axes[0].plot(xs, lin["intercept"] + lin["slope"] * xs, "r:",
                 label=f"linear fit (R²={lin['r2']:.3f})")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("ka")
    axes[0].set_ylabel("block rank (ε=1e-6)")
    axes[0].set_title("rank vs electrical size")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)

    axes[1].plot(ka, 100 * np.array([p["capped"]["over_budget_blocks"] for p in points])
                 / np.array([p["lowrank_blocks"] for p in points]), "o-", color="tab:red")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("ka")
    axes[1].set_ylabel("fraction of blocks over ε (%)")
    axes[1].set_title(f"fixed rank budget r={RANK_BUDGET}: blocks violating ε")
    axes[1].grid(alpha=0.3, which="both")

    axes[2].semilogy(ka, cap_err, "o-", label=f"matvec err (max_rank={RANK_BUDGET})")
    axes[2].axhline(1e-6, color="k", ls=":", label="ε = 1e-6")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("ka")
    axes[2].set_ylabel("relative matvec error")
    axes[2].set_title("degradation of fixed-rank acceleration")
    axes[2].grid(alpha=0.3, which="both")
    axes[2].legend(fontsize=8)
    fig.suptitle(f"E5: N={N_SEGMENTS}, leaf={LEAF}, η={ETA:g}, fixed-rank budget {RANK_BUDGET}")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    ka_list = QUICK if quick else KA_LIST
    print("=" * 80)
    print(f"E5 / exp04:块秩 vs ka  (N={N_SEGMENTS}, leaf={LEAF}, η={ETA:g}, ε={EPS:g})")
    print("=" * 80)
    points = []
    for ka in ka_list:
        p = run_one(ka)
        points.append(p)
        print(f"  ka={ka:6.1f}  kL={p['kL_block']:6.2f}  rank med/max={p['median_rank']:4.1f}/{p['max_rank']:2d}"
              f"  comp={p['compression_vs_dense']:.3f}  err={p['matvec_rel_err']:.1e}"
              f"  cap:over={p['capped']['over_budget_blocks']:2d}/{p['lowrank_blocks']}"
              f" err={p['capped']['matvec_rel_err']:.1e}")

    res_control = []
    if not quick:
        print("\n  -- 分辨率对照(N=3200, leaf=256, 同孔径) --")
        for ka in RESOLUTION_KA:
            p = run_one(ka, n=RESOLUTION_N, leaf=RESOLUTION_LEAF)
            res_control.append(p)
            print(f"  ka={ka:6.1f}  n={p['n_segments']}  rank med/max={p['median_rank']:4.1f}/{p['max_rank']:2d}"
                  f"  kL={p['kL_block']:6.2f}  err={p['matvec_rel_err']:.1e}")

    fit = fit_models(points)
    hold = holdout(points)
    deg = degradation(flatten_for_analysis(points))
    plateau = [p["median_rank"] for p in points if p["ka"] < FIT_MIN_KA]
    sigs = {p["partition_sig"] for p in points}
    print(f"\n  分块签名({len(sigs)} 个不同):{sorted(sigs)[:3]}{'...' if len(sigs) > 3 else ''}"
          f"  ⇒ {'分块与 ka 无关' if len(sigs) == 1 else '⚠️ 分块随 ka 变了'}")
    print(f"  三模型(ka≥{FIT_MIN_KA:g}):linear R²={fit['linear']['r2']:.4f} AICc={fit['linear']['aicc']:.1f}"
          f" | power R²={fit['power']['r2']:.4f} AICc={fit['power']['aicc']:.1f}"
          f" | sqrt R²={fit['sqrt']['r2']:.4f} AICc={fit['sqrt']['aicc']:.1f}")
    print(f"  真留出(训练 ka≤100):" + "  ".join(
        f"ka={t['ka']:.0f} 实测 {t['measured']:.1f} / lin {t['linear']:.2f} pow {t['power']:.2f} sqrt {t['sqrt']:.2f}"
        for t in hold["test"]))
    print(f"  低频平台(ka<{FIT_MIN_KA:g}):median rank = {plateau}")
    d = deg
    print(f"  退化(实测):中位秩跨 {RANK_BUDGET} 在 {d['median_rank_crossing']}")
    print(f"               块级超 ε 首现: {d['block_level_fail']}")
    print(f"               全局 matvec 首破 1e-6: {d['global_matvec_fail']}")

    payload = {
        "meta": {
            "k": K, "n_segments": N_SEGMENTS, "leaf": LEAF, "eta": ETA, "eps": EPS,
            "eps_sweep": list(EPS_SWEEP), "ka_list": list(ka_list),
            "fit_min_ka": FIT_MIN_KA, "rank_budget": RANK_BUDGET,
            "resolution_control": {"n": RESOLUTION_N, "leaf": RESOLUTION_LEAF,
                                   "ka": list(RESOLUTION_KA)},
            "session_tag": SESSION_TAG, "env": env_facts(),
            "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": "分块与 ka 无关(partition_sig 全同);块角孔径用**实际叶宽**算,约 0.483 rad;"
                    "秩 = 低秩块中位秩;线性/幂律/sqrt 三模型对照;退化用 max_rank=10 实测",
        },
        "points": points,
        "fit": fit,
        "holdout": hold,
        "plateau": {"ka_lt": FIT_MIN_KA, "median_ranks": plateau},
        "degradation": deg,
        "resolution_control": res_control,
        "partition": {"signatures": sorted(sigs), "same_across_ka": len(sigs) == 1},
    }
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    tag = "quick" if quick else "full"
    out_json = RESULTS / f"exp04_block_rank_vs_ka_{tag}.json"
    out_png = FIGURES / f"exp04_block_rank_vs_ka_{tag}.png"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(points, fit, out_png)
    print(f"\n  已写入 {out_json.relative_to(ROOT)}\n  已写入 {out_png.relative_to(ROOT)}")
    return 0


def run() -> None:
    """``run_all.py`` 的入口:无参数、跑完整配置;失败要抛出(不能静默 SKIP)。"""
    rc = main([])
    if rc != 0:
        raise RuntimeError(f"exp04 失败,exit={rc}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
