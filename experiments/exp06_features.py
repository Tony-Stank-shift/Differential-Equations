# -*- coding: utf-8 -*-
"""4.2 特征工程：特征与 **SVD 数值秩**的相关性分析（exp06，复核后重做）。

============================================================================
口径（复核 H1–H3 / M1–M7 之后）
============================================================================
- 秩 = **SVD 数值秩** @ ε=1e-6（D3/D37），不是连续算子的"真实秩"。
- **切分单位 = group ∪ class 的连通分量**：
  · `group_id` 只保证"同一块几何"不跨份，但圆对称使同特征副本仍在两边
    （按 group 切分时 test 99.2% 的行有同类副本）；
  · `class_id` 是**方向规范化**后的特征向量（A 与 Aᵀ 必须同类——复核 H1：
    不做规范化时 12.06% 的 test 行其转置孪生在 train）；
  · 只按 class 切又会让 100% 的 test 行有"同 group 的其它 ka"副本
    （频率插值，不是新几何）；
  ⇒ 最终用并查集把两把 key 合成 **246 个连通分量**，分量切分下 group/class 重叠都是 0。
- 统计全部行与独立块分开报；p 值在 41k 行上无意义（不报）。

本实验给：
  ① 每个特征与标签的 Pearson / Spearman（全部行 + 独立块）；
  ② 共线性：|r|>0.99 对子、条件数、有效秩、VIF、代数恒等式；
  ③ 秩 vs kL 分箱中位数；
  ④ R²_group / R²_class / R²_分量（并声明是 in-sample 描述）；
  ⑤ 类/分量统计（含双口径：41,008 行 vs 20,504 独立块）；
  ⑥ 三种切分的泄漏指标 + 1-NN（5 seeds）+ 线性基线（raw 与 log1p 两行）；
  ⑦ 偏相关与分层相关（全局 ρ 会掩盖异质性）。

运行：python experiments/exp06_features.py
输出：results/exp06_features.json、figures/exp06_features.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import (build_matrix, class_id, component_id, group_variance_ratio,  # noqa: E402
                      load_dataset, pearson_spearman, split_by_key)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = RESULTS / "exp05_labels_full.npz"
N_BINS = 10
SPLIT = (0.7, 0.15, 0.15)
SEEDS = (0, 1, 2, 3, 4)


def collinearity(feats: np.ndarray, names: list[str], thresh: float = 0.99) -> dict:
    std = feats.std(axis=0)
    keep = std > 0
    c = np.corrcoef(feats[:, keep], rowvar=False)
    kept = [n for n, k in zip(names, keep) if k]
    pairs = []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if abs(c[i, j]) > thresh:
                pairs.append({"a": kept[i], "b": kept[j], "pearson": float(c[i, j])})
    pairs.sort(key=lambda p: -abs(p["pearson"]))
    ev = np.linalg.eigvalsh(c)
    cond = float(ev.max() / ev.min()) if ev.min() > 0 else float("inf")
    eff_rank = float(ev.sum() ** 2 / np.sum(ev**2))
    # VIF（对角逆相关矩阵）
    vif = {}
    try:
        inv = np.linalg.inv(c)
        vif = {n: float(inv[i, i]) for i, n in enumerate(kept)}
        vif_max = max(vif.values())
    except np.linalg.LinAlgError:
        vif_max = float("inf")
    j = {n: i for i, n in enumerate(names)}
    identities = {}
    if {"kL_row", "kL_col", "m", "n"} <= set(names):
        identities["kL_row/kL_col == m/n"] = float(np.max(np.abs(
            feats[:, j["kL_row"]] / feats[:, j["kL_col"]] - feats[:, j["m"]] / feats[:, j["n"]])))
    if {"kL_geo", "kL_row", "kL_col"} <= set(names):
        identities["kL_geo² == kL_row·kL_col"] = float(np.max(np.abs(
            feats[:, j["kL_geo"]] ** 2 - feats[:, j["kL_row"]] * feats[:, j["kL_col"]])))
    return {"dropped_zero_variance": [n for n, k in zip(names, keep) if not k],
            "pairs_abs_gt_thresh": pairs, "thresh": thresh,
            "condition_number": cond, "effective_rank_participation": eff_rank,
            "vif_max": float(vif_max), "vif": vif, "identities_max_abs_dev": identities}


def binned_rank(x: np.ndarray, y: np.ndarray, n_bins: int = N_BINS) -> list[dict]:
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    qs[-1] += 1e-12
    out = []
    for i in range(n_bins):
        m = (x >= qs[i]) & (x < qs[i + 1])
        if not np.any(m):
            continue
        out.append({"lo": float(qs[i]), "hi": float(qs[i + 1]), "n": int(m.sum()),
                    "median_rank": float(np.median(y[m])),
                    "mean_rank": float(np.mean(y[m])),
                    "p10": float(np.percentile(y[m], 10)),
                    "p90": float(np.percentile(y[m], 90))})
    return out


def knn1(X_tr, y_tr, X_te, y_te) -> dict:
    from scipy.spatial import cKDTree

    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    _, idx = cKDTree((X_tr - mu) / sd).query((X_te - mu) / sd, k=1)
    d = y_tr[idx] - y_te
    return {"mae": float(np.mean(np.abs(d))), "exact": float(np.mean(d == 0)),
            "within1": float(np.mean(np.abs(d) <= 1)),
            "over": float(np.mean(d > 0)), "under": float(np.mean(d < 0))}


def knn_seeds(X, y, key, seeds=SEEDS) -> dict:
    rows = []
    for s in seeds:
        tr, _, te = split_by_key(key, seed=s)
        rows.append(knn1(X[tr], y[tr], X[te], y[te]))
    ex = [r["exact"] for r in rows]
    mae = [r["mae"] for r in rows]
    return {"seeds": list(seeds), "exact_mean": float(np.mean(ex)),
            "exact_min": float(np.min(ex)), "exact_max": float(np.max(ex)),
            "mae_mean": float(np.mean(mae)), "per_seed": rows}


def linear(x_tr, y_tr, x_te, y_te) -> dict:
    A = np.column_stack([x_tr, np.ones(len(x_tr))])
    c = np.linalg.lstsq(A, y_tr.astype(float), rcond=None)[0]
    p = np.column_stack([x_te, np.ones(len(x_te))]) @ c
    ss_res = float(np.sum((y_te - p) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
    return {"a": float(c[0]), "b": float(c[1]),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "mae": float(np.mean(np.abs(p - y_te)))}


def overlap(key: np.ndarray, train: np.ndarray, test: np.ndarray) -> float:
    s = set(int(v) for v in np.unique(key[train]))
    return float(np.mean([int(v) in s for v in key[test]]))


def main() -> int:
    if not DATA.exists():
        print(f"缺少 {DATA}；先跑 experiments/exp05_label_dataset.py")
        return 1
    d = load_dataset(DATA)
    feats, names = d["features"], d["names"]
    y, gid, indep = d["svd_rank"], d["group_id"], d["independent"]
    jk = names.index("kL_geo")
    print("=" * 84)
    print(f"4.2 特征分析：{len(y)} 行 / 独立块 {int(indep.sum())} / 组 {len(np.unique(gid))}")
    print("=" * 84)

    cls = class_id(feats, names=names)
    comp = component_id(gid, cls)

    # ① 相关性
    corr_all = {n: pearson_spearman(feats[:, j], y) for j, n in enumerate(names)}
    corr_ind = {n: pearson_spearman(feats[indep, j], y[indep]) for j, n in enumerate(names)}
    ranked = sorted(corr_all.items(), key=lambda kv: -abs(kv[1]["spearman"]))
    print("\n  [①] 与 SVD 秩的 Spearman（全部行，Top 8）：")
    for n, c in ranked[:8]:
        print(f"      {n:<22s} ρ={c['spearman']:+.3f}  (Pearson {c['pearson']:+.3f})")

    # ② 共线性
    coll = collinearity(feats, names)
    print(f"\n  [②] 共线 |r|>0.99：{len(coll['pairs_abs_gt_thresh'])} 对；"
          f"条件数 {coll['condition_number']:.1e}、有效秩 {coll['effective_rank_participation']:.2f}、"
          f"VIF_max {coll['vif_max']:.1e}")
    for p in coll["pairs_abs_gt_thresh"][:4]:
        print(f"      {p['a']} ↔ {p['b']}: {p['pearson']:+.3f}")
    for k, v in coll["identities_max_abs_dev"].items():
        print(f"      恒等式 {k} 最大偏差 {v:.1e}")

    # ③ 分箱
    bins = binned_rank(feats[:, jk], y)
    print("\n  [③] 秩 vs kL_geo（分箱中位数）：")
    for b in bins[:: max(1, len(bins) // 5)]:
        print(f"      kL∈[{b['lo']:.2f},{b['hi']:.2f})  n={b['n']:5d}  中位秩 {b['median_rank']:.1f}")

    # ④ R²（in-sample 描述）
    r2 = {
        "group_id": group_variance_ratio(y, gid),
        "class_id": group_variance_ratio(y, cls),
        "component": group_variance_ratio(y, comp),
        "leaf_size": group_variance_ratio(y, feats[:, names.index("leaf_size")].astype(np.int64)),
        "ka": group_variance_ratio(y, feats[:, names.index("ka")].astype(np.int64)),
        "n_segments": group_variance_ratio(y, feats[:, names.index("n_segments")].astype(np.int64)),
    }
    print("\n  [④] 组间方差占比 R²（in-sample）：")
    for k, v in r2.items():
        print(f"      {k:<14s} {v:.4f}")

    # ⑤ 类/分量统计（双口径）
    n_cls_all = int(len(np.unique(cls)))
    n_cls_ind = int(len(np.unique(cls[indep])))
    cnt_all = np.unique(cls, return_counts=True)[1]
    cnt_ind = np.unique(cls[indep], return_counts=True)[1]
    n_comp = int(len(np.unique(comp)))
    print(f"\n  [⑤] 特征类：全部行 **{n_cls_all}** 类（max {cnt_all.max()} 行）；"
          f"独立块 **{n_cls_ind}** 类（max {cnt_ind.max()} 块）；连通分量 **{n_comp}** 个")

    # ⑥ 切分对照 + 基线
    X, _ = build_matrix(d, log_scale=True)
    splits = {name: split_by_key(key, seed=0) for name, key in
              (("group", gid), ("class", cls), ("component", comp))}
    leak = {name: {"class_overlap": overlap(cls, tr, te), "group_overlap": overlap(gid, tr, te)}
            for name, (tr, va, te) in splits.items()}
    print("\n  [⑥] 切分泄漏（test 中与 train 共享同类的行比例 / 同组的行比例）：")
    for name, v in leak.items():
        print(f"      {name:<9s} class {v['class_overlap']:.1%}  group {v['group_overlap']:.1%}")
    knn_group = knn_seeds(X, y, gid)
    knn_cls = knn_seeds(X, y, cls)
    knn_comp = knn_seeds(X, y, comp)
    trc, _, tec = splits["component"]
    lin_raw = linear(feats[trc, jk], y[trc], feats[tec, jk], y[tec])
    lin_log = linear(X[trc, jk], y[trc], X[tec, jk], y[tec])
    print(f"      1-NN group：exact {knn_group['exact_mean']:.1%}"
          f"（{knn_group['exact_min']:.1%}–{knn_group['exact_max']:.1%}，5 seeds）")
    print(f"      1-NN class：exact {knn_cls['exact_mean']:.1%}"
          f"（{knn_cls['exact_min']:.1%}–{knn_cls['exact_max']:.1%}）")
    print(f"      1-NN 分量：exact {knn_comp['exact_mean']:.1%}"
          f"（{knn_comp['exact_min']:.1%}–{knn_comp['exact_max']:.1%}）、"
          f"MAE {knn_comp['mae_mean']:.3f}")
    print(f"      线性 raw kL：R²={lin_raw['r2']:.3f}、MAE {lin_raw['mae']:.3f}；"
          f"log1p：R²={lin_log['r2']:.3f}、MAE {lin_log['mae']:.3f}")

    # ⑦ 偏相关 / 分层 / 多元
    from scipy.stats import spearmanr

    def resid(a, b):
        A = np.column_stack([b, np.ones_like(b)])
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]

    global_rho = float(spearmanr(feats[:, jk], y).statistic)
    controls = [names.index(c) for c in ("ka", "n_segments", "leaf_size")]
    partial = float(spearmanr(resid(feats[:, jk], feats[:, names.index("ka")]),
                              resid(y.astype(float), feats[:, names.index("ka")])).statistic)
    ctrl = feats[:, controls]
    partial_multi = float(spearmanr(resid(feats[:, jk], ctrl),
                                    resid(y.astype(float), ctrl)).statistic)
    strat = []
    for n in (400, 800, 1600):
        for leaf in (8, 16, 32):
            m = (feats[:, names.index("n_segments")] == n) & (feats[:, names.index("leaf_size")] == leaf)
            if m.sum() > 10:
                strat.append({"n_segments": n, "leaf": leaf, "n": int(m.sum()),
                              "spearman": float(spearmanr(feats[m, jk], y[m]).statistic)})
    A = np.column_stack([X[trc], np.ones(len(trc))])
    c = np.linalg.lstsq(A, y[trc].astype(float), rcond=None)[0]
    pred = np.column_stack([X[tec], np.ones(len(tec))]) @ c
    ols = {"test_r2": float(1 - np.sum((y[tec] - pred) ** 2) / np.sum((y[tec] - y[tec].mean()) ** 2)),
           "test_mae": float(np.mean(np.abs(pred - y[tec])))}
    print(f"\n  [⑦] 偏 Spearman(kL|ka)={partial:.3f}（全局 {global_rho:.3f}）；"
          f"控制 (ka,n,leaf) 后 {partial_multi:.3f}")
    print(f"      分层 ρ：{min(s['spearman'] for s in strat):.3f}–{max(s['spearman'] for s in strat):.3f}")
    print(f"      15 特征 OLS（分量切分）：test R²={ols['test_r2']:.3f}、MAE {ols['test_mae']:.3f}")

    payload = {
        "meta": {"data": DATA.name, "rows": int(len(y)),
                 "independent_rows": int(indep.sum()),
                 "groups": int(len(np.unique(gid))),
                 "classes_all_rows": n_cls_all, "classes_independent": n_cls_ind,
                 "class_max_size_all_rows": int(cnt_all.max()),
                 "class_max_size_independent": int(cnt_ind.max()),
                 "components": n_comp, "n_bins": N_BINS,
                 "note": "秩 = SVD 数值秩 @ ε=1e-6（D3/D37）；切分单位 = group ∪ class 的连通分量；"
                         "p 值不报（41k 行非独立）",
                 "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "correlation_all": corr_all,
        "correlation_independent": corr_ind,
        "collinearity": coll,
        "rank_vs_kL_bins": bins,
        "r2": r2,
        "split_leakage": leak,
        "baselines": {"knn_group": knn_group, "knn_class": knn_cls, "knn_component": knn_comp,
                      "linear_raw_kL": lin_raw, "linear_log1p_kL": lin_log, "ols_all_features": ols},
        "correlation_controls": {"global_spearman": global_rho,
                                 "partial_spearman_given_ka": partial,
                                 "partial_spearman_given_ka_n_leaf": partial_multi,
                                 "stratified": strat},
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp06_features.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(corr_all, bins)
    print("\n  已写入 results/exp06_features.json / figures/exp06_features.png")
    return 0


def make_figure(corr: dict, bins: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    order = sorted(corr.items(), key=lambda kv: kv[1]["spearman"])
    axes[0].barh([k for k, _ in order], [v["spearman"] for _, v in order],
                 color=[("tab:blue" if v["spearman"] > 0 else "tab:red") for _, v in order])
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_xlabel("Spearman ρ with SVD rank")
    axes[0].set_title("feature vs label (all rows)")
    axes[0].grid(alpha=0.3, axis="x")
    x = [0.5 * (b["lo"] + b["hi"]) for b in bins]
    axes[1].fill_between(x, [b["p10"] for b in bins], [b["p90"] for b in bins],
                         alpha=0.2, color="tab:orange", label="p10–p90")
    axes[1].plot(x, [b["median_rank"] for b in bins], "o-", color="tab:orange",
                 label="median rank")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("kL_geo (electrical block size)")
    axes[1].set_ylabel("SVD rank")
    axes[1].set_title("rank vs electrical size (binned)")
    axes[1].grid(alpha=0.3, which="both")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "exp06_features.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
