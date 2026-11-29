# -*- coding: utf-8 -*-
"""4.2 特征工程：特征与 **SVD 数值秩**的相关性分析（exp06）。

============================================================================
验收（台账 4.2）
============================================================================
「给出特征与数值秩的相关性分析」——口径：秩 = **SVD 数值秩**（D3/D37），
不是连续算子的"真实秩"。

本实验给七样东西：
  ① 每个特征与标签的 Pearson / Spearman（全部行 + 仅独立块）；
  ② 特征共线性（|r|>0.99 的对子）；
  ③ 秩 vs 电尺寸 kL 的分箱中位数；
  ④ 组间方差占比 R²（只靠"哪块几何/哪个 ka"能解释多少）；
  ⑤ **特征等价类**统计：圆对称 ⇒ 同一特征向量重复出现（本次实测 20,504 独立块
     只有 2,432 个不同特征向量，单类最多 100 个副本）。切分必须按类，否则 1-NN
     能"背原题"（4.2 实测：按 group 切分时 test 有大量同特征副本 ⇒ 99.8% 精确）；
  ⑥ 两种切分的对照 + 朴素基线（1-NN、线性）；
  ⑦ 切分自检：类切分无泄漏；按行随机切分时 test 的"同组/同类"比例。

运行：
    python experiments/exp06_features.py
输出：
    results/exp06_features.json
    figures/exp06_features.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import (assert_no_group_leak, build_matrix, class_id,  # noqa: E402
                      group_variance_ratio, load_dataset, pearson_spearman,
                      split_by_key)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = RESULTS / "exp05_labels_full.npz"
N_BINS = 10
SPLIT = (0.7, 0.15, 0.15)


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
    return {"dropped_zero_variance": [n for n, k in zip(names, keep) if not k],
            "pairs_abs_gt_thresh": pairs, "thresh": thresh}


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
    tree = cKDTree((X_tr - mu) / sd)
    _, idx = tree.query((X_te - mu) / sd, k=1)
    d = y_tr[idx] - y_te
    return {"mae": float(np.mean(np.abs(d))), "exact": float(np.mean(d == 0)),
            "within1": float(np.mean(np.abs(d) <= 1)),
            "over": float(np.mean(d > 0)), "under": float(np.mean(d < 0))}


def linear_kL(X_tr, y_tr, X_te, y_te, jk: int) -> dict:
    A = np.column_stack([X_tr[:, jk], np.ones(len(X_tr))])
    coef = np.linalg.lstsq(A, y_tr.astype(float), rcond=None)[0]
    pred = np.column_stack([X_te[:, jk], np.ones(len(X_te))]) @ coef
    ss_res = float(np.sum((y_te - pred) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
    return {"a": float(coef[0]), "b": float(coef[1]),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "mae": float(np.mean(np.abs(pred - y_te)))}


def main() -> int:
    if not DATA.exists():
        print(f"缺少 {DATA}；先跑 experiments/exp05_label_dataset.py")
        return 1
    d = load_dataset(DATA)
    feats, names = d["features"], d["names"]
    y, gid, indep = d["svd_rank"], d["group_id"], d["independent"]
    print("=" * 80)
    print(f"4.2 特征分析：{len(y)} 行 / 独立块 {int(indep.sum())} / 组 {len(np.unique(gid))}")
    print("=" * 80)

    # ① 相关性
    corr_all = {n: pearson_spearman(feats[:, j], y) for j, n in enumerate(names)}
    corr_ind = {n: pearson_spearman(feats[indep, j], y[indep]) for j, n in enumerate(names)}
    ranked = sorted(corr_all.items(), key=lambda kv: -abs(kv[1]["spearman"]))
    print("\n  [①] 与 SVD 秩的 Spearman（全部行，Top 8）：")
    for n, c in ranked[:8]:
        print(f"      {n:<22s} ρ={c['spearman']:+.3f}  (Pearson {c['pearson']:+.3f})")

    # ② 共线性
    coll = collinearity(feats, names)
    print(f"\n  [②] 共线 |r|>{coll['thresh']} 的对子：{len(coll['pairs_abs_gt_thresh'])} 对")
    for p in coll["pairs_abs_gt_thresh"][:5]:
        print(f"      {p['a']} ↔ {p['b']}: {p['pearson']:+.3f}")

    # ③ 秩 vs kL
    kl = feats[:, names.index("kL_geo")]
    bins = binned_rank(kl, y)
    print("\n  [③] 秩 vs kL_geo（分箱中位数）：")
    for b in bins[:: max(1, len(bins) // 5)]:
        print(f"      kL∈[{b['lo']:.2f},{b['hi']:.2f})  n={b['n']:5d}  中位秩 {b['median_rank']:.1f}")

    # ④ 组间方差占比（几种分组口径）
    r2 = {
        "group_id": group_variance_ratio(y, gid),
        "leaf_size": group_variance_ratio(y, feats[:, names.index("leaf_size")].astype(np.int64)),
        "ka": group_variance_ratio(y, feats[:, names.index("ka")].astype(np.int64)),
        "n_segments": group_variance_ratio(y, feats[:, names.index("n_segments")].astype(np.int64)),
    }
    print("\n  [④] 组间方差占比 R²：")
    for k, v in r2.items():
        print(f"      {k:<16s} {v:.4f}")

    # ⑤ 特征等价类
    cls = class_id(feats)
    uniq, counts = np.unique(cls, return_counts=True)
    dup_classes = int((counts > 1).sum())
    print(f"\n  [⑤] 特征等价类：{len(uniq)} 个类 / {len(y)} 行；"
          f"有副本的类 {dup_classes} 个，最大类 {int(counts.max())} 行")
    # 一个类内部标签是否恒定（同一特征向量必须同标签，否则特征是病态的）
    bad = 0
    for c in uniq:
        yy = y[cls == c]
        if yy.min() != yy.max():
            bad += 1
    print(f"      类内标签不恒定的类：{bad} 个（应为 0）")

    # ⑥ 两种切分 + 基线
    X, _ = build_matrix(d, log_scale=True)
    jk = names.index("kL_geo")
    trg, vag, teg = split_by_key(gid, fractions=SPLIT, seed=0)
    assert_no_group_leak(trg, vag, teg, gid)
    trc, vac, tec = split_by_key(cls, fractions=SPLIT, seed=0)
    assert_no_group_leak(trc, vac, tec, cls)

    # group 切分下 test 里有多少行的"同类副本"在 train
    train_cls = set(int(c) for c in np.unique(cls[trg]))
    dup_in_train = float(np.mean([int(c) in train_cls for c in cls[teg]]))
    train_g = set(int(g) for g in np.unique(gid[trg]))
    row_perm = np.random.default_rng(0).permutation(len(y))
    te_row = row_perm[int(0.85 * len(y)):]
    row_leak = float(np.mean([int(g) in train_g for g in gid[te_row]]))

    knn_group = knn1(X[trg], y[trg], X[teg], y[teg])
    knn_cls = knn1(X[trc], y[trc], X[tec], y[tec])
    lin_cls = linear_kL(X[trc], y[trc], X[tec], y[tec], jk)
    print(f"\n  [⑥] 切分对照：")
    print(f"      按 group_id：train/val/test = {len(trg)}/{len(vag)}/{len(teg)} 行；"
          f"test 中 '同类副本已在 train' 的比例 = {dup_in_train:.1%}")
    print(f"      按特征类  ：train/val/test = {len(trc)}/{len(vac)}/{len(tec)} 行")
    print(f"      1-NN（group 切分）：精确 {knn_group['exact']:.1%}、MAE {knn_group['mae']:.3f}"
          f"（≈背原题）")
    print(f"      1-NN（类切分  ）：精确 {knn_cls['exact']:.1%}、MAE {knn_cls['mae']:.3f}、"
          f"±1 {knn_cls['within1']:.1%}、高估 {knn_cls['over']:.1%} / 低估 {knn_cls['under']:.1%}")
    print(f"      线性 rank≈{lin_cls['a']:.3f}+{lin_cls['b']:.3f}·log1p(kL)（类切分）："
          f"test R²={lin_cls['r2']:.3f}、MAE {lin_cls['mae']:.3f}")
    print(f"      对照：按行随机切分时，test 中 {row_leak:.1%} 的行的 group 已在 train")

    payload = {
        "meta": {"data": DATA.name, "rows": int(len(y)),
                 "independent_rows": int(indep.sum()),
                 "groups": int(len(np.unique(gid))), "classes": int(len(uniq)),
                 "max_class_size": int(counts.max()), "n_bins": N_BINS,
                 "note": "秩 = SVD 数值秩 @ ε=1e-6（D3/D37）；"
                         "切分单位 = 特征等价类（圆对称副本合并）",
                 "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "correlation_all": corr_all,
        "correlation_independent": corr_ind,
        "collinearity": coll,
        "rank_vs_kL_bins": bins,
        "r2_group": r2,
        "classes": {"n_classes": int(len(uniq)), "with_duplicates": dup_classes,
                    "max_size": int(counts.max()),
                    "label_constant_within_class": bad == 0},
        "split": {
            "group": {"sizes": [len(trg), len(vag), len(teg)],
                      "test_dup_class_in_train": dup_in_train},
            "class": {"sizes": [len(trc), len(vac), len(tec)]},
            "row_random_test_group_in_train": row_leak,
        },
        "baselines": {"knn1_group_split": knn_group, "knn1_class_split": knn_cls,
                      "linear_kL_class_split": lin_cls},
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
