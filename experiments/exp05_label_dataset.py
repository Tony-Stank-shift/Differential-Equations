# -*- coding: utf-8 -*-
"""4.1 数据集生成器：H 矩阵块的特征 + **SVD 数值秩**标签（exp05）。

============================================================================
口径（先写死，再跑）
============================================================================
- **标签 = SVD 数值秩**（D3）：给定相对阈值 ε，`rank = #{σ_i : σ_i/σ_1 > ε}`。
  ACA 秩**不是**标签，只作对照（ACA 的秩依赖主元策略，同一块可能差 0–2，见 D3）。
- **样本 = 可容许块**（H 矩阵里被低秩近似的块）。近场稠密块不进数据集 ——
  NN 要预测的是"远场块该用几秩"，不是"这块是不是近场"（那是几何判据的活）。
- **特征不得含标签信息**：只允许几何/尺寸量（ka、块段数、电尺寸、簇中心距、半径、
  最小距离、角位置）。**不许**用奇异值、ACA 残差、甚至块内元素范数当特征 ——
  那些是标签的"后门"。
- **可复现**：同一配置两次生成，`labels` 的 sha1 必须相同（`--verify` 复跑前 N 条比对）。

============================================================================
设计
============================================================================
扫三组几何参数：

    n_segments ∈ {400, 800, 1600}
    leaf       ∈ {16, 32}
    ka         ∈ {2, 5, 10, 20, 50, 100}

每个 (n, leaf, ka)：装配 Z → 建树 → 用 hmatrix 分块（η=2、ε=1e-6）→ 对每个低秩块：
  · 特征：块形状 (m,n)、kL=2π·ka·m/n（块弧长）、中心距、两簇均值心半径、最小点距、ka 等；
  · 标签：SVD 数值秩 @ ε；
  · 对照：ACA 秩、ACA 残差。

输出：
    results/exp05_labels.npz         # 训练用数组（features / svd_rank / aca_rank / meta）
    results/exp05_labels.csv         # 人看的前 5000 行（防 70k 行 CSV 打不开）
    results/exp05_labels_summary.json # 计数、SVD vs ACA 一致性、可复现哈希

运行：
    python experiments/exp05_label_dataset.py --quick   # 6 组配置冒烟
    python experiments/exp05_label_dataset.py           # 完整（~5 min）
    python experiments/exp05_label_dataset.py --verify  # 复跑并比对标签哈希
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
K = 1.0
ETA = 2.0
EPS = 1e-6
N_LIST = (400, 800, 1600)
LEAF_LIST = (16, 32)
KA_LIST = (2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0)
QUICK = ((400, 16, 10.0), (400, 32, 50.0), (800, 16, 2.0),
         (800, 32, 20.0), (1600, 16, 10.0), (1600, 32, 100.0))

FEATURES = ["ka", "n_segments", "leaf_size", "m", "n", "kL", "dist_center",
            "r_rows", "r_cols", "dist_min", "angle_center"]


def svd_numerical_rank(a: np.ndarray, tol: float) -> int:
    """SVD 数值秩：σ_i/σ_1 > tol 的个数。空块/零块返回 0。"""
    s = np.linalg.svd(np.asarray(a), compute_uv=False)
    if s.size == 0 or s[0] <= 0:
        return 0
    return int(np.sum(s / s[0] > tol))


def block_features(geom: dict, ka: float, n_seg: int, leaf: int,
                   rows: np.ndarray, cols: np.ndarray) -> dict:
    """几何特征（不含任何标签后门）。"""
    pts = geom["mid"]
    a = pts[rows]
    b = pts[cols]
    ca = a.mean(axis=0)
    cb = b.mean(axis=0)
    dc = float(np.linalg.norm(ca - cb))
    ra = float(np.max(np.linalg.norm(a - ca, axis=1))) if len(a) else 0.0
    rb = float(np.max(np.linalg.norm(b - cb, axis=1))) if len(b) else 0.0
    dm = float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))
    # 角位置：两簇中心相对圆心的极角差（0..π）
    ang_a = float(np.arctan2(ca[1], ca[0]))
    ang_b = float(np.arctan2(cb[1], cb[0]))
    d_ang = abs(ang_a - ang_b)
    d_ang = min(d_ang, 2 * np.pi - d_ang)
    m = rows.size
    return {
        "ka": float(ka),
        "n_segments": int(n_seg),
        "leaf_size": int(leaf),
        "m": int(m),
        "n": int(cols.size),
        "kL": float(2.0 * np.pi * ka * m / n_seg),
        "dist_center": dc,
        "r_rows": ra,
        "r_cols": rb,
        "dist_min": dm,
        "angle_center": float(d_ang),
    }


def run_case(n_seg: int, leaf: int, ka: float) -> dict:
    geom = circle_geometry(ka, n_seg)
    z = assemble_impedance(K, geom)
    tree = build_cluster_tree(geom, leaf_size=leaf)
    h = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=EPS)
    feats: list[dict] = []
    svd: list[int] = []
    aca: list[int] = []
    for b in h.blocks:
        if b.kind != "lowrank":
            continue
        blk = z[np.ix_(b.rows, b.cols)]
        feats.append(block_features(geom, ka, n_seg, leaf, b.rows, b.cols))
        svd.append(svd_numerical_rank(blk, EPS))
        aca.append(int(b.rank))
    return {"features": feats, "svd_rank": svd, "aca_rank": aca}


def label_hash(svd: np.ndarray, aca: np.ndarray) -> str:
    md = hashlib.sha1()
    md.update(np.asarray(svd, dtype=np.int32).tobytes())
    md.update(np.asarray(aca, dtype=np.int32).tobytes())
    return md.hexdigest()[:16]


def summarize(feats: np.ndarray, svd: np.ndarray, aca: np.ndarray) -> dict:
    d = aca - svd
    from scipy.stats import spearmanr  # 本地已装 scipy(rcs/quad 依赖)
    rho = float(spearmanr(svd, aca).statistic) if len(svd) > 2 else float("nan")
    return {
        "n_samples": int(len(svd)),
        "svd_rank": {"min": int(svd.min()), "median": float(np.median(svd)),
                     "p90": float(np.percentile(svd, 90)), "max": int(svd.max())},
        "aca_rank": {"min": int(aca.min()), "median": float(np.median(aca)),
                     "max": int(aca.max())},
        "agreement_exact": float(np.mean(d == 0)),
        "delta": {"mean": float(d.mean()), "median": float(np.median(d)),
                  "p95_abs": float(np.percentile(np.abs(d), 95)),
                  "max_abs": int(np.abs(d).max())},
        "aca_gt_svd": float(np.mean(d > 0)),
        "aca_lt_svd": float(np.mean(d < 0)),
        "spearman": rho,
    }


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    cases = QUICK if quick else [(n, leaf, ka) for n in N_LIST for leaf in LEAF_LIST for ka in KA_LIST]
    print("=" * 78)
    print(f"4.1 数据集生成器：SVD 数值秩标签 (ε={EPS:g}, η={ETA:g}, k={K:g})")
    print("=" * 78)
    all_feats: list[dict] = []
    all_svd: list[int] = []
    all_aca: list[int] = []
    per_case = []
    t0 = time.perf_counter()
    for n, leaf, ka in cases:
        t = time.perf_counter()
        r = run_case(n, leaf, ka)
        dt = time.perf_counter() - t
        all_feats += r["features"]
        all_svd += r["svd_rank"]
        all_aca += r["aca_rank"]
        per_case.append({"n_segments": n, "leaf": leaf, "ka": ka,
                         "samples": len(r["svd_rank"]), "t_s": dt})
        print(f"  n={n:4d} leaf={leaf:2d} ka={ka:5.1f}  样本 {len(r['svd_rank']):5d}  ({dt:5.1f}s)")
    feats_arr = np.array([[f[k] for k in FEATURES] for f in all_feats], dtype=float)
    svd_arr = np.array(all_svd, dtype=np.int32)
    aca_arr = np.array(all_aca, dtype=np.int32)
    summ = summarize(feats_arr, svd_arr, aca_arr)
    summ["per_case"] = per_case
    summ["features"] = FEATURES
    summ["label_hash"] = label_hash(svd_arr, aca_arr)
    summ["env"] = {"python": platform.python_version(), "numpy": np.__version__,
                   "platform": platform.platform()}
    summ["at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summ["note"] = ("标签 = SVD 数值秩 @ ε（D3）；ACA 秩只作对照。样本只含可容许块；"
                    "特征不含奇异值/残差等标签后门。")

    RESULTS.mkdir(exist_ok=True)
    tag = "quick" if quick else "full"
    np.savez_compressed(RESULTS / f"exp05_labels_{tag}.npz",
                        features=feats_arr, svd_rank=svd_arr, aca_rank=aca_arr,
                        feature_names=np.array(FEATURES))
    (RESULTS / f"exp05_labels_summary_{tag}.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    head = 5000
    with (RESULTS / f"exp05_labels_head_{tag}.csv").open("w", encoding="utf-8", newline="") as fh:
        import csv
        w = csv.writer(fh)
        w.writerow(FEATURES + ["svd_rank", "aca_rank"])
        for i in range(min(head, len(svd_arr))):
            w.writerow([f"{v:.6g}" for v in feats_arr[i]] + [int(svd_arr[i]), int(aca_arr[i])])

    print(f"\n  样本总数 {len(svd_arr)}（CSV 只落前 {min(head, len(svd_arr))} 行）")
    print(f"  SVD 秩：min {summ['svd_rank']['min']} / 中位 {summ['svd_rank']['median']} / "
          f"p90 {summ['svd_rank']['p90']} / max {summ['svd_rank']['max']}")
    print(f"  ACA vs SVD：完全一致 {summ['agreement_exact']:.1%}；"
          f"Δ 中位 {summ['delta']['median']}、p95|Δ| {summ['delta']['p95_abs']}、max|Δ| {summ['delta']['max_abs']}")
    print(f"  ACA>SVD {summ['aca_gt_svd']:.1%} / ACA<SVD {summ['aca_lt_svd']:.1%}；"
          f"Spearman ρ = {summ['spearman']:.4f}")
    print(f"  标签哈希 {summ['label_hash']}（--verify 复跑应相同）")
    print(f"  总耗时 {time.perf_counter() - t0:.1f}s")
    print(f"  已写入 results/exp05_labels_{tag}.npz / _summary_{tag}.json / _head_{tag}.csv")
    return 0


def verify() -> int:
    """复跑同一配置，逐位比对标签（D3 的"标签可复现"验收）。"""
    tag = "quick" if "--quick" in sys.argv[1:] else "full"
    path = RESULTS / f"exp05_labels_{tag}.npz"
    if not path.exists():
        print(f"没有 {path}，先跑一遍生成")
        return 1
    old = np.load(path)
    cases = QUICK if tag == "quick" else [(n, leaf, ka) for n in N_LIST
                                          for leaf in LEAF_LIST for ka in KA_LIST]
    svd: list[int] = []
    aca: list[int] = []
    for n, leaf, ka in cases:
        r = run_case(n, leaf, ka)
        svd += r["svd_rank"]
        aca += r["aca_rank"]
    svd, aca = np.array(svd, dtype=np.int32), np.array(aca, dtype=np.int32)
    same_n = svd.size == old["svd_rank"].size
    same = same_n and np.array_equal(svd, old["svd_rank"]) and np.array_equal(aca, old["aca_rank"])
    print(f"复跑样本 {svd.size} vs 旧 {old['svd_rank'].size}；标签哈希 {label_hash(svd, aca)}")
    if not same_n:
        print("FAIL：样本数不同（配置或分块变了）")
        return 1
    if not same:
        bad = int(np.sum(svd != old["svd_rank"]))
        print(f"FAIL：{bad} 个 SVD 标签不一致")
        return 1
    print("PASS：逐位一致")
    return 0


def run() -> None:
    rc = main([])
    if rc != 0:
        raise RuntimeError(f"exp05 失败,exit={rc}")


if __name__ == "__main__":
    if "--verify" in sys.argv[1:]:
        raise SystemExit(verify())
    raise SystemExit(main(sys.argv[1:]))
