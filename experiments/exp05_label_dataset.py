# -*- coding: utf-8 -*-
"""4.1 数据集生成器：H 矩阵块的特征 + **SVD 数值秩**标签（exp05）。

============================================================================
口径（先写死，再跑）
============================================================================
- **标签 = SVD 数值秩**（D3）：给定相对阈值 ε，`rank = #{σ_i : σ_i/σ_1 > ε}`。
  ACA 秩**不是**标签，只作对照（ACA 的秩依赖主元策略，转置方向都可能差 1）。
- **样本 = 可容许块**（H 矩阵里被低秩近似的块）。近场稠密块不进数据集。
- **特征不含标签后门**：只允许几何/尺寸量。**不许**用奇异值、ACA 残差、块元素范数。
- **转置对**：Z 对称 + 几何对称 ⇒ 每个块 A 与 Aᵀ 都会出现，奇异值相同、标签必然相同。
  数据集按**行**存（A 与 Aᵀ 各一行），但额外记 `independent`（只保留 canon 方向）
  与 `group_id`（同一块几何在 8 个 ka 上共用一个 id），供 4.2/4.3 **按几何分组切分**。
- **可复现**：同一配置两次生成，标签与特征的哈希必须相同（`--verify`）。

============================================================================
设计
============================================================================
装配一次 Z，对同一个 (n, ka) 复用给多个 leaf（省时间）：

    n_segments ∈ {400, 800, 1600}
    leaf       ∈ {8, 16, 32}（n=1600 只到 16，避免 8 段块把数据集撑到 20 万行）
    ka         ∈ {2, 5, 10, 20, 30, 50, 70, 100}

每个 (n, ka)：装配 Z → 对每个 leaf：建树 → hmatrix 分块（η=2、ε=1e-6）→
对每个低秩块：特征 + SVD 秩 + ACA 秩 + 转置/分组标记 + 阈值裕度。

输出：
    results/exp05_labels.npz          # features / svd_rank / aca_rank / independent / group_id
    results/exp05_labels_summary.json # 计数、去重/独立/分组口径、SVD vs ACA、裕度、哈希
    results/exp05_labels_head.csv     # 人看的前 5000 行

运行：
    python experiments/exp05_label_dataset.py --quick   # 冒烟
    python experiments/exp05_label_dataset.py           # 完整（~6 min）
    python experiments/exp05_label_dataset.py --verify [--quick]
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
import zlib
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
LEAVES = {400: (8, 16, 32), 800: (8, 16, 32), 1600: (16, 32)}
KA_LIST = (2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0)
QUICK = ((400, 16, 10.0), (400, 32, 50.0), (800, 16, 2.0),
         (800, 32, 20.0), (1600, 16, 10.0), (1600, 32, 100.0))

FEATURES = ["ka", "n_segments", "leaf_size", "m", "n",
            "kL_row", "kL_col", "kL_geo", "dist_center", "dist_center_over_ka",
            "r_rows", "r_cols", "dist_min", "dist_min_over_ka", "angle_center"]


def svd_numerical_rank(s: np.ndarray, tol: float) -> int:
    if s.size == 0 or s[0] <= 0:
        return 0
    return int(np.sum(s / s[0] > tol))


def block_features(geom: dict, ka: float, n_seg: int, leaf: int,
                   rows: np.ndarray, cols: np.ndarray) -> dict:
    pts = geom["mid"]
    a, b = pts[rows], pts[cols]
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    dc = float(np.linalg.norm(ca - cb))
    ra = float(np.max(np.linalg.norm(a - ca, axis=1))) if len(a) else 0.0
    rb = float(np.max(np.linalg.norm(b - cb, axis=1))) if len(b) else 0.0
    dm = float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))
    ang = abs(float(np.arctan2(ca[1], ca[0])) - float(np.arctan2(cb[1], cb[0])))
    ang = min(ang, 2 * np.pi - ang)
    m, nn = rows.size, cols.size
    two_pi_ka = 2.0 * np.pi * ka
    return {
        "ka": float(ka),
        "n_segments": int(n_seg),
        "leaf_size": int(leaf),
        "m": int(m),
        "n": int(nn),
        # 复核 M4:矩形块的 A 与 A^T 行宽/列宽不同,三个口径都记
        "kL_row": two_pi_ka * m / n_seg,
        "kL_col": two_pi_ka * nn / n_seg,
        "kL_geo": two_pi_ka * float(np.sqrt(m * nn)) / n_seg,
        "dist_center": dc,
        "dist_center_over_ka": dc / ka,
        "r_rows": ra,
        "r_cols": rb,
        "dist_min": dm,
        "dist_min_over_ka": dm / ka,
        "angle_center": ang,
    }


def run_geometry(n_seg: int, ka: float, leaves: tuple[int, ...]) -> dict:
    """装配一次 Z，复用于多个 leaf；返回该 (n, ka) 下全部 leaf 的样本。"""
    geom = circle_geometry(ka, n_seg)
    z = assemble_impedance(K, geom)
    feats: list[dict] = []
    svd: list[int] = []
    aca: list[int] = []
    indep: list[bool] = []
    gids: list[int] = []
    margins: list[float] = []
    frobs: list[float] = []
    dense_total = 0
    unconv_total = 0
    sigs: list[str] = []
    per_leaf: dict[int, int] = {}
    for leaf in leaves:
        tree = build_cluster_tree(geom, leaf_size=leaf)
        h = build_hmatrix(tree, dense_provider(z), eta=ETA, eps=EPS)
        st = h.storage()
        dense_total += st["dense_blocks"]
        unconv_total += st["unconverged_blocks"]
        md = hashlib.sha1()
        lows = [(i, b) for i, b in enumerate(h.blocks) if b.kind == "lowrank"]
        keymap: dict[tuple[bytes, bytes], int] = {}
        for idx, (i, b) in enumerate(lows):
            keymap[(b.rows.tobytes(), b.cols.tobytes())] = idx
        for idx, (i, b) in enumerate(lows):
            md.update(np.asarray(b.rows, dtype=np.int64).tobytes())
            md.update(np.asarray(b.cols, dtype=np.int64).tobytes())
            tr = (b.cols.tobytes(), b.rows.tobytes())
            j = keymap.get(tr)
            canon = idx if j is None else min(idx, j)
            is_indep = (j is None) or (idx < j)
            blk = z[np.ix_(b.rows, b.cols)]
            s = np.linalg.svd(blk, compute_uv=False)
            r = svd_numerical_rank(s, EPS)
            if s[0] > 0 and r > 0:
                margins.append(float(s[r - 1] / s[0] / EPS))
                frobs.append(float(np.linalg.norm(blk) / s[0]))
            else:
                margins.append(float("inf"))
                frobs.append(float("nan"))
            feats.append(block_features(geom, ka, n_seg, leaf, b.rows, b.cols))
            svd.append(r)
            aca.append(int(b.rank))
            indep.append(bool(is_indep))
            gids.append(zlib.crc32(f"{n_seg}:{leaf}:{canon}".encode()))
        per_leaf[leaf] = len(lows)
        sigs.append(md.hexdigest()[:12])
    return {"features": feats, "svd_rank": svd, "aca_rank": aca,
            "independent": indep, "group_id": gids,
            "sigma_margin": margins, "frob_over_sigma1": frobs,
            "dense_blocks": dense_total, "unconverged_blocks": unconv_total,
            "partition_sigs": sorted(set(sigs)), "per_leaf": per_leaf}


def label_hash(svd: np.ndarray, aca: np.ndarray, feats: np.ndarray) -> str:
    md = hashlib.sha1()
    md.update(np.asarray(svd, dtype=np.int32).tobytes())
    md.update(np.asarray(aca, dtype=np.int32).tobytes())
    md.update(np.asarray(feats, dtype=np.float64).tobytes())
    return md.hexdigest()[:16]


def summarize(feats: np.ndarray, svd: np.ndarray, aca: np.ndarray,
              indep: np.ndarray, margins: np.ndarray, frobs: np.ndarray) -> dict:
    from scipy.stats import spearmanr

    def stats(svd_, aca_):
        d = aca_ - svd_
        return {
            "n": int(len(svd_)),
            "agreement_exact": float(np.mean(d == 0)),
            "aco_gt_svd": float(np.mean(d > 0)),
            "aca_lt_svd": float(np.mean(d < 0)),
            "delta_median": float(np.median(d)),
            "delta_p95_abs": float(np.percentile(np.abs(d), 95)),
            "delta_max_abs": int(np.abs(d).max()) if len(d) else 0,
            "spearman": float(spearmanr(svd_, aca_).statistic) if len(svd_) > 2 else float("nan"),
        }

    # 完全重复行（特征+标签全同）
    keys = [hashlib.sha1(f.tobytes() + np.int32(s).tobytes()).hexdigest()
            for f, s in zip(feats, svd)]
    uniq = len(set(keys))
    return {
        "rows": int(len(svd)),
        "unique_rows": int(uniq),
        "independent_rows": int(np.sum(indep)),
        "groups": int(len(set(int(g) for g in []))),  # 由调用方补
        "svd_rank": {"min": int(svd.min()), "median": float(np.median(svd)),
                     "p90": float(np.percentile(svd, 90)), "max": int(svd.max())},
        "aca_vs_svd_all_rows": stats(svd, aca),
        "aca_vs_svd_independent": stats(svd[indep], aca[indep]),
        "margin": {
            "min_sigma_ratio_over_eps": float(np.min(margins)),
            "count_within_1pct": int(np.sum(margins < 1.01)),
            "max_frob_over_sigma1": float(np.nanmax(frobs)),
        },
    }


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    cases = QUICK if quick else [(n, leaf, ka) for n in N_LIST
                                 for leaf in LEAVES[n] for ka in KA_LIST]
    print("=" * 80)
    print(f"4.1 数据集：SVD 数值秩标签 (ε={EPS:g}, η={ETA:g}, k={K:g})")
    print("=" * 80)
    # 按 (n, ka) 分组，复用 Z
    grouped: dict[tuple[int, float], list[int]] = {}
    for n, leaf, ka in cases:
        grouped.setdefault((n, ka), []).append(leaf)
    all_feats: list[dict] = []
    arrays = {k: [] for k in ("svd", "aca", "indep", "gid", "margin", "frob")}
    per_case = []
    dense_total = unconv_total = 0
    groups: set[int] = set()
    t0 = time.perf_counter()
    for (n, ka), leaves in grouped.items():
        t = time.perf_counter()
        r = run_geometry(n, ka, tuple(sorted(leaves)))
        dt = time.perf_counter() - t
        all_feats += r["features"]
        arrays["svd"] += r["svd_rank"]
        arrays["aca"] += r["aca_rank"]
        arrays["indep"] += r["independent"]
        arrays["gid"] += r["group_id"]
        arrays["margin"] += r["sigma_margin"]
        arrays["frob"] += r["frob_over_sigma1"]
        groups.update(r["group_id"])
        dense_total += r["dense_blocks"]
        unconv_total += r["unconverged_blocks"]
        per_case.append({"n_segments": n, "ka": ka, "leaves": sorted(leaves),
                         "samples": len(r["svd_rank"]), "t_s": dt,
                         "partition_sigs": r["partition_sigs"]})
        print(f"  n={n:4d} ka={ka:5.1f} leaves={sorted(leaves)}  "
              f"样本 {len(r['svd_rank']):6d}  ({dt:5.1f}s)")
    feats_arr = np.array([[f[k] for k in FEATURES] for f in all_feats], dtype=np.float64)
    svd_arr = np.array(arrays["svd"], dtype=np.int32)
    aca_arr = np.array(arrays["aca"], dtype=np.int32)
    indep_arr = np.array(arrays["indep"], dtype=bool)
    gid_arr = np.array(arrays["gid"], dtype=np.int64)
    margin_arr = np.array(arrays["margin"], dtype=np.float64)
    frob_arr = np.array(arrays["frob"], dtype=np.float64)
    summ = summarize(feats_arr, svd_arr, aca_arr, indep_arr, margin_arr, frob_arr)
    summ["groups"] = int(len(groups))
    summ["per_case"] = per_case
    summ["features"] = FEATURES
    summ["dense_blocks"] = int(dense_total)
    summ["unconverged_blocks"] = int(unconv_total)
    summ["feature_hash"] = hashlib.sha1(feats_arr.tobytes()).hexdigest()[:16]
    summ["label_hash"] = label_hash(svd_arr, aca_arr, feats_arr)
    summ["config"] = {"eps": EPS, "eta": ETA, "k": K, "n_list": list(N_LIST),
                      "leaves": LEAVES, "ka_list": list(KA_LIST)}
    summ["env"] = {"python": platform.python_version(), "numpy": np.__version__,
                   "platform": platform.platform()}
    summ["at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summ["note"] = ("标签 = SVD 数值秩 @ ε（D3）；ACA 秩只作对照。行含转置对："
                    "independent_rows 是去转置后的矩阵块数；group_id 把同一块几何在 8 个 ka 上绑成一组，"
                    "切分必须按 group_id。")

    RESULTS.mkdir(exist_ok=True)
    tag = "quick" if quick else "full"
    np.savez_compressed(RESULTS / f"exp05_labels_{tag}.npz",
                        features=feats_arr, svd_rank=svd_arr, aca_rank=aca_arr,
                        independent=indep_arr, group_id=gid_arr,
                        sigma_margin=margin_arr, frob_over_sigma1=frob_arr,
                        feature_names=np.array(FEATURES))
    (RESULTS / f"exp05_labels_summary_{tag}.json").write_text(
        json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    head = 5000
    with (RESULTS / f"exp05_labels_head_{tag}.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FEATURES + ["svd_rank", "aca_rank", "independent"])
        for i in range(min(head, len(svd_arr))):
            w.writerow([f"{v:.6g}" for v in feats_arr[i]]
                       + [int(svd_arr[i]), int(aca_arr[i]), int(indep_arr[i])])

    print(f"\n  行数 {summ['rows']}（唯一 {summ['unique_rows']}；去转置后独立矩阵块 "
          f"{summ['independent_rows']}；块几何组 {summ['groups']}）")
    print(f"  SVD 秩：min {summ['svd_rank']['min']} / 中位 {summ['svd_rank']['median']} / "
          f"p90 {summ['svd_rank']['p90']} / max {summ['svd_rank']['max']}")
    for key, s in (("全部行", summ["aca_vs_svd_all_rows"]),
                   ("独立块", summ["aca_vs_svd_independent"])):
        print(f"  ACA vs SVD（{key}）：一致 {s['agreement_exact']:.1%}；Δ 中位 {s['delta_median']}、"
              f"p95|Δ| {s['delta_p95_abs']}、max|Δ| {s['delta_max_abs']}；"
              f"ACA>SVD {s['aco_gt_svd']:.1%} / ACA<SVD {s['aca_lt_svd']:.1%}；ρ={s['spearman']:.3f}")
    print(f"  阈值裕度：min σ_k/σ1/ε = {summ['margin']['min_sigma_ratio_over_eps']:.4f}"
          f"（<1.01 的块 {summ['margin']['count_within_1pct']} 个）；"
          f"max ||A||_F/σ1 = {summ['margin']['max_frob_over_sigma1']:.3f}")
    print(f"  稠密块 {summ['dense_blocks']} / 未收敛 {summ['unconverged_blocks']}")
    print(f"  标签+特征哈希 {summ['label_hash']}；特征哈希 {summ['feature_hash']}")
    print(f"  总耗时 {time.perf_counter() - t0:.1f}s")
    return 0


def verify() -> int:
    tag = "quick" if "--quick" in sys.argv[1:] else "full"
    path = RESULTS / f"exp05_labels_{tag}.npz"
    if not path.exists():
        print(f"没有 {path}，先跑一遍生成")
        return 1
    old = np.load(path)
    cases = QUICK if tag == "quick" else [(n, leaf, ka) for n in N_LIST
                                          for leaf in LEAVES[n] for ka in KA_LIST]
    grouped: dict[tuple[int, float], list[int]] = {}
    for n, leaf, ka in cases:
        grouped.setdefault((n, ka), []).append(leaf)
    feats, svd, aca = [], [], []
    for (n, ka), leaves in grouped.items():
        r = run_geometry(n, ka, tuple(sorted(leaves)))
        feats += [[f[k] for k in FEATURES] for f in r["features"]]
        svd += r["svd_rank"]
        aca += r["aca_rank"]
    f = np.array(feats, dtype=np.float64)
    s = np.array(svd, dtype=np.int32)
    a = np.array(aca, dtype=np.int32)
    ok_shape = s.size == old["svd_rank"].size
    ok_svd = ok_shape and np.array_equal(s, old["svd_rank"])
    ok_aca = ok_shape and np.array_equal(a, old["aca_rank"])
    ok_feat = ok_shape and np.array_equal(f, old["features"])
    print(f"复跑 {s.size} vs 旧 {old['svd_rank'].size}；哈希 {label_hash(s, a, f)}")
    if not (ok_shape and ok_svd and ok_aca and ok_feat):
        print(f"FAIL：svd={ok_svd} aca={ok_aca} features={ok_feat}")
        return 1
    print("PASS：标签与特征逐位一致")
    return 0


def run() -> None:
    rc = main([])
    if rc != 0:
        raise RuntimeError(f"exp05 失败,exit={rc}")


if __name__ == "__main__":
    if "--verify" in sys.argv[1:]:
        raise SystemExit(verify())
    raise SystemExit(main(sys.argv[1:]))
