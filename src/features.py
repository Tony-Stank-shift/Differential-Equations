# -*- coding: utf-8 -*-
"""特征工程与切分（4.2）：给 4.3 的 NN 提供 X/y/group，并保证**不泄漏**。

============================================================================
为什么需要这个模块（而不是在训练脚本里随手写）
============================================================================
4.1 的复核证明了两件事：

1. **行不是独立样本**：Z 对称 ⇒ 每个块 A 与 Aᵀ 都在表里（标签相同）；
2. **同一块几何在 8 个 ka 上分块完全相同**：如果按行随机切分、甚至"留一 ka"，
   训练集里都有这块几何的副本 —— 复核用 1-NN 实测：留一 ka 时精确命中 79.3%。
   ⇒ **切分单位必须是 `group_id`**（= (n, leaf, 规范化块位置)）。

所以这里把"切分"做成**唯一入口**：任何训练脚本只能用 `split_by_group()` 拿索引，
并且可以调 `assert_no_group_leak()` 自检。

============================================================================
API
============================================================================
    data = load_dataset("results/exp05_labels_full.npz")
    X, y = build_matrix(data, log_scale=True)
    tr, va, te = split_by_group(data["group_id"], fractions=(0.7, 0.15, 0.15), seed=0)
    assert_no_group_leak(tr, va, te, data["group_id"])

    corr = pearson_spearman(X[:, i], y)     # 分析用
    r2_group = group_variance_ratio(y, groups)

============================================================================
约定
============================================================================
- 特征名前 15 个与 exp05 写盘顺序一致（从 npz 的 feature_names 读，不重复硬编码）。
- `log_scale=True` 只对**尺度量**（ka、kL_*、dist_*、r_*）做 log1p；
  `m/n/leaf/angle` 保持原值（m,n 是离散尺寸，log 也可以，但默认不动）。
- 切分按"组"抽，不按行抽；三份的**行数**尽量接近 fractions（组大小近似均匀）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = [
    "load_dataset", "build_matrix", "split_by_group", "split_by_key", "class_id",
    "canonical_features", "component_id",
    "assert_no_group_leak", "pearson_spearman", "group_variance_ratio", "SCALE_FEATURES",
]

# 尺度量：>0 且跨几个数量级，log1p 后线性模型/网络更好用
SCALE_FEATURES = ("ka", "kL_row", "kL_col", "kL_geo", "dist_center",
                  "dist_center_over_ka", "r_rows", "r_cols", "dist_min",
                  "dist_min_over_ka")

# 方向对称的列对：A 与 Aᵀ 会把这三对互换，规范化时**排序**
_DIRECTION_PAIRS = (("m", "n"), ("kL_row", "kL_col"), ("r_rows", "r_cols"))

# exp05 写盘的特征顺序（class_id 不传 names 时用）
DEFAULT_NAMES = ("ka", "n_segments", "leaf_size", "m", "n",
                 "kL_row", "kL_col", "kL_geo", "dist_center", "dist_center_over_ka",
                 "r_rows", "r_cols", "dist_min", "dist_min_over_ka", "angle_center")


def canonical_features(features: np.ndarray, names=None) -> np.ndarray:
    """**方向规范化**：把 (m,n)、(kL_row,kL_col)、(r_rows,r_cols) 各自排序。

    为什么（4.2 复核 H1）：A 与 Aᵀ 是同一个矩阵、标签必然相同，但特征里
    m/n、kL_row/kL_col、r_rows/r_cols 会互换；不规范化的话矩形块会落到不同类，
    切分后 12.06% 的 test 行其"转置孪生"仍在 train。
    """
    F = np.array(features, dtype=np.float64, copy=True)
    if F.ndim != 2:
        raise ValueError(f"features 必须是二维,收到 {F.shape}")
    nm = list(DEFAULT_NAMES if names is None else names)
    if F.shape[1] != len(nm):
        raise ValueError(f"features 列数 {F.shape[1]} != 特征名数 {len(nm)}")
    idx = {n: i for i, n in enumerate(nm)}
    for a, b in _DIRECTION_PAIRS:
        if a not in idx or b not in idx:
            continue
        ia, ib = idx[a], idx[b]
        swap = F[:, ia] > F[:, ib]
        if np.any(swap):
            F[swap, ia], F[swap, ib] = F[swap, ib].copy(), F[swap, ia].copy()
    return F


def class_id(features: np.ndarray, *, names=None, decimals: int = 9) -> np.ndarray:
    """**特征等价类** id：方向规范化 + 四舍五入 + 哈希。

    为什么需要它（4.2 实测）：圆柱旋转/镜像对称 ⇒ 同一块几何反复出现，特征向量
    完全相同；而且 A 与 Aᵀ 是同一个矩阵（标签必然相同）。切分若按"行"或按
    "块位置"都会留下副本 ⇒ 1-NN 能背原题。**类** = 规范化后的特征向量。
    """
    import zlib

    F = np.round(canonical_features(features, names), decimals)
    out = np.empty(F.shape[0], dtype=np.int64)
    for i in range(F.shape[0]):
        out[i] = zlib.crc32(F[i].tobytes())
    return out


def component_id(*keys: np.ndarray) -> np.ndarray:
    """把多把 key 的**连通分量**合成一把（并查集）。

    4.2 复核 H1/M5：只按 class 切会留下"同 group 的其它 ka"（100% test 行有同组副本），
    只按 group 切会留下"同类副本"（99.2%）。最终切分单位 = **group ∪ class 的连通分量**
    （本数据 246 个分量），保证 train/test 之间既无同组、也无同类。
    """
    if not keys:
        raise ValueError("至少给一把 key")
    n = len(keys[0])
    for k in keys:
        if len(k) != n:
            raise ValueError("所有 key 长度必须相同")
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for k in keys:
        first: dict[int, int] = {}
        for i, v in enumerate(np.asarray(k)):
            vi = int(v)
            if vi in first:
                union(first[vi], i)
            else:
                first[vi] = i
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    # 把 root 重编号成 0..m-1（稳定顺序）
    _, inv = np.unique(roots, return_inverse=True)
    return inv.astype(np.int64)



def load_dataset(path: str | Path) -> dict:
    """读 exp05 的 npz；返回 numpy 数组与特征名（不复制大数组）。"""
    d = np.load(Path(path))
    names = [str(s) for s in d["feature_names"]]
    out = {
        "features": d["features"],
        "names": names,
        "svd_rank": d["svd_rank"].astype(np.int64),
        "aca_rank": d["aca_rank"].astype(np.int64),
    }
    for key in ("independent", "group_id", "sigma_margin", "frob_over_sigma1"):
        if key in d:
            out[key] = d[key]
    # 基本一致性
    if out["features"].shape[0] != out["svd_rank"].size:
        raise ValueError("features 与 svd_rank 行数不一致")
    if out["features"].shape[1] != len(names):
        raise ValueError(f"features 列数 {out['features'].shape[1]} != 特征名 {len(names)}")
    return out


def build_matrix(data: dict, *, names: list[str] | None = None,
                 log_scale: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """选列 + 尺度变换；返回 (X, y)，y = svd_rank（D3 的标签）。"""
    all_names = data["names"]
    cols = list(range(len(all_names))) if names is None else [all_names.index(n) for n in names]
    X = np.asarray(data["features"][:, cols], dtype=np.float64)
    if log_scale:
        for j, c in enumerate(cols):
            if all_names[c] in SCALE_FEATURES:
                col = X[:, j]
                if np.any(col < 0):
                    raise ValueError(f"尺度特征 {all_names[c]} 出现负值，不能 log1p")
                X[:, j] = np.log1p(col)
    y = np.asarray(data["svd_rank"], dtype=np.int64)
    return X, y


def _validate_fractions(fractions) -> tuple[float, ...]:
    f = tuple(float(x) for x in fractions)
    if len(f) != 3 or any(x <= 0 for x in f) or abs(sum(f) - 1.0) > 1e-9:
        raise ValueError(f"fractions 必须是 3 个正数且和为 1,收到 {fractions!r}")
    return f


def split_by_key(key: np.ndarray, *, fractions=(0.7, 0.15, 0.15),
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按任意整数 key（group_id / class_id）切分，返回三份**行索引**。

    组按行数贪心分配：先把 key 随机打乱，再依次填 train/val/test 到目标行数。
    同一个 key 的行**只会出现在一份**里。
    """
    f = _validate_fractions(fractions)
    gid = np.asarray(key)
    if gid.ndim != 1:
        raise ValueError(f"key 必须是一维,收到形状 {gid.shape}")
    if not np.issubdtype(gid.dtype, np.integer):
        raise ValueError(f"key 必须是整数,收到 dtype={gid.dtype}")
    if gid.size == 0:
        raise ValueError("key 为空")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed 必须是非负整数,收到 {seed!r}")

    uniq, inverse, counts = np.unique(gid, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(uniq.size)
    n_rows = gid.size
    targets = np.array(f) * n_rows
    filled = np.zeros(3, dtype=np.int64)
    assign = np.full(uniq.size, -1, dtype=np.int64)
    for gi in order:
        # 填当前最缺的桶（按缺口），保证三份都有料
        deficit = targets - filled
        k = int(np.argmax(deficit))
        assign[gi] = k
        filled[k] += counts[gi]
    row_split = assign[inverse]
    return tuple(np.flatnonzero(row_split == k) for k in range(3))


def split_by_group(group_id: np.ndarray, *, fractions=(0.7, 0.15, 0.15),
                   seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 **group_id** 切分（保留给"块几何"口径；更严的切分见 ``class_id``）。"""
    return split_by_key(group_id, fractions=fractions, seed=seed)


def assert_no_group_leak(train: np.ndarray, val: np.ndarray, test: np.ndarray,
                         group_id: np.ndarray) -> None:
    """三份的 group 集合必须两两不交；违反就抛 ValueError。"""
    gid = np.asarray(group_id)
    sets = [set(int(g) for g in np.unique(gid[idx])) for idx in (train, val, test)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        inter = sets[i] & sets[j]
        if inter:
            raise ValueError(f"切分泄漏：split{i} 与 split{j} 共享 {len(inter)} 个 group，"
                             f"例如 {sorted(inter)[:3]}")
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("切分泄漏")


def pearson_spearman(x: np.ndarray, y: np.ndarray) -> dict:
    """Pearson 与 Spearman 相关（不引入 sklearn）。"""
    from scipy.stats import pearsonr, spearmanr

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size != y.size or x.size < 2:
        raise ValueError("x/y 长度必须相同且 ≥2")
    pr = pearsonr(x, y)
    sr = spearmanr(x, y)
    return {"pearson": float(pr.statistic), "p_pearson": float(pr.pvalue),
            "spearman": float(sr.statistic), "p_spearman": float(sr.pvalue)}


def group_variance_ratio(y: np.ndarray, group_id: np.ndarray) -> float:
    """组间方差占比 R²_group = 1 − Σ组内方差 / 总方差。

    含义：如果只允许用"这块几何是哪个组"来预测秩，能解释多少方差。
    ⇒ 这个值高说明**切分必须按组**（否则模型记住组就能"猜"label）。
    """
    y = np.asarray(y, dtype=np.float64)
    gid = np.asarray(group_id)
    if y.size != gid.size or y.size < 2:
        raise ValueError("y/group_id 长度必须相同且 ≥2")
    total = float(np.sum((y - y.mean()) ** 2))
    if total <= 0:
        return 0.0
    within = 0.0
    for g in np.unique(gid):
        yy = y[gid == g]
        within += float(np.sum((yy - yy.mean()) ** 2))
    return 1.0 - within / total
