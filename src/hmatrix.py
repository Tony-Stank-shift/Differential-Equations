"""H 矩阵:块划分 + 低秩/稠密块 + matvec(路线图 3.3)。

============================================================================
它解决什么问题
============================================================================
稠密阻抗矩阵 Z 有 N² 个元素,装配和存储都是 O(N²)。H 矩阵把它按**几何簇**
切成块,分两类:

    · **近场块**:两个簇几何上挨得近(或同一个簇)—— 稠密存,因为低秩近似不成立;
    · **可容许块**:两个簇彼此远离且各自紧凑 —— 用 ACA 存成 ``u v``(秩 r ≪ m,n),
      存储从 m·n 降到 r(m+n)。

可容许判据(本模块采用)：

    dist(τ, σ) ≥ η · max(diam τ, diam σ),  diam = 2·radius,  η = 2(默认)

其中 ``dist`` 用**簇的包围球**给出的**下界** ``‖c_τ − c_σ‖ − r_τ − r_σ``。
⚠️ `cluster.radius` 是**均值心半径**(不是最小包围圆,MEC),它**高估**真实半径
⇒ `dist` 被低估、`diam` 被高估 ⇒ 判据**偏保守**(可容许块只会变少,不会变多)。
这一点在 D31 里写死了;论文的"压缩率"要按这个保守口径解释。

============================================================================
两种分块方式:为什么用**层次**而不是"叶子两两配对"
============================================================================
叶子两两配对(k 个叶子 → k² 个块)实现简单,但远场块最大也只有叶子那么大,
ACA 的秩相对块尺寸降不下来,压缩率很差。H 矩阵的做法是**从根开始递归**:

    1. 若 (a,b) 可容许 → 一个低秩块,停;
    2. 否则若 a、b 都是叶子 → 一个稠密块,停;
    3. 否则**把非叶的一侧对半切**(两侧都非叶就各切一刀,得 2×2 子块),递归。

这样"远"的那一对可以在**很大**的簇上就判可容许,得到大而低秩的块;
"近"的那一对一直切到叶子,变成小稠密块。**块必须恰好覆盖 Z 的每个元素一次**
(测试里用计数矩阵逐元素验,见 `check_hmatrix.py` 的 partition 判据)。

============================================================================
误差口径(验收:ε=1e-6 时 matvec 相对误差 < 1e-6)
============================================================================
每个低秩块的容差都取 ``eps``(**块级相对 Frobenius**:‖A_b − u v‖_F ≤ eps·‖A_b‖_F)。
全局误差不是 eps 的简单相加:各块误差方向不同,实测远小于 eps;
但**理论上**三角不等式只给到 ``Σ_b eps‖A_b‖_F``,它可以大于 ``eps‖Z‖_F``。
所以报告里同时给"块级 eps"和"实测全局相对误差",**不把块级 eps 冒充全局保证**。
若以后某类问题全局误差压不住,正确的做法是按 ``sqrt(块数)`` 分配预算(有证明),
而不是悄悄调小 eps —— 现在没有证据表明需要这么做,不写没被测试覆盖的分支。

⚠️ **近场必须按几何判,不能按段号**:`cluster.indices()` 跨极角切口会回绕
(如 ``[995..999, 0..6]``),段号差完全不能代表几何距离(D31)。本模块全程用
`tree.indices()` 取原始段号,判近场只用簇中心/半径。

⚠️ **验收的 x 口径**:台账那句「与稠密 matvec 相对误差 < 1e-6」必须绑定 x 的分布。
本模块的实测(2026-11-27,第三方复核独立复算)：
    · 随机复向量(3 seeds): 2.18e-7;
    · 全部 N 个坐标基 e_j 的最坏: 3.62e-7;
    · **最坏方向** `σ_max(D Z⁻¹)`(D=H−Z): **9.35e-7** —— 仍 <1e-6,但只剩 **6.5%** 余量。
⇒ "对一切 x 都 <1e-6"不是定理;论文引用 2.18e-7 时必须同时给最坏方向,
不能拿随机 x 的 4.6× 余量当安全边际。

⚠️ **`max_rank` 会破坏 eps 契约**:设小以后 ACA 提前停,块残差可以远大于 eps
(实测 max_rank=3 → 262/326 块超 eps、matvec 误差 2.1e-5;max_rank=1 → 6.1e-2)。
本模块**不静默**:`storage()["unconverged_blocks"]` 会数出超 eps 的块数;
调用方必须自己检查(构建时不 raise,是因为"限秩"本身是合法用法,比如 E3 的秩扫描)。

============================================================================
API
============================================================================
    tree = build_cluster_tree(geom, leaf_size=32)
    H = build_hmatrix(tree, dense_provider(Z), eta=2.0, eps=1e-6)
    y = H.matvec(x)                     # 与 Z @ x 对比
    H.storage()                         # 稠密/低秩块数、条目数、压缩率
    H.to_dense()                        # 仅测试/小 N 用(重建 N×N)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aca import aca_lowrank
from cluster import Cluster, ClusterTree

__all__ = ["Block", "HMatrix", "admissible", "build_hmatrix", "dense_provider"]


@dataclass
class Block:
    """H 矩阵的一块。``dense`` 与 ``u/v`` 二选一(由 ``kind`` 决定)。"""

    rows: np.ndarray          # 原始段号(几何顺序,可能跨切口回绕)
    cols: np.ndarray
    kind: str                 # "dense" | "lowrank"
    dense: np.ndarray | None = None
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    residual: float = float("nan")   # 低秩块的 ACA 相对残差
    converged: bool = True           # ACA 是否在 max_rank 之内达到 eps

    @property
    def rank(self) -> int:
        return 0 if self.u is None else int(self.u.shape[1])

    @property
    def entries(self) -> int:
        """这一块占多少个数(dense 是 m·n;lowrank 是 r(m+n))。"""
        m, n = self.rows.size, self.cols.size
        return m * n if self.kind == "dense" else self.rank * (m + n)


@dataclass
class HMatrix:
    tree: ClusterTree
    blocks: list[Block]
    eta: float
    eps: float

    def __post_init__(self) -> None:
        # 空块列表会让 matvec 静默返回全零、storage 报 compression=inf —— 必须拒绝
        if not self.blocks:
            raise ValueError("HMatrix 至少需要一个块(空块列表会静默变成零矩阵)")

    @property
    def n(self) -> int:
        return self.tree.n

    @property
    def dtype(self) -> np.dtype:
        """全部块 dtype 的**提升**(不是"第一个块的 dtype")。

        ⚠️ 取首块会让"首块 float64、其余 complex128"的异构情况静默丢虚部;
        用 result_type 提升后,异构会得到 complex128。
        """
        dtypes = []
        for b in self.blocks:
            arr = b.dense if b.kind == "dense" else (b.u if b.u is not None else b.v)
            if arr is not None:
                dtypes.append(arr.dtype)
        return np.result_type(*dtypes) if dtypes else np.dtype(np.float64)

    # ------------------------------------------------------------------ matvec
    def matvec(self, x: np.ndarray) -> np.ndarray:
        """``y = H x``。逐块累加;块覆盖不重不漏(由构造与 partition 判据保证)。"""
        x = np.asarray(x)
        if x.shape != (self.n,):
            raise ValueError(f"x 必须是形状 ({self.n},),收到 {x.shape}")
        y = np.zeros(self.n, dtype=np.result_type(x.dtype, self.dtype))
        for b in self.blocks:
            xc = x[b.cols]
            if b.kind == "dense":
                y[b.rows] += b.dense @ xc
            else:
                y[b.rows] += b.u @ (b.v @ xc)
        return y

    # -------------------------------------------------------------- 统计/重建
    def storage(self) -> dict:
        """存储统计。**两个压缩率口径都报**(D26:口径必须写清):

        - ``compression_vs_dense``:按**条目**算(N² / (dense_entries+lowrank_entries));
        - ``compression_bytes``:按**字节**估算(数据 16 B/条目 + 每块行列索引 8 B/个),
          更接近真实占用,但索引数组很多是 ``tree.order`` 的**视图**、共享内存,
          所以它是**上界估计**(复核 tracemalloc:N=1600 实测 4.73×,本估计同量级)。
        """
        dense_entries = sum(b.entries for b in self.blocks if b.kind == "dense")
        low_entries = sum(b.entries for b in self.blocks if b.kind == "lowrank")
        total = dense_entries + low_entries
        ranks = [b.rank for b in self.blocks if b.kind == "lowrank"]
        index_entries = sum(b.rows.size + b.cols.size for b in self.blocks)
        data_bytes = total * 16
        index_bytes = index_entries * 8
        n2 = self.n**2
        return {
            "n": self.n,
            "dense_blocks": sum(1 for b in self.blocks if b.kind == "dense"),
            "lowrank_blocks": len(ranks),
            "dense_entries": int(dense_entries),
            "lowrank_entries": int(low_entries),
            "total_entries": int(total),
            "index_entries": int(index_entries),
            "data_bytes": int(data_bytes),
            "index_bytes_est": int(index_bytes),
            "compression_vs_dense": float(n2) / total if total else float("inf"),
            "compression_bytes": float(n2 * 16) / (data_bytes + index_bytes)
            if (data_bytes + index_bytes) else float("inf"),
            "max_rank": int(max(ranks)) if ranks else 0,
            "median_rank": float(np.median(ranks)) if ranks else 0.0,
            "max_block_residual": float(max((b.residual for b in self.blocks
                                             if b.kind == "lowrank"), default=0.0)),
            "unconverged_blocks": int(sum(1 for b in self.blocks
                                          if b.kind == "lowrank"
                                          and b.residual > self.eps * (1 + 1e-9))),
        }

    def to_dense(self, *, max_entries: int = 50_000_000) -> np.ndarray:
        """重建 N×N(仅供测试/小 N)。

        默认拒绝超过 5×10⁷ 条目(complex128 ≈ 800 MB)的请求 —— 大 N 会真的分配 N²,
        不能靠"docstring 说不要用"当守卫。
        """
        if self.n * self.n > max_entries:
            raise ValueError(
                f"to_dense 会分配 {self.n}×{self.n} = {self.n**2:.3g} 条目"
                f"(>{max_entries:g});大 N 请用 matvec,或显式提高 max_entries")
        out = np.zeros((self.n, self.n), dtype=self.dtype)
        for b in self.blocks:
            if b.kind == "dense":
                out[np.ix_(b.rows, b.cols)] = b.dense
            else:
                out[np.ix_(b.rows, b.cols)] = b.u @ b.v
        return out

    def block_ranks(self) -> list[tuple[int, int, int, float]]:
        """``(m, n, rank, residual)`` 列表 —— E3/E5 的块秩统计入口。"""
        return [(int(b.rows.size), int(b.cols.size), b.rank, float(b.residual))
                for b in self.blocks if b.kind == "lowrank"]


def admissible(a: Cluster, b: Cluster, eta: float) -> bool:
    """可容许判据 ``dist ≥ η·max(diam)``;``dist`` 用包围球下界(保守)。

    - **索引范围重叠**的两个簇永远不可容许(同一簇、或调用方手造的非法树)——
      这一条取代了旧版"``a is b``"的死守卫(同簇时 ``dist_lower ≤ 0`` 本来也会拦,
      但"不同对象、范围重叠"拦不住);
    - 两簇的包围球相交时 ``dist_lower ≤ 0``,也不可容许。
    """
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError(f"eta 必须是有限正数,收到 {eta!r}")
    if a.start < b.stop and b.start < a.stop:
        return False
    dist_lower = float(np.linalg.norm(a.center - b.center)) - a.radius - b.radius
    if dist_lower <= 0.0:
        return False
    diam = 2.0 * max(a.radius, b.radius)
    return dist_lower >= eta * diam


def build_hmatrix(tree: ClusterTree, get_block, *, eta: float = 2.0,
                  eps: float = 1e-6,
                  max_rank: int | callable | None = None) -> HMatrix:
    """递归组装 H 矩阵。

    参数
    ----
    tree : ClusterTree
        由 ``cluster.build_cluster_tree`` 建好;``tree.order`` 与 ``tree.indices()``
        决定块的行列编号。
    get_block : callable(rows, cols) -> (m,n) ndarray
        返回 ``Z[np.ix_(rows, cols)]``。测试里用 ``dense_provider(Z)``;
        生产路径可以换成"按需计算内核积分"的 oracle(属 3.3 之后的事)。
    eta : float
        可容许判据的 η,默认 2(越大越保守、压缩率越低、精度越高)。
    eps : float
        低秩块的**块级**相对 Frobenius 容差(见模块 docstring 的误差口径)。
    max_rank : int | callable(rows, cols) -> int | None | None
        ACA 秩上限(默认 min(m,n))。可以给**单个整数**(所有块同一上限),
        也可以给**回调**按块给上限(端到端对比里 NN 就是按块预测秩)。
        回调返回 None 表示该块不设上限(完全由 eps 决定)。
        ⚠️ 设小会**破坏 eps 契约**,见模块 docstring;
        构建后用 ``storage()["unconverged_blocks"]`` 检查有多少块没达到 eps。
    """
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError(f"eta 必须是有限正数,收到 {eta}")
    if not np.isfinite(eps) or not (0.0 <= eps < 1.0):
        raise ValueError(f"eps 必须是 [0,1) 内的有限数,收到 {eps}")
    if max_rank is not None and not callable(max_rank):
        if not isinstance(max_rank, (int, np.integer)) or max_rank < 1:
            raise ValueError(f"max_rank 必须是 ≥1 的整数、callable 或 None,收到 {max_rank!r}")
    cache: dict[int, np.ndarray] = {}

    def ids(c: Cluster) -> np.ndarray:
        key = id(c)
        if key not in cache:
            cache[key] = tree.indices(c)
        return cache[key]

    blocks: list[Block] = []

    def fetch(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """取块并**校验形状** —— 不校验的话,坏 provider 会让 to_dense 静默广播。"""
        blk = np.asarray(get_block(rows, cols))
        want = (rows.size, cols.size)
        if blk.shape != want:
            raise ValueError(f"get_block 返回形状 {blk.shape},应为 {want}")
        return blk

    def visit(a: Cluster, b: Cluster) -> None:
        if admissible(a, b, eta):
            rows, cols = ids(a), ids(b)
            blk = fetch(rows, cols)
            cap = max_rank(rows, cols) if callable(max_rank) else max_rank
            if cap is not None:
                if not isinstance(cap, (int, np.integer)) or cap < 1:
                    raise ValueError(f"max_rank 回调返回 {cap!r},必须是 ≥1 的整数或 None")
                cap = int(cap)
            fac = aca_lowrank(blk, tol=eps, max_rank=cap)
            blocks.append(Block(rows, cols, "lowrank", u=fac.u, v=fac.v,
                                residual=float(fac.residual[-1]),
                                converged=bool(fac.converged)))
            return
        if a.is_leaf and b.is_leaf:
            rows, cols = ids(a), ids(b)
            blocks.append(Block(rows, cols, "dense", dense=fetch(rows, cols)))
            return
        if not a.is_leaf and not b.is_leaf:
            visit(a.left, b.left)   # type: ignore[arg-type]
            visit(a.left, b.right)  # type: ignore[arg-type]
            visit(a.right, b.left)  # type: ignore[arg-type]
            visit(a.right, b.right)  # type: ignore[arg-type]
        elif not a.is_leaf:
            visit(a.left, b)        # type: ignore[arg-type]
            visit(a.right, b)       # type: ignore[arg-type]
        else:
            visit(a, b.left)        # type: ignore[arg-type]
            visit(a, b.right)       # type: ignore[arg-type]

    visit(tree.root, tree.root)
    return HMatrix(tree=tree, blocks=blocks, eta=float(eta), eps=float(eps))


def dense_provider(z: np.ndarray):
    """把稠密矩阵 Z 包装成 ``get_block(rows, cols)``(测试/小 N 用)。"""
    z = np.asarray(z)

    def get_block(rows, cols) -> np.ndarray:
        return z[np.ix_(rows, cols)]

    return get_block
