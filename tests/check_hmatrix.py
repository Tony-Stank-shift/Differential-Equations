# -*- coding: utf-8 -*-
"""3.3 自检:H 矩阵组装 / matvec / 存储统计(src/hmatrix.py)。

验收判据(台账 3.3):**ε=1e-6 时与稠密 matvec 相对误差 < 1e-6**。

本文件验七件事:

    ① **分块**:每个 (i,j) 元素**恰好被一个块覆盖**(计数矩阵逐元素验);
       跨极角切口(索引回绕)的情形也要对;
    ② **可容许判据**:低秩块必须**真的几何可容许**(用真实点集的最小距离/直径验,
       而不是复述实现里的包围球公式,也不读 `h.eta` 当锚点);对角块必须稠密;
    ③ **matvec 精度**:ε=1e-6 时随机 x 的 2-范数相对误差 < 1e-6;
       再加 x 无关的**逐列**判据(全部 e_j)与 ones/±1/实高斯;
    ④ **eps 与 max_rank**:误差随 ε 收紧;限秩会产生"未收敛块",必须能被检出;
    ⑤ **存储统计**:条目/字节两个压缩率口径/秩统计/未收敛块数必须独立重算一致;
    ⑥ **边界**:N<leaf、N=1、坏 provider、nan 参数、to_dense 上限、异构 dtype、
       参数校验、确定性、provider 调用次数;
    ⑦ **反例(D14,元测试)**:手工删掉一个块 → 分块判据必须红;
       把最大稠密块乘 2 → matvec 判据必须红。

运行:
    python tests/check_hmatrix.py        # 期望 exit 0
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cluster import Cluster, build_cluster_tree  # noqa: E402
from hmatrix import HMatrix, admissible, build_hmatrix, dense_provider  # noqa: E402
from mom import assemble_impedance, circle_geometry  # noqa: E402

failures: list[str] = []
COUNTS = {"disc": 0, "base": 0, "meta": 0}


def ok(label: str, cond: bool, detail: str = "", *, kind: str = "disc") -> None:
    COUNTS[kind] += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}{('   ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def report(name: str, value: float, tol: float, note: str = "", *, kind: str = "disc") -> None:
    good = np.isfinite(value) and 0.0 <= value <= tol
    COUNTS[kind] += 1
    print(f"  [{'PASS' if good else 'FAIL'}] {name:<44s} = {value:.3e}  (0 ≤ · ≤ {tol:.1e})"
          f"{('   ' + note) if note else ''}")
    if not good:
        failures.append(name)


def info(name: str, value: float, note: str = "") -> None:
    print(f"  [info] {name:<44s} = {value:.3e}  {note}")


def cover_count(h: HMatrix) -> np.ndarray:
    """逐元素数每个 (i,j) 被几个块覆盖。"""
    cnt = np.zeros((h.n, h.n), dtype=np.int32)
    for b in h.blocks:
        cnt[np.ix_(b.rows, b.cols)] += 1
    return cnt


def matvec_err(h: HMatrix, z: np.ndarray, x: np.ndarray) -> float:
    return float(np.linalg.norm(h.matvec(x) - z @ x) / np.linalg.norm(z @ x))


def true_min_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)))


def true_diam(a: np.ndarray) -> float:
    if len(a) < 2:
        return 0.0
    return float(np.max(np.linalg.norm(a[:, None, :] - a[None, :, :], axis=2)))


# ============================================================================
# ① 分块:恰好覆盖一次(含跨切口回绕)
# ============================================================================
def section_partition() -> None:
    print("\n[① 分块:恰好覆盖每个元素一次]")
    for n, leaf in ((200, 8), (640, 7)):
        geom = circle_geometry(5.0, n)
        z = assemble_impedance(1.0, geom)
        tree = build_cluster_tree(geom, leaf_size=leaf)
        h = build_hmatrix(tree, dense_provider(z), eta=2.0, eps=1e-6)
        cnt = cover_count(h)
        ok(f"N={n}/leaf={leaf}: 每个元素恰好覆盖 1 次", bool(np.all(cnt == 1)),
           f"min={cnt.min()} max={cnt.max()}")
        ok(f"N={n}/leaf={leaf}: 无空块",
           all(b.rows.size > 0 and b.cols.size > 0 for b in h.blocks))
        ok(f"N={n}/leaf={leaf}: 块内行列无重复",
           all(np.unique(b.rows).size == b.rows.size and np.unique(b.cols).size == b.cols.size
               for b in h.blocks))
        ok(f"N={n}/leaf={leaf}: 行列为 int 且不越界",
           all(np.issubdtype(b.rows.dtype, np.integer) and np.issubdtype(b.cols.dtype, np.integer)
               and b.rows.min() >= 0 and b.rows.max() < n
               and b.cols.min() >= 0 and b.cols.max() < n for b in h.blocks))
        if leaf == 7:
            wrapped_rows = [b for b in h.blocks if np.any(np.diff(b.rows) < -1)]
            wrapped_cols = [b for b in h.blocks if np.any(np.diff(b.cols) < -1)]
            ok("N=640/leaf=7: rows 与 cols 都出现跨切口回绕",
               len(wrapped_rows) > 0 and len(wrapped_cols) > 0,
               f"rows {len(wrapped_rows)} 块 / cols {len(wrapped_cols)} 块")
        del z


# ============================================================================
# ② 可容许判据:低秩块必须真的可容许;对角块稠密
# ============================================================================
def section_admissibility(geom, h: HMatrix) -> None:
    print("\n[② 可容许判据(用真实点集验,不复述包围球公式)]")
    ok("构建参数按字面记录(eta=2, eps=1e-6)",
       h.eta == 2.0 and h.eps == 1e-6, f"eta={h.eta}, eps={h.eps}")
    pts = geom["mid"]
    worst = float("inf")
    bad = 0
    for b in h.blocks:
        if b.kind != "lowrank":
            continue
        pa, pb = pts[b.rows], pts[b.cols]
        # ⚠️ 这里必须用**字面量 2.0**,不能用 h.eta —— 否则"元数据撒谎"的变体会全绿
        need = 2.0 * max(true_diam(pa), true_diam(pb))
        dist = true_min_dist(pa, pb)
        worst = min(worst, dist / need if need > 0 else float("inf"))
        if dist < need:
            bad += 1
    ok("所有低秩块都满足真实可容许 dist ≥ η·diam", bad == 0, f"违反 {bad} 块")
    ok("最小的 dist/(η·diam) ≥ 1", worst >= 1.0 - 1e-12, f"{worst:.3f}")
    print(f"  [info] 最小的 dist/(η·diam) = {worst:.3f}(≥1 说明判据成立)")

    diag = [b for b in h.blocks if np.array_equal(b.rows, b.cols)]
    ok("对角块存在且全部是 dense", len(diag) > 0 and all(b.kind == "dense" for b in diag),
       f"{len(diag)} 块")

    # 判据本身的小单元测试:同一簇不可容许;球相交不可容许;两个远点可容许;
    # **不同对象但索引范围重叠**必须不可容许(旧版 `a is b` 拦不住这种情况)
    a1 = Cluster(0, 1, 0, np.zeros(2), 0.0)
    b1 = Cluster(1, 2, 0, np.array([10.0, 0.0]), 0.0)
    near = Cluster(2, 3, 0, np.array([0.1, 0.0]), 0.5)
    fake = Cluster(0, 4, 0, np.array([100.0, 0.0]), 0.1)   # 与 a1 范围重叠(0..4 vs 0..1)
    ok("两个相距很远的单点簇可容许", admissible(a1, b1, 2.0))
    ok("同一簇不可容许", not admissible(a1, a1, 2.0))
    ok("包围球相交不可容许", not admissible(a1, near, 2.0))
    ok("不同对象但索引范围重叠 -> 不可容许", not admissible(a1, fake, 2.0))


# ============================================================================
# ③ matvec 精度(验收)
# ============================================================================
def section_matvec(geom, z, tree) -> tuple[HMatrix, float]:
    print("\n[③ matvec 精度(台账验收:ε=1e-6 时相对误差 < 1e-6)]")
    h = build_hmatrix(tree, dense_provider(z), eta=2.0, eps=1e-6)
    rng = np.random.default_rng(20261124)
    errs = []
    for i in range(3):
        x = rng.standard_normal(z.shape[0]) + 1j * rng.standard_normal(z.shape[0])
        errs.append(matvec_err(h, z, x))
    report("3 组随机复向量的最大相对误差", max(errs), 1e-6)
    info("每组误差", float(max(errs)), f"({', '.join('%.2e' % e for e in errs)})")

    n = z.shape[0]
    # x 口径不能只挑"好方向":ones / ±1 / 实高斯 也必须是断言(H1)
    report("全 1 向量的相对误差", matvec_err(h, z, np.ones(n)), 1e-6)
    report("交替 ±1 向量的相对误差", matvec_err(h, z, (-1.0) ** np.arange(n)), 1e-6)
    report("实高斯向量的相对误差",
           matvec_err(h, z, np.random.default_rng(5).standard_normal(n)), 1e-6)

    # x 无关的判据:逐列(坐标基 e_j)的最坏相对误差 —— 不依赖随机 x 的运气
    d = h.to_dense() - z
    col = np.linalg.norm(d, axis=0) / np.linalg.norm(z, axis=0)
    report("全部 N 个坐标基 e_j 的最坏相对误差", float(col.max()), 1e-6,
           note=f"(j={int(np.argmax(col))})")

    ok("存在低秩块", any(b.kind == "lowrank" for b in h.blocks), kind="base")
    st = h.storage()
    ok("块级 ACA 残差都 ≤ eps", st["max_block_residual"] <= 1e-6 * (1 + 1e-6),
       f"max={st['max_block_residual']:.2e}")
    return h, max(errs)


# ============================================================================
# ④ eps 真的在控制误差
# ============================================================================
def section_eps(z, tree) -> None:
    print("\n[④ eps 与误差:松 eps 必须更差;紧 eps 必须更好]")
    rng = np.random.default_rng(7)
    x = rng.standard_normal(z.shape[0]) + 1j * rng.standard_normal(z.shape[0])
    e_loose = matvec_err(build_hmatrix(tree, dense_provider(z), eps=1e-3), z, x)
    e_mid = matvec_err(build_hmatrix(tree, dense_provider(z), eps=1e-6), z, x)
    e_tight = matvec_err(build_hmatrix(tree, dense_provider(z), eps=1e-9), z, x)
    ok("eps=1e-3 时误差 ≤ 1e-3", e_loose <= 1e-3, f"{e_loose:.2e}")
    ok("eps 收紧:err(1e-3) > 100·err(1e-6)", e_loose > 100.0 * e_mid,
       f"{e_loose:.2e} vs {e_mid:.2e}")
    ok("eps=1e-9 时误差 ≤ 1e-8", e_tight <= 1e-8, f"{e_tight:.2e}")
    ok("更紧的 eps 误差更小", e_tight < e_mid < e_loose,
       f"{e_tight:.2e} < {e_mid:.2e} < {e_loose:.2e}")

    h_all = build_hmatrix(tree, dense_provider(z), eta=1e9, eps=1e-6)
    st = h_all.storage()
    ok("eta 极大时无低秩块、全稠密", st["lowrank_blocks"] == 0
       and st["dense_entries"] == z.shape[0] ** 2)
    ok("eta 极大时 compression 恰为 1.0", st["compression_vs_dense"] == 1.0,
       f"{st['compression_vs_dense']}")
    ok("eta 极大时 matvec 与 Z 相同(≤1e-13)",
       matvec_err(h_all, z, x) <= 1e-13, f"{matvec_err(h_all, z, x):.2e}")

    # max_rank 是公开参数,必须覆盖:限秩会**静默**破坏 eps 契约,但必须能被检出
    st5 = build_hmatrix(tree, dense_provider(z), eps=1e-6, max_rank=5).storage()
    ok("max_rank=5 时无未收敛块(本矩阵秩≤5)", st5["unconverged_blocks"] == 0,
       f"{st5['unconverged_blocks']}")
    for r, floor in ((3, 1e-5), (1, 1e-2)):
        h_r = build_hmatrix(tree, dense_provider(z), eps=1e-6, max_rank=r)
        st_r = h_r.storage()
        e_r = matvec_err(h_r, z, x)
        ok(f"max_rank={r}: 出现未收敛块(不是静默)", st_r["unconverged_blocks"] > 0,
           f"{st_r['unconverged_blocks']} 块")
        ok(f"max_rank={r}: matvec 误差 >{floor:g}", e_r > floor, f"{e_r:.2e}")

    # 4.4 需要**逐块**秩上限(NN 按块预测):回调形式必须与整数形式一致、可逐块生效
    h_cb = build_hmatrix(tree, dense_provider(z), eps=1e-6, max_rank=lambda r, c: 3)
    st_cb = h_cb.storage()
    ok("callable max_rank=3 与 int 3 的 max_rank 相同",
       st_cb["max_rank"] == 3, f"{st_cb['max_rank']}")
    ok("callable max_rank=3 时块秩都 ≤3",
       all(b.kind != "lowrank" or b.rank <= 3 for b in h_cb.blocks))
    # 逐块不同上限:交替给 2/5(按访问顺序,确定)
    cap_map = {}

    def cap_fn(rows, cols):
        cap = 2 if len(cap_map) % 2 == 0 else 5
        cap_map[(rows.tobytes(), cols.tobytes())] = cap
        return cap

    h_cb2 = build_hmatrix(tree, dense_provider(z), eps=1e-6, max_rank=cap_fn)
    used = sorted(set(cap_map.values()))
    ok("逐块回调:两种上限都被用到", used == [2, 5], f"{used}")
    ok("逐块回调:每块秩 ≤ 自己的上限",
       all(b.kind != "lowrank" or b.rank <= cap_map[(b.rows.tobytes(), b.cols.tobytes())]
           for b in h_cb2.blocks))
    ok("逐块回调:cap=5 的块没被一起截到 2(存在秩 >2 的块)",
       any(b.kind == "lowrank" and b.rank > 2 for b in h_cb2.blocks))
    # 回调返回 None = 不设上限(回到 eps 自适应)
    h_none = build_hmatrix(tree, dense_provider(z), eps=1e-6, max_rank=lambda r, c: None)
    ok("回调返回 None 时 max_rank 回到自适应(≥ 限秩 3 的秩)",
       h_none.storage()["max_rank"] >= st_cb["max_rank"])
    for label, fn in (
        ("回调返回 0 -> ValueError",
         lambda: build_hmatrix(tree, dense_provider(z), eps=1e-6, max_rank=lambda r, c: 0)),
        ("max_rank 传非法类型 -> ValueError",
         lambda: build_hmatrix(tree, dense_provider(z), eps=1e-6, max_rank="3")),
    ):
        try:
            fn()
            good = False
        except ValueError:
            good = True
        ok(label, good)


# ============================================================================
# ⑤ 存储统计
# ============================================================================
def section_storage(h: HMatrix, z: np.ndarray) -> None:
    print("\n[⑤ 存储统计:必须与块列表独立重算一致]")
    st = h.storage()
    n = z.shape[0]
    dense_entries = sum(b.rows.size * b.cols.size for b in h.blocks if b.kind == "dense")
    low_entries = sum(b.rank * (b.rows.size + b.cols.size) for b in h.blocks if b.kind == "lowrank")
    ranks = [b.rank for b in h.blocks if b.kind == "lowrank"]
    ok("total = dense + lowrank", st["total_entries"] == dense_entries + low_entries)
    ok("dense_entries 独立重算一致", st["dense_entries"] == dense_entries)
    ok("lowrank_entries 独立重算一致", st["lowrank_entries"] == low_entries)
    ok("compression = N²/total 独立重算一致",
       abs(st["compression_vs_dense"] - n**2 / st["total_entries"]) < 1e-12)
    ok("块数 = dense_blocks + lowrank_blocks",
       len(h.blocks) == st["dense_blocks"] + st["lowrank_blocks"])
    ok("max_rank / median_rank 与块列表一致",
       st["max_rank"] == max(ranks) and abs(st["median_rank"] - float(np.median(ranks))) < 1e-12)
    ok("unconverged_blocks = 0(eps=1e-6 且不限秩)", st["unconverged_blocks"] == 0,
       f"{st['unconverged_blocks']}")
    index_entries = sum(b.rows.size + b.cols.size for b in h.blocks)
    ok("index_entries 独立重算一致", st["index_entries"] == index_entries)
    ok("compression_bytes 独立重算一致",
       abs(st["compression_bytes"]
           - n * n * 16 / (st["total_entries"] * 16 + index_entries * 8)) < 1e-12)
    # 验收配置 N=1600 也要直接验一次分块覆盖(L3)
    cnt = cover_count(h)
    ok("N=1600(验收配置):每个元素恰好覆盖 1 次",
       bool(np.all(cnt == 1)), f"min={cnt.min()} max={cnt.max()}")
    del cnt
    ok("N=1600 时压缩率 > 3×", st["compression_vs_dense"] > 3.0,
       f"{st['compression_vs_dense']:.2f}×")
    info("存储统计", st["compression_vs_dense"],
         f"dense {st['dense_blocks']} 块 / lowrank {st['lowrank_blocks']} 块, max_rank {st['max_rank']}")

    # 导出的 block_ranks() 是 E3/E5 的入口(D22:导出量必须有判据)
    br = h.block_ranks()
    low = [b for b in h.blocks if b.kind == "lowrank"]
    ok("block_ranks() 条数 = lowrank 块数", len(br) == len(low))
    ok("block_ranks() 的 (m,n,rank,residual) 与块字段一致",
       all(m == b.rows.size and n_ == b.cols.size and r == b.rank
           and res == b.residual for (m, n_, r, res), b in zip(br, low)))
    ok("HMatrix.dtype = complex128", h.dtype == np.complex128, f"{h.dtype}")

    d = h.to_dense()
    report("to_dense 的 Frobenius 相对误差",
           float(np.linalg.norm(d - z) / np.linalg.norm(z)), 1e-6)


# ============================================================================
# ⑥ 边界与输入校验
# ============================================================================
def section_edges() -> None:
    print("\n[⑥ 边界与输入校验]")
    # N < leaf -> 单叶子 -> 全稠密,matvec 精确
    n = 50
    geom = circle_geometry(5.0, n)
    z = assemble_impedance(1.0, geom)
    tree = build_cluster_tree(geom, leaf_size=100)
    h = build_hmatrix(tree, dense_provider(z), eta=2.0, eps=1e-6)
    st = h.storage()
    ok("N<leaf: 只有一个块且为 dense", len(h.blocks) == 1 and h.blocks[0].kind == "dense")
    ok("N<leaf: total_entries = N²", st["total_entries"] == n * n)
    x = np.arange(n, dtype=float) + 1j
    ok("N<leaf: matvec 精确(≤1e-14)",
       float(np.linalg.norm(h.matvec(x) - z @ x) / np.linalg.norm(z @ x)) <= 1e-14)

    # N=1(用构造的点集,circle_geometry 最少要 3 段)
    tree1 = build_cluster_tree(np.array([[1.0, 0.0]]), leaf_size=1)
    z1 = np.array([[2.0 + 1j]])
    h1 = build_hmatrix(tree1, dense_provider(z1))
    ok("N=1: 1×1 dense,matvec 精确",
       len(h1.blocks) == 1 and np.allclose(h1.matvec(np.array([2.0 + 1j])), z1 @ np.array([2.0 + 1j])))

    # 参数校验
    geom2 = circle_geometry(5.0, 20)
    z2 = assemble_impedance(1.0, geom2)
    t2 = build_cluster_tree(geom2, leaf_size=4)
    for label, fn in (
        ("eta<=0 -> ValueError", lambda: build_hmatrix(t2, dense_provider(z2), eta=0.0)),
        ("eps<0 -> ValueError", lambda: build_hmatrix(t2, dense_provider(z2), eps=-1e-6)),
        ("eps>=1 -> ValueError", lambda: build_hmatrix(t2, dense_provider(z2), eps=1.0)),
    ):
        try:
            fn()
            good = False
        except ValueError:
            good = True
        ok(label, good)

    h3 = build_hmatrix(t2, dense_provider(z2), eps=1e-6)
    try:
        h3.matvec(np.zeros((3, 3)))
        good = False
    except ValueError:
        good = True
    ok("x 形状错 -> ValueError", good)

    # 坏 provider:形状不对必须在 build 时被拒(而不是等 to_dense 静默广播)
    def bad_provider(rows, cols):
        return np.zeros((1, 1), dtype=complex)

    try:
        build_hmatrix(t2, bad_provider, eps=1e-6)
        good = False
    except ValueError:
        good = True
    ok("get_block 形状不对 -> ValueError", good)

    for label, fn in (
        ("eta=nan -> ValueError", lambda: build_hmatrix(t2, dense_provider(z2), eta=float("nan"))),
        ("eta=inf -> ValueError", lambda: build_hmatrix(t2, dense_provider(z2), eta=float("inf"))),
        ("eps=nan -> ValueError", lambda: build_hmatrix(t2, dense_provider(z2), eps=float("nan"))),
    ):
        try:
            fn()
            good = False
        except ValueError:
            good = True
        ok(label, good)

    h_small = build_hmatrix(t2, dense_provider(z2), eps=1e-6)
    try:
        h_small.to_dense(max_entries=10)
        good = False
    except ValueError:
        good = True
    ok("to_dense 超 max_entries -> ValueError", good)

    # 异构 dtype:把全部稠密块改成 real、再把**最后一块**改成 complex ->
    # dtype 必须提升(取首块的实现会在这里撒谎)
    h_mix = build_hmatrix(t2, dense_provider(z2), eps=1e-6)
    for b in h_mix.blocks:
        if b.kind == "dense":
            b.dense = b.dense.real
    h_mix.blocks[-1].dense = h_mix.blocks[-1].dense.astype(np.complex128)
    ok("异构块 dtype -> HMatrix.dtype 提升为 complex128",
       h_mix.dtype == np.complex128, f"{h_mix.dtype}")

    # 空块列表:手工构造也必须被拒(否则 matvec 静默返回全零)
    try:
        HMatrix(t2, [], 2.0, 1e-6)
        good = False
    except ValueError:
        good = True
    ok("空 blocks 列表 -> ValueError", good)

    # 确定性 + provider 调用次数
    calls = {"n": 0}
    base = dense_provider(z2)

    def counting(rows, cols):
        calls["n"] += 1
        return base(rows, cols)

    h4 = build_hmatrix(t2, counting, eps=1e-6)
    h5 = build_hmatrix(t2, dense_provider(z2), eps=1e-6)
    ok("每次 get_block 恰好调用一次", calls["n"] == len(h4.blocks), f"{calls['n']} vs {len(h4.blocks)}")
    ok("两次构建逐块相同(确定性)",
       len(h4.blocks) == len(h5.blocks)
       and all(np.array_equal(a.rows, b.rows) and np.array_equal(a.cols, b.cols)
               and a.kind == b.kind and a.rank == b.rank
               for a, b in zip(h4.blocks, h5.blocks)))
    ok("块 dtype = complex128", all((b.dense if b.kind == "dense" else b.u).dtype == np.complex128
                                   for b in h3.blocks))


# ============================================================================
# ⑦ 反例:判据本身必须有鉴别力(D14)
# ============================================================================
def section_counterexamples(h: HMatrix, z: np.ndarray) -> None:
    print("\n[⑦ 反例(证明判据会红)]")
    h_missing = copy.deepcopy(h)
    h_missing.blocks = h_missing.blocks[:-1]
    cnt = cover_count(h_missing)
    ok("删掉一个块 -> 分块判据必须红", not np.all(cnt == 1),
       f"min={cnt.min()} max={cnt.max()}", kind="meta")

    h_t = copy.deepcopy(h)
    dense_blocks = sorted([b for b in h_t.blocks if b.kind == "dense"],
                          key=lambda b: -b.dense.size)
    dense_blocks[0].dense = dense_blocks[0].dense * 2.0
    rng = np.random.default_rng(3)
    x = rng.standard_normal(z.shape[0]) + 1j * rng.standard_normal(z.shape[0])
    e = matvec_err(h_t, z, x)
    ok("把最大稠密块乘 2 -> matvec 误差必须明显变大(>1e-3)", e > 1e-3, f"{e:.2e}",
       kind="meta")
    # 注:转置这一块反而几乎看不出来 —— 近场块本身近似对称(实测误差 1.9e-07),
    # 所以"块被转置"不能当反例;用乘 2 才是真正可检的扰动。


def main() -> int:
    print("=" * 78)
    print("3.3 自检:H 矩阵(src/hmatrix.py)")
    print("=" * 78)
    section_partition()

    n = 1600
    geom = circle_geometry(5.0, n)
    z = assemble_impedance(1.0, geom)
    tree = build_cluster_tree(geom, leaf_size=32)
    h = build_hmatrix(tree, dense_provider(z), eta=2.0, eps=1e-6)
    section_admissibility(geom, h)
    h2, _ = section_matvec(geom, z, tree)
    section_eps(z, tree)
    section_storage(h2, z)
    section_edges()
    section_counterexamples(h2, z)

    print("\n" + "=" * 78)
    total = sum(COUNTS.values())
    if failures:
        print(f"结果:FAIL({len(failures)} 项)-> {failures}")
        print(f"计数:{total} = {COUNTS['disc']} 有鉴别力 + {COUNTS['base']} 基线"
              f" + {COUNTS['meta']} 元测试")
        return 1
    print(f"结果:PASS —— {total} 项 = {COUNTS['disc']} 有鉴别力 + {COUNTS['base']} 基线"
          f" + {COUNTS['meta']} 元测试")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
