# -*- coding: utf-8 -*-
"""3.3 的**鉴别力审计**(元测试):把 src/hmatrix.py 逐个改坏,check_hmatrix.py 必须变红。

为什么这条要进仓库:3.1/3.2 的复核都证明过 —— 判据"存在"不等于"有鉴别力"(D14);
3.2 第 1 轮复核一次就抓到 13 个逃逸变异体。H 矩阵最危险的几类坏法:
    · 可容许判据换成"恒真"—— 近场块被低秩近似,精度崩;
    · 可容许判据换成"恒假"—— 全稠密,压缩率 1.0 但精度看起来完美(最隐蔽);
    · 递归漏掉/重复一块 —— matvec 静默错;
    · eps 被忽略(硬编码容差) —— 验收数字直接崩;
    · 存储统计把低秩块按稠密算 —— "压缩率"变成假账;
    · matvec 只累加实部 —— 复数被洗成实数。

判据:
    · 每个变异体都 **exit != 0**;
    · 若指定 `expect_label`,该标签必须出现在 `[FAIL]` 行里(不许靠 traceback 蒙混);
    · 未变异的基线必须 exit 0。

运行:
    python tests/mut_check_hmatrix.py        # 期望 exit 0(约 4 分钟)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
TEST = ROOT / "tests" / "check_hmatrix.py"
WORK = ROOT / "_scratch" / "mutcheck_hmatrix"

SRC_FILES = ("hmatrix.py", "aca.py", "cluster.py", "mom.py", "quad.py", "green.py")


def _prepare(case: str, patch=None) -> Path:
    d = WORK / case
    if d.exists():
        shutil.rmtree(d)
    (d / "src").mkdir(parents=True)
    (d / "tests").mkdir()
    for name in SRC_FILES:
        shutil.copy2(SRC / name, d / "src" / name)
    text = (SRC / "hmatrix.py").read_text(encoding="utf-8")
    if patch is not None:
        patched = patch(text)
        assert patched != text, f"{case}: 变异没生效(原文不匹配)"
        text = patched
    (d / "src" / "hmatrix.py").write_text(text, encoding="utf-8")
    shutil.copy2(TEST, d / "tests" / "check_hmatrix.py")
    return d


def _run(d: Path) -> tuple[int, list[str]]:
    cp = subprocess.run([sys.executable, str(d / "tests" / "check_hmatrix.py")],
                        capture_output=True, text=True, encoding="utf-8",
                        errors="replace",
                        env={**os.environ, "PYTHONIOENCODING": "utf-8",
                             "PYTHONUTF8": "1"})
    fails = [ln.strip() for ln in cp.stdout.splitlines() if "[FAIL]" in ln]
    if cp.returncode != 0 and not fails:
        tail = cp.stderr.strip().splitlines()
        fails = ["<无 [FAIL] 行,疑似 traceback>:" + (tail[-1][:140] if tail else "<无输出>")]
    return cp.returncode, fails


def _rep(text: str, old: str, new: str) -> str:
    assert old in text, f"找不到待替换代码:\n{old[:160]}"
    return text.replace(old, new, 1)


ADM_BODY = ("    dist_lower = float(np.linalg.norm(a.center - b.center)) - a.radius - b.radius\n"
            "    if dist_lower <= 0.0:\n"
            "        return False\n"
            "    diam = 2.0 * max(a.radius, b.radius)\n"
            "    return dist_lower >= eta * diam")

CASES: list[tuple[str, object, str | None]] = [
    ("MUT_admissible_always", lambda t: _rep(t, ADM_BODY, "    return True  # MUTANT"),
     "所有低秩块都满足真实可容许"),
    ("MUT_admissible_never", lambda t: _rep(t, ADM_BODY, "    return False  # MUTANT"),
     "存在低秩块"),
    ("MUT_drop_block",
     lambda t: _rep(t, "            visit(a.right, b.right)  # type: ignore[arg-type]",
                    "            pass  # MUTANT"),
     "每个元素恰好覆盖 1 次"),
    ("MUT_callable_ignored",
     lambda t: _rep(t, "            cap = max_rank(rows, cols) if callable(max_rank) else max_rank",
                    "            cap = None if callable(max_rank) else max_rank  # MUTANT"),
     "callable max_rank=3 时块秩都 ≤3"),
    ("MUT_duplicate_block",
     lambda t: _rep(t, "            visit(a.left, b.left)   # type: ignore[arg-type]",
                    "            visit(a.left, b.left)  # MUTANT-dup\n"
                    "            visit(a.left, b.left)   # type: ignore[arg-type]"),
     "每个元素恰好覆盖 1 次"),
    ("MUT_eps_ignored",
     lambda t: _rep(t, "            fac = aca_lowrank(blk, tol=eps, max_rank=cap)",
                    "            fac = aca_lowrank(blk, tol=1e-2, max_rank=cap)  # MUTANT"),
     "3 组随机复向量的最大相对误差"),
    ("MUT_matvec_real_only",
     lambda t: _rep(t, "                y[b.rows] += b.u @ (b.v @ xc)",
                    "                y[b.rows] += (b.u @ (b.v @ xc)).real  # MUTANT"),
     "3 组随机复向量的最大相对误差"),
    ("MUT_storage_counts_all_as_dense",
     lambda t: _rep(t, "        dense_entries = sum(b.entries for b in self.blocks if b.kind == \"dense\")",
                    "        dense_entries = sum(b.rows.size * b.cols.size for b in self.blocks)  # MUTANT"),
     "dense_entries 独立重算一致"),
    ("MUT_max_rank_wrong",
     lambda t: _rep(t, '            "max_rank": int(max(ranks)) if ranks else 0,',
                    '            "max_rank": len(ranks),  # MUTANT'),
     "max_rank / median_rank 与块列表一致"),
    ("MUT_to_dense_scaled",
     lambda t: _rep(t, "                out[np.ix_(b.rows, b.cols)] = b.u @ b.v",
                    "                out[np.ix_(b.rows, b.cols)] = (b.u @ b.v) * 1.01  # MUTANT"),
     "to_dense 的 Frobenius 相对误差"),

    # ---- 第 1 轮复核(2026-11-27)抓到/要求补的 4 类 ----
    ("MUT_maxrank_ignored",
     lambda t: _rep(t, "            fac = aca_lowrank(blk, tol=eps, max_rank=cap)",
                    "            fac = aca_lowrank(blk, tol=eps, max_rank=None)  # MUTANT"),
     "max_rank=3: 出现未收敛块"),
    ("MUT_no_block_shape_check",
     lambda t: _rep(t, "        if blk.shape != want:\n"
                       "            raise ValueError(f\"get_block 返回形状 {blk.shape},应为 {want}\")",
                    "        pass  # MUTANT"),
     "get_block 形状不对 -> ValueError"),
    ("MUT_no_empty_guard",
     lambda t: _rep(t, "        if not self.blocks:", "        if False:  # MUTANT"),
     "空 blocks 列表 -> ValueError"),
    ("MUT_dtype_first_block",
     lambda t: _rep(t, "        return np.result_type(*dtypes) if dtypes else np.dtype(np.float64)",
                    "        return self.blocks[0].dense.dtype  # MUTANT"),
     "异构块 dtype -> HMatrix.dtype 提升为 complex128"),
]


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)

    base = _prepare("_BASELINE")
    rc, fails = _run(base)
    print(f"{'基线(未变异)':<38s} exit={rc} 失败项={fails[:3]}")
    if rc != 0:
        print("!! 基线都不过,先修 check_hmatrix.py")
        return 1

    bad: list[str] = []
    for name, patch, label in CASES:
        d = _prepare(name, patch)
        rc, fails = _run(d)
        caught = rc != 0
        hit = (label is None) or any(label in ln for ln in fails)
        print(f"{name:<38s} exit={rc} {'抓到' if caught and hit else '逃逸'}  {fails[:2]}")
        if not (caught and hit):
            bad.append(f"{name}(exit={rc}, 期望标签={label}, 实际={fails[:2]})")

    print()
    if bad:
        print(f"结果: {len(bad)} 个变异体逃逸 -> {bad}")
        return 1
    print(f"结果: 全部通过({len(CASES)} 个变异体全部被抓到;基线 exit 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
