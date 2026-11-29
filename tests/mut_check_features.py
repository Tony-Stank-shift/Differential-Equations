# -*- coding: utf-8 -*-
"""4.2 的鉴别力审计：把 src/features.py 逐个改坏，check_features.py 必须变红。

重点防的坏法：
  · 切分退化成"按行随机"（= 4.1 复核抓到的泄漏）；
  · seed 被忽略（不可复现）；
  · 特征类不合并对称副本 / 或者每行都是新类（两个方向都要防）；
  · log 尺度没做（NN 输入量纲爆炸）；
  · 相关性/方差分解返回常数（"能跑就行"）。

判据：每个变异体 exit != 0，且 expect_label 出现在 [FAIL] 行里；基线 exit 0。
运行：python tests/mut_check_features.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
TEST = ROOT / "tests" / "check_features.py"
WORK = ROOT / "_scratch" / "mutcheck_features"
SRC_FILES = ("features.py",)


def prepare(case: str, patch=None) -> Path:
    d = WORK / case
    if d.exists():
        shutil.rmtree(d)
    (d / "src").mkdir(parents=True)
    (d / "tests").mkdir()
    for name in SRC_FILES:
        shutil.copy2(SRC / name, d / "src" / name)
    text = (SRC / "features.py").read_text(encoding="utf-8")
    if patch is not None:
        new = patch(text)
        assert new != text, f"{case}: 变异没生效"
        text = new
    (d / "src" / "features.py").write_text(text, encoding="utf-8")
    shutil.copy2(TEST, d / "tests" / "check_features.py")
    return d


def run(d: Path) -> tuple[int, list[str]]:
    cp = subprocess.run([sys.executable, str(d / "tests" / "check_features.py")],
                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    fails = [ln.strip() for ln in cp.stdout.splitlines() if "[FAIL]" in ln]
    if cp.returncode != 0 and not fails:
        tail = cp.stderr.strip().splitlines()
        fails = ["<无 [FAIL]，疑似 traceback>:" + (tail[-1][:120] if tail else "<无输出>")]
    return cp.returncode, fails


def rep(text: str, old: str, new: str) -> str:
    assert old in text, f"找不到待替换代码:\n{old[:150]}"
    return text.replace(old, new, 1)


CASES = [
    ("MUT_split_by_rows",
     lambda t: rep(t,
                   "    row_split = assign[inverse]\n    return tuple(np.flatnonzero(row_split == k) for k in range(3))",
                   "    perm = np.random.default_rng(0).permutation(n_rows)  # MUTANT: 按行随机\n"
                   "    return (perm[:int(0.7 * n_rows)],\n"
                   "            perm[int(0.7 * n_rows):int(0.85 * n_rows)],\n"
                   "            perm[int(0.85 * n_rows):])"),
     "train/val/test 的 key 集合两两不交"),
    ("MUT_seed_ignored",
     lambda t: rep(t, "    rng = np.random.default_rng(seed)", "    rng = np.random.default_rng(0)  # MUTANT"),
     "换 seed 切分不同"),
    ("MUT_class_no_round",
     lambda t: rep(t, "    F = np.round(canonical_features(features, names), decimals)",
                   "    F = canonical_features(features, names)  # MUTANT: 不舍入"),
     "差异 1e-12 < 1e-9 也同类"),
    ("MUT_class_unique",
     lambda t: rep(t, "    out = np.empty(F.shape[0], dtype=np.int64)\n"
                      "    for i in range(F.shape[0]):\n"
                      "        out[i] = zlib.crc32(F[i].tobytes())",
                   "    out = np.arange(F.shape[0], dtype=np.int64)  # MUTANT: 每行新类"),
     "逐元素相同的行同类"),
    ("MUT_log_off",
     lambda t: rep(t, "                X[:, j] = np.log1p(col)",
                   "                pass  # MUTANT: 不 log"),
     "kL_geo 做了 log1p"),
    ("MUT_pearson_const",
     lambda t: rep(t, '    return {"pearson": float(pr.statistic), "p_pearson": float(pr.pvalue),',
                   '    return {"pearson": 0.0, "p_pearson": 1.0,  # MUTANT'),
     "完美正相关"),
    ("MUT_variance_one",
     lambda t: rep(t, "    return 1.0 - within / total",
                   "    return 1.0  # MUTANT: 永远说组间占满"),
     "单组 -> R²_group = 0"),
    ("MUT_class_no_canonical",
     lambda t: rep(t, "    F = np.round(canonical_features(features, names), decimals)",
                   "    F = np.round(np.asarray(features, dtype=np.float64), decimals)  # MUTANT"),
     "A 与 Aᵀ 规范化后同类"),
    ("MUT_component_group_only",
     lambda t: rep(t, "    for k in keys:\n        first: dict[int, int] = {}",
                   "    for k in keys[:1]:  # MUTANT: 只合并第一把 key\n        first: dict[int, int] = {}"),
     "class 相同的行跨 group 合并"),
]


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    base = prepare("_BASELINE")
    rc, fails = run(base)
    print(f"{'基线(未变异)':<32s} exit={rc} 失败项={fails[:2]}")
    if rc != 0:
        print("!! 基线不过，先修 check_features.py")
        return 1
    bad = []
    for name, patch, label in CASES:
        d = prepare(name, patch)
        rc, fails = run(d)
        hit = any(label in ln for ln in fails)
        print(f"{name:<32s} exit={rc} {'抓到' if rc != 0 and hit else '逃逸'}  {fails[:1]}")
        if not (rc != 0 and hit):
            bad.append(name)
    print()
    if bad:
        print(f"结果: {len(bad)} 个变异体逃逸 -> {bad}")
        return 1
    print(f"结果: 全部通过（{len(CASES)} 个变异体全部被抓；基线 exit 0）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
