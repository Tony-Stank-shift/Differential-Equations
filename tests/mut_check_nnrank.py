# -*- coding: utf-8 -*-
"""4.3 的鉴别力审计：把 src/nnrank.py 逐个改坏，check_nnrank.py 必须变红。

重点防的坏法：
  · 非对称损失退化成对称 / 方向写反（低估不再更贵）；
  · 输出截断而不是四舍五入；
  · **低估率方向写反**（这是验收指标，写反最危险）；
  · 校准偏置忽略目标（val 低估率不降）；
  · 不做标准化（MLP 条件数差，训练会崩）；
  · 切分退化成按行随机（泄漏）。

判据：每个变异体 exit != 0 且 expect_label 出现在 [FAIL] 行里；基线 exit 0。
运行：python tests/mut_check_nnrank.py   # 约 2 分钟
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
TEST = ROOT / "tests" / "check_nnrank.py"
WORK = ROOT / "_scratch" / "mutcheck_nnrank"
DATA = ROOT / "results" / "exp05_labels_full.npz"
SRC_FILES = ("nnrank.py", "features.py")


def prepare(case: str, patch=None) -> Path:
    d = WORK / case
    if d.exists():
        shutil.rmtree(d)
    (d / "src").mkdir(parents=True)
    (d / "tests").mkdir()
    (d / "results").mkdir()
    for name in SRC_FILES:
        shutil.copy2(SRC / name, d / "src" / name)
    shutil.copy2(DATA, d / "results" / DATA.name)
    text = (SRC / "nnrank.py").read_text(encoding="utf-8")
    if patch is not None:
        new = patch(text)
        assert new != text, f"{case}: 变异没生效"
        text = new
    (d / "src" / "nnrank.py").write_text(text, encoding="utf-8")
    shutil.copy2(TEST, d / "tests" / "check_nnrank.py")
    return d


def run(d: Path) -> tuple[int, list[str]]:
    cp = subprocess.run([sys.executable, str(d / "tests" / "check_nnrank.py")],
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
    ("MUT_loss_symmetric",
     lambda t: rep(t,
                   "    w = _torch().where(err > 0, _torch().full_like(err, float(under_weight)),\n"
                   "                       _torch().ones_like(err))",
                   "    w = _torch().ones_like(err)  # MUTANT: 对称"),
     "低估 1 秩的损失 = 3× 高估 1 秩"),
    ("MUT_loss_flipped",
     lambda t: rep(t,
                   "    w = _torch().where(err > 0, _torch().full_like(err, float(under_weight)),\n"
                   "                       _torch().ones_like(err))",
                   "    w = _torch().where(err < 0, _torch().full_like(err, float(under_weight)),\n"
                   "                       _torch().ones_like(err))  # MUTANT: 方向反"),
     "低估 1 秩的损失 = 3× 高估 1 秩"),
    ("MUT_truncate",
     lambda t: rep(t, "    return np.rint(pred + bias).astype(np.int64)",
                   "    return (pred + bias).astype(np.int64)  # MUTANT: 截断"),
     "2.6 -> 3"),
    ("MUT_under_rate_flipped",
     lambda t: rep(t, '        "under_rate": float(np.mean(d < 0)),',
                   '        "under_rate": float(np.mean(d > 0)),  # MUTANT: 方向反'),
     "恒低 1 秩：under_rate=1"),
    ("MUT_bias_ignored",
     lambda t: rep(t, "    for b in grid:\n        if evaluate(model, X_va, y_va, bias=float(b))[\"under_rate\"] <= target_under:\n            return float(b)",
                   "    return 0.0  # MUTANT: 不校准"),
     "fit_bias 使 val 低估率 ≤ 1%"),
    ("MUT_no_standardize",
     lambda t: rep(t, "    Xs = (X - mu) / sd",
                   "    Xs = X  # MUTANT: 不标准化"),
     "训练集 X 均值≈0"),
    ("MUT_split_by_rows",
     lambda t: rep(t, "    tr, va, te = split_by_key(comp, seed=seed, fractions=fractions)",
                   "    perm = np.random.default_rng(seed).permutation(len(y))  # MUTANT: 按行切\n"
                   "    n = len(y); tr = perm[:int(0.7 * n)]; va = perm[int(0.7 * n):int(0.85 * n)]; te = perm[int(0.85 * n):]"),
     "切分按分量"),
]


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    base = prepare("_BASELINE")
    rc, fails = run(base)
    print(f"{'基线(未变异)':<30s} exit={rc} 失败项={fails[:2]}")
    if rc != 0:
        print("!! 基线不过，先修 check_nnrank.py")
        return 1
    bad = []
    for name, patch, label in CASES:
        d = prepare(name, patch)
        rc, fails = run(d)
        hit = any(label in ln for ln in fails)
        print(f"{name:<30s} exit={rc} {'抓到' if rc != 0 and hit else '逃逸'}  {fails[:1]}")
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
