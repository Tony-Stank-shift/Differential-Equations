# -*- coding: utf-8 -*-
"""第 9 页补误差口径注，讲稿补一句。"""
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "汇报" / "build_pptx.py"
t = io.open(P, encoding="utf-8").read()

anchor = 'txbox(s, 7.95, 3.45, 5.1, 0.4, "误差 vs 构建时间（左）与误差 vs 存储（右）", size=10,'
assert anchor in t
note = ('txbox(s, 0.55, 6.55, 7.3, 0.5,\n'
        '      "注：误差为压缩算子 matvec 相对误差（H·x vs 稠密 Z·x，7 向量均值），不是求解误差。",\n'
        '      size=9.5, color=GRAY)\n'
        + anchor)
t = t.replace(anchor, note, 1)
io.open(P, "w", encoding="utf-8").write(t)
print("slide9 note added")

M = ROOT / "汇报" / "选题汇报-提纲与讲稿.md"
m = io.open(M, encoding="utf-8").read()
old = "- **E6 主结果**（N=1600，ka=100）："
new = ("- **误差口径**：E6 的\"误差\"是**压缩算子的 matvec 相对误差**（$H x$ vs 稠密 $Z x$，7 向量均值），\n"
       "  不是\"解出电流再算 RCS\"的误差；H 上的迭代求解器未实现（E4 缺口）。\n"
       "- **E6 主结果**（N=1600，ka=100）：")
assert old in m
m = m.replace(old, new, 1)
io.open(M, "w", encoding="utf-8").write(m)
print("md note added")
