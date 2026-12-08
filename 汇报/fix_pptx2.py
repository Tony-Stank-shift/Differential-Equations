# -*- coding: utf-8 -*-
"""修图尺寸/位置（v2）。"""
import io
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "汇报" / "build_pptx.py"
t = io.open(P, encoding="utf-8").read()

pairs = [
    ('image(s, FIG / "exp10_hmatrix_scaling.png", 1.95, 4.05, width=9.4)',
     'image(s, FIG / "exp10_hmatrix_scaling.png", 2.45, 3.90, width=8.4)'),
    ('txbox(s, 1.95, 6.55, 9.4, 0.35,', 'txbox(s, 2.45, 6.95, 8.4, 0.30,'),
    ('txbox(s, 7.95, 3.05, 5.1, 0.4, "误差 vs 构建时间（左）与误差 vs 存储（右）", size=10,',
     'txbox(s, 7.95, 3.45, 5.1, 0.4, "误差 vs 构建时间（左）与误差 vs 存储（右）", size=10,'),
]
for old, new in pairs:
    assert old in t, "NOT FOUND: " + old[:50]
    t = t.replace(old, new, 1)
io.open(P, "w", encoding="utf-8").write(t)
print("patched v2")
