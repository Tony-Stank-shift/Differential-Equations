# -*- coding: utf-8 -*-
"""第 5 页：去掉图注（图内已有标题），图略放大。"""
import io
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "汇报" / "build_pptx.py"
t = io.open(P, encoding="utf-8").read()
old_img = 'image(s, FIG / "exp10_hmatrix_scaling.png", 2.45, 3.90, width=8.4)'
new_img = 'image(s, FIG / "exp10_hmatrix_scaling.png", 2.60, 3.85, width=8.1)'
assert old_img in t
t = t.replace(old_img, new_img, 1)
old_cap = ('txbox(s, 2.45, 6.95, 8.4, 0.30,\n'
           '      "H 矩阵组装/构建时间（左）与 matvec 时间（右）随 N 的变化；存储 N^1.15、matvec N^1.74",\n'
           '      size=11, color=GRAY, align=PP_ALIGN.CENTER)')
assert old_cap in t, "caption not found"
t = t.replace(old_cap, "", 1)
io.open(P, "w", encoding="utf-8").write(t)
print("slide5 patched")
