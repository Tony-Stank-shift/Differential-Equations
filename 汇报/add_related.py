# -*- coding: utf-8 -*-
"""在 S9 之后插入“相关工作”页，并重排页脚。"""
import io
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "汇报" / "build_pptx.py"
t = io.open(P, encoding="utf-8").read()

anchor = "# ---------------------------------------------------------------- S10 结论与不足"
assert anchor in t

new_slide = r'''# ---------------------------------------------------------------- S10 相关工作
s = add_slide()
title(s, "相关工作：这个想法不算“没人做过”")
bullets(s, [
    "最接近：Molina-Burgués et al., IEEE APWC 2024 —— 随机森林从几何参数预测 CUR 秩，用于 MoM 矩阵压缩；比 ACA 快、误差相当",
    "相邻：NN-MoM 填耦合矩阵（TAP 2004）；DNN 预测宏基函数（AWPL 2021）；DNN+BEM+rMLNCA（ACES 2026，预测串扰而非秩）；ACA-GP（2025，几何选主元但不学习）",
    "我们的差异：ACA/H 矩阵的块级秩、SVD 数值秩标签、纯几何特征、严格等存储对比（含固定秩整条曲线与 r=12 反超）、OOD 稳健性与负结果",
    "检索边界：OpenAlex/网页/会议论文；未覆盖 CNKI 与部分 IEEE 全文 —— “没检索到完全相同”≠“不存在”",
], size=15.5, top=1.55, height=4.9)
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(6.45),
                         Inches(12.0), Inches(0.55))
box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.color.rgb = ORANGE
txbox(s, 0.95, 6.53, 11.4, 0.4,
      "定位：不是“首次”，而是“系统化 + 严格对比 + 边界结论”。",
      size=14, bold=True, color=NAVY)
footer(s, 10)

# ---------------------------------------------------------------- S11 结论与不足'''
t = t.replace(anchor, new_slide, 1)

# 原 S10/S11 的页脚后移
t = t.replace("footer(s, 10)\n\n# ---------------------------------------------------------------- S11 计划",
              "footer(s, 11)\n\n# ---------------------------------------------------------------- S12 计划", 1)
t = t.replace("footer(s, 11)\n\n# ---------------------------------------------------------------- S12 谢谢",
              "footer(s, 12)\n\n# ---------------------------------------------------------------- S13 谢谢", 1)
t = t.replace("# ---------------------------------------------------------------- S12 谢谢",
              "# ---------------------------------------------------------------- S13 谢谢", 1)
io.open(P, "w", encoding="utf-8").write(t)
print("inserted related-work slide")
