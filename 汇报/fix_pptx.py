# -*- coding: utf-8 -*-
"""修版：封面色带/标题、若干图注与表格位置。"""
import io
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "汇报" / "build_pptx.py"
t = io.open(P, encoding="utf-8").read()


def rep(old, new):
    global t
    assert old in t, "NOT FOUND: " + old[:60]
    t = t.replace(old, new, 1)


# 封面：色带加高、标题下移缩号
rep('bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(2.05))',
    'bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(2.55))')
rep('txbox(s, 0.8, 0.45, 11.7, 0.6, "《微分方程》课程论文 · 选题汇报"',
    'txbox(s, 0.8, 0.38, 11.7, 0.5, "《微分方程》课程论文 · 选题汇报"')
rep('txbox(s, 0.8, 1.05, 11.7, 0.9, "基于快速矩阵分解与神经网络的\\n二维电磁积分散射问题求解",\n'
    '      size=34, bold=True, color=WHITE, line_spacing=1.05)',
    'txbox(s, 0.8, 0.95, 11.9, 1.35, "基于快速矩阵分解与神经网络的\\n二维电磁积分散射问题求解",\n'
    '      size=31, bold=True, color=WHITE, line_spacing=1.08)')
rep('txbox(s, 0.8, 3.05, 11.5, 0.5, "选题动机 · 数据准备 · 原理调研 · 复现进展"',
    'txbox(s, 0.8, 3.30, 11.5, 0.5, "选题动机 · 数据准备 · 原理调研 · 复现进展"')
rep('txbox(s, 0.8, 4.15, 11.5, 1.6,', 'txbox(s, 0.8, 4.30, 11.5, 1.6,')

# 第 5 页：图缩小、上移
rep('image(s, FIG / "exp10_hmatrix_scaling.png", 1.35, 4.15, width=10.6)',
    'image(s, FIG / "exp10_hmatrix_scaling.png", 1.95, 4.05, width=9.4)')
rep('txbox(s, 1.35, 6.55, 10.6, 0.35,', 'txbox(s, 1.95, 6.55, 9.4, 0.35,')

# 第 6 页：表格上移、行高缩小；注避免压页脚
rep('table(s, data, 0.65, 5.75, 11.9, 0.30, [2.4, 4.4, 2.5, 2.6], font_size=12)',
    'table(s, data, 0.65, 5.50, 11.9, 0.27, [2.4, 4.4, 2.5, 2.6], font_size=12)')
rep('txbox(s, 0.65, 7.05, 11.9, 0.3,\n      "1-NN 的 MAE/exact 更好，但低估率过不了 2% 约束；NN 是唯一同时满足约束的。",\n'
    '      size=10.5, color=GRAY)',
    'txbox(s, 0.65, 6.60, 11.9, 0.5,\n      "1-NN 的 MAE/exact 更好，但低估率过不了 2% 约束；NN 是唯一同时满足约束的。",\n'
    '      size=10.5, color=GRAY)')

# 第 7 页：图缩小、图注上移
rep('image(s, FIG / "exp04_block_rank_vs_ka_full.png", 1.15, 3.65, width=11.0)',
    'image(s, FIG / "exp04_block_rank_vs_ka_full.png", 1.55, 3.45, width=10.2)')
rep('txbox(s, 1.15, 6.55, 11.0, 0.35,', 'txbox(s, 1.55, 6.50, 10.2, 0.35,')

# 第 9 页：图注贴近图
rep('txbox(s, 7.95, 5.75, 5.1, 0.6, "误差 vs 构建时间（左）与误差 vs 存储（右）", size=10,',
    'txbox(s, 7.95, 3.05, 5.1, 0.4, "误差 vs 构建时间（左）与误差 vs 存储（右）", size=10,')

io.open(P, "w", encoding="utf-8").write(t)
print("build script patched")
