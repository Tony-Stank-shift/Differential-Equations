# -*- coding: utf-8 -*-
"""生成《选题汇报》PPT（12 页，16:9）。"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
OUT = ROOT / "汇报" / "选题汇报.pptx"

NAVY = RGBColor(0x1F, 0x38, 0x64)
ORANGE = RGBColor(0xC5, 0x5A, 0x11)
GRAY = RGBColor(0x59, 0x59, 0x59)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_slide():
    return prs.slides.add_slide(BLANK)


def txbox(slide, left, top, width, height, text, size=20, bold=False, color=NAVY,
          align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.15):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
    return box


def title(slide, text, sub=None):
    txbox(slide, 0.55, 0.30, 12.2, 0.75, text, size=30, bold=True, color=NAVY)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.10),
                                 Inches(0.55), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    if sub:
        txbox(slide, 0.55, 1.18, 12.2, 0.4, sub, size=14, color=GRAY)


def bullets(slide, items, left=0.65, top=1.55, width=12.0, height=5.4, size=19,
            color=RGBColor(0x26, 0x26, 0x26), gap=8):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.18
        r = p.add_run()
        r.text = "•  " + item
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return box


def footer(slide, n):
    txbox(slide, 0.55, 7.10, 8.5, 0.3,
          "基于快速矩阵分解与神经网络的二维电磁积分散射问题求解", size=9, color=GRAY)
    txbox(slide, 12.25, 7.10, 0.6, 0.3, str(n), size=9, color=GRAY, align=PP_ALIGN.RIGHT)


def image(slide, path, left, top, width=None, height=None):
    kw = {}
    if width:
        kw["width"] = Inches(width)
    if height:
        kw["height"] = Inches(height)
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top), **kw)


def table(slide, data, left, top, width, row_h, col_widths, font_size=14, header=True):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width),
                                   Inches(row_h * rows))
    tbl = shape.table
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = Inches(w)
    for i in range(rows):
        for j in range(cols):
            cell = tbl.cell(i, j)
            cell.text = str(data[i][j])
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.name = FONT
                    r.font.size = Pt(font_size)
                    r.font.color.rgb = WHITE if (header and i == 0) else RGBColor(0x26, 0x26, 0x26)
                    r.font.bold = header and i == 0
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if (header and i == 0) else (
                LIGHT if i % 2 == 0 else WHITE)
    return shape


# ---------------------------------------------------------------- S1 封面
s = add_slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(2.55))
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
txbox(s, 0.8, 0.38, 11.7, 0.5, "《微分方程》课程论文 · 选题汇报", size=16,
      color=RGBColor(0xD9, 0xE2, 0xF3))
txbox(s, 0.8, 0.95, 11.9, 1.35, "基于快速矩阵分解与神经网络的\n二维电磁积分散射问题求解",
      size=31, bold=True, color=WHITE, line_spacing=1.08)
txbox(s, 0.8, 3.30, 11.5, 0.5, "选题动机 · 数据准备 · 原理调研 · 复现进展", size=22,
      color=ORANGE)
txbox(s, 0.8, 4.30, 11.5, 1.6,
      "汇报人：黄锦添（25121605）\n上海大学 未来技术学院 · 人工智能专业\n2026 年 12 月 9 日",
      size=18, color=GRAY, line_spacing=1.35)
txbox(s, 0.8, 6.55, 11.5, 0.4, "代码与实验：github.com/Tony-Stank-shift/Differential-Equations",
      size=12, color=GRAY)
footer(s, 1)

# ---------------------------------------------------------------- S2 选题动机
s = add_slide()
title(s, "选题动机", "题目要求：快速矩阵分解 + 神经网络，缺一不可")
bullets(s, [
    "题目出自课程「AI 方法课题」：用快速矩阵分解 + 设计 NN，求解二维电磁积分散射",
    "痛点：MoM 离散出稠密 Z —— 存储 O(N²)、求解 O(N³)；本机 N=11,600 峰值 4.1 GiB，内存墙 N≈1.2×10⁴",
    "机会：远场块低秩；块秩由几何（距离、夹角、电尺寸）决定 ⇒ 用 NN 预测秩，跳过逐块 ACA 搜索",
    "定位：NN 只替换求解器里的一个离散决策（秩），误差可界定、能与 ACA 做等存储对比",
], size=18, top=1.55, height=3.0)
# 三个问题盒子
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(4.75),
                         Inches(12.0), Inches(1.85))
box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.color.rgb = ORANGE
txbox(s, 0.95, 4.90, 11.5, 0.4, "要回答的三个问题", size=17, bold=True, color=ORANGE)
txbox(s, 0.95, 5.35, 11.4, 1.1,
      "(i) 块秩随电尺寸怎么变、哪里失效    (ii) 纯几何特征能预测到什么水平    (iii) 与固定秩、ACA 的真实位置",
      size=17, color=RGBColor(0x26, 0x26, 0x26))
footer(s, 2)

# ---------------------------------------------------------------- S3 技术路线
s = add_slide()
title(s, "技术路线：一条可验证的管线")
steps = [
    ("EFIE / MoM", "脉冲基 + 点匹配\n稠密 Z"),
    ("聚类 + 可容许块", "η=2\n树状分块"),
    ("ACA / H 矩阵", "基线：块级 ε\n自适应秩"),
    ("数据准备", "SVD 数值秩标签\n15 个几何特征"),
    ("NN 预测秩", "MLP + 非对称损失\n验证集校准"),
    ("端到端对比", "固定秩 vs ACA vs NN\n误差-存储"),
]
x0, y0, w, h, gap = 0.55, 2.05, 1.86, 1.55, 0.28
for i, (head, body) in enumerate(steps):
    x = x0 + i * (w + gap)
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y0),
                             Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = NAVY if i in (0, 5) else LIGHT
    box.line.color.rgb = NAVY
    txbox(s, x + 0.08, y0 + 0.12, w - 0.16, 0.45, head, size=13,
          bold=True, color=WHITE if i in (0, 5) else NAVY)
    txbox(s, x + 0.08, y0 + 0.60, w - 0.16, 0.85, body, size=10.5,
          color=WHITE if i in (0, 5) else GRAY)
    if i < len(steps) - 1:
        arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + w + 0.03),
                                   Inches(y0 + h / 2 - 0.10), Inches(gap - 0.06), Inches(0.20))
        arrow.fill.solid(); arrow.fill.fore_color.rgb = ORANGE; arrow.line.fill.background()
txbox(s, 0.55, 3.95, 12.2, 0.4, "每一步都有独立的正确性验证，避免“端到端蒙对”", size=14, color=GRAY)
bullets(s, [
    "E1：MoM 对 Mie 解析解（O(h²)）；E2：稠密时间/内存；E3/E4：ACA 压缩与 H 扩展性",
    "E5：块秩随 ka 的定量边界；E6：三种方法在同一误差/存储口径下对比（含 OOD 稳健性）",
    "所有数字可追溯到仓库原始数据；固定随机种子；关键结果做了独立复核",
], size=15, top=4.45, height=2.3,
   color=RGBColor(0x26, 0x26, 0x26))
footer(s, 3)

# ---------------------------------------------------------------- S4 原理调研 1
s = add_slide()
title(s, "原理调研 ①：EFIE / MoM 与 Mie 验证")
bullets(s, [
    "二维 TM、PEC 圆柱；约定 e^{+jωt}、G=(j/4)H₀⁽²⁾、(∇²+k²)G=+δ；取归一化电流 J=η₀J_z",
    "脉冲基 + 点匹配：Z_mn = (k/4)∫H₀⁽²⁾ dl′，V_m = exp(+jk(x cosθ+y sinθ))；自作用项做奇异积分",
    "用 Mie 级数验证：电流误差按 O(h²) 收敛，三个误差比 3.973 / 3.987 / 3.994",
    "ka=5、N=400：电流相对误差 1.96×10⁻⁴；远场误差 2.3×10⁻⁵（ka=1）/ 1.2×10⁻⁴（ka=5）",
    "另用光学定理、能流守恒交叉验证；已知内部共振区（ka≈19.995）精度下降，如实标注",
], size=18, top=1.55, height=4.2)
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(5.95),
                         Inches(12.0), Inches(0.85))
box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.color.rgb = ORANGE
txbox(s, 0.95, 6.10, 11.4, 0.55,
      "这一步决定“后面的误差能不能归因于压缩”——离散格式必须自己先站得住。",
      size=16, bold=True, color=NAVY)
footer(s, 4)

# ---------------------------------------------------------------- S5 原理调研 2
s = add_slide()
title(s, "原理调研 ②：ACA 与 H 矩阵")
bullets(s, [
    "可容许性：dist ≥ η·max(diam)，η=2；部分主元 ACA 逐层构造，残差 ≤ ε 停（含回退）",
    "H 矩阵：可容许块存低秩因子，其余存稠密 ⇒ 存储与 matvec 近线性",
    "实测（N=3200、ε=10⁻⁶）：压缩 6.9×、最大块秩 9–10、未收敛块 0",
    "另一个容易忽略的坑：块级 ε 不保证全局 ε —— 均值误差 0.29–0.48ε，最大 0.64–1.24ε",
], size=17, top=1.55, height=2.6)
image(s, FIG / "exp10_hmatrix_scaling.png", 2.60, 3.85, width=8.1)

footer(s, 5)

# ---------------------------------------------------------------- S6 数据准备
s = add_slide()
title(s, "数据准备：把“块秩”做成可学习的数据集")
bullets(s, [
    "自建数据：对 (N, leaf, ka) 组合装配 Z → 聚类分块 → 每块 SVD → 标签 = 数值秩（ε=10⁻⁶）",
    "网格：N∈{400,800,1600} × leaf∈{8,16,32} × ka∈{2,…,100}",
    "规模：41,008 行 → 去转置/旋转/同组重复后 20,504 个独立块、1,968 个等价类、246 个连通分量",
    "特征：15 个纯几何量（块尺寸、电尺寸、簇半径、中心距、最近距、夹角），不读块内数值",
    "防泄漏：按 group∪class 的连通分量切分；若只按 group 切，1-NN 可达 99.8%（等于背原题）",
    "训练：MLP 15→64→64→1，非对称 L1（低估×3），6 个种子，验证集校准（低估≤2%）",
], size=15.5, top=1.50, height=4.1)
data = [
    ["指标", "NN（校准后）", "1-NN 基线", "OLS 基线"],
    ["低估率", "0.14–1.96%（中位 1.20%）", "5.36%", "5.43%"],
    ["MAE", "0.161", "0.106", "0.322"],
    ["exact", "83.9%", "89.4%", "68.6%"],
]
table(s, data, 0.65, 5.50, 11.9, 0.27, [2.4, 4.4, 2.5, 2.6], font_size=12)
txbox(s, 0.65, 6.60, 11.9, 0.5,
      "1-NN 的 MAE/exact 更好，但低估率过不了 2% 约束；NN 是唯一同时满足约束的。",
      size=10.5, color=GRAY)
footer(s, 6)

# ---------------------------------------------------------------- S7 秩的规律
s = add_slide()
title(s, "数据告诉我们的第一件事：秩随电尺寸怎么涨")
bullets(s, [
    "N=1600、ε=10⁻⁶、11 个 ka：中位块秩由 4 增到 13；线性拟合 0.0397·ka+5.281（R²=0.979）",
    "sqrt 模型更优（R²=0.9909）；留出 ka=150/200：实测 11.0/13.0，线性外推会高估",
    "固定秩 10 的失效边界：块级首次超 ε 在 ka∈(100,120)（内插 101），全局误差破 10⁻⁶ 在 (120,150)（内插 130）",
], size=16, top=1.55, height=2.1)
image(s, FIG / "exp04_block_rank_vs_ka_full.png", 1.55, 3.45, width=10.2)
txbox(s, 1.55, 6.50, 10.2, 0.35,
      "块秩 vs 电尺寸 ka（左：秩拟合；中：超预算块比例；右：固定秩 10 的 matvec 误差）",
      size=11, color=GRAY, align=PP_ALIGN.CENTER)
footer(s, 7)

# ---------------------------------------------------------------- S8 复现进展
s = add_slide()
title(s, "复现进展：E1–E6 六组实验全部跑通")
data = [
    ["实验", "问题", "关键结果"],
    ["E1", "离散是否正确", "O(h²)；ka=5 电流误差 1.96e-4；远场 2.3e-5"],
    ["E2", "稠密能撑多大", "装配 N^2.11；N=11,600 峰值 4.118 GiB；墙 11,745"],
    ["E3", "块是否低秩", "N=3200 压缩 6.9×、块秩 ≤10、未收敛块 0"],
    ["E4", "H 的扩展性", "存储 N^1.15、matvec N^1.74、构建 N^2.50"],
    ["E5", "秩 vs ka", "中位 4→13；固定秩 10 在 ka≈101 失效"],
    ["E6", "NN 值不值", "紧等存储下优于固定秩；等存储不及 ACA；OOD 不稳"],
]
table(s, data, 0.65, 1.60, 12.0, 0.62, [1.0, 2.6, 8.4], font_size=13)
txbox(s, 0.65, 6.55, 12.0, 0.4,
      "论文终稿 20 页（摘要 + 6 章 + 文献）；关键数字已做独立复核。",
      size=14, color=GRAY)
footer(s, 8)

# ---------------------------------------------------------------- S9 E6 主结果
s = add_slide()
title(s, "端到端主结果：NN 到底赢在哪、输在哪")
data = [
    ["方法（N=1600）", "ka=100 误差 / 条目", "ka=150 误差 / 条目"],
    ["fixed r=8", "2.9e-6 / 813,952", "1.9e-3 / 819,456"],
    ["ACA ε=10⁻⁶", "2.85e-7 / 686,592", "5.1e-6 / 722,048"],
    ["NN m=2", "5.3e-9 / 799,104", "9.5e-7 / 832,768"],
    ["NN m=3", "4.6e-10 / 872,320", "4.2e-8 / 905,984"],
]
table(s, data, 0.55, 1.55, 7.2, 0.50, [2.2, 2.5, 2.5], font_size=11.5)
txbox(s, 0.55, 4.35, 7.3, 2.4,
      "• 紧等存储（r=8，条目多 1.9%）下，NN 比固定秩低约 550 倍\n"
      "• 等存储下 NN 仍不及 ACA：3.63×（ka=100）、18.1×（ka=150）\n"
      "• 但 r=12 多花 15–24% 存储时，在 6/6 个几何上反超 NN\n"
      "⇒ NN 的价值是“免去逐块试选 r”，不是“击败最好的 r”",
      size=13, color=RGBColor(0x26, 0x26, 0x26), line_spacing=1.35)
image(s, FIG / "exp08_endtoend_full.png", 7.95, 1.55, width=5.1)
txbox(s, 0.55, 6.55, 7.3, 0.5,
      "注：误差为压缩算子 matvec 相对误差（H·x vs 稠密 Z·x，7 向量均值），不是求解误差。",
      size=9.5, color=GRAY)
txbox(s, 7.95, 3.45, 5.1, 0.4, "误差 vs 构建时间（左）与误差 vs 存储（右）", size=10,
      color=GRAY, align=PP_ALIGN.CENTER)
footer(s, 9)

# ---------------------------------------------------------------- S10 相关工作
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

# ---------------------------------------------------------------- S11 结论与不足
s = add_slide()
title(s, "结论：一个诚实的边界结论")
bullets(s, [
    "NN 用纯几何预测秩：稳定优于均匀固定秩（紧等存储下约 550×），但等存储下仍不及 ACA",
    "代价与边界：OOD 几何上 3 个种子误差差 24–46 倍，必须带 margin 或在线校验",
    "负结果：NN 预测电流作 GMRES 初值——迭代 21.6→20.6，但 matvec 打平（3 胜 3 负 2 平），无稳定收益",
    "定位：数据集 + 方法学 + 负结果；“免搜索的秩分配器”，不是 ACA 的替代品",
], size=17, top=1.55, height=3.3)
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(5.05),
                         Inches(12.0), Inches(1.75))
box.fill.solid(); box.fill.fore_color.rgb = LIGHT; box.line.color.rgb = NAVY
txbox(s, 0.95, 5.20, 11.4, 0.4, "不足与下一步", size=16, bold=True, color=ORANGE)
txbox(s, 0.95, 5.65, 11.4, 1.05,
      "不足：H 矩阵只有组装+matvec、无迭代求解；单形状/单机；OOD 不稳；测试集仅 49 个分量\n"
      "下一步：H 上 GMRES/BiCGStab → 多形状/更大 N 数据集 → 网络+在线校验 → GPU 推理",
      size=13.5, color=RGBColor(0x26, 0x26, 0x26), line_spacing=1.3)
footer(s, 11)

# ---------------------------------------------------------------- S12 计划
s = add_slide()
title(s, "接下来 4 周的计划（可执行）")
data = [
    ["时间", "任务", "验收口径"],
    ["第 1 周", "H 矩阵上的 GMRES/BiCGStab", "同一 N 下求解时间 vs 稠密；残差收敛曲线"],
    ["第 2 周", "多形状/更大 N 数据集", "椭圆/多体各 ≥2 组；重训并按分量切分评估"],
    ["第 3 周", "网络 + 在线校验", "低置信度回退 ACA；OOD 误差不再爆"],
    ["第 4 周", "论文定稿 + 答辩材料", "20 页终稿；图表/编号/格式检查"],
]
table(s, data, 0.65, 1.60, 12.0, 0.72, [1.6, 4.4, 6.0], font_size=13.5)
txbox(s, 0.65, 5.55, 12.0, 1.0,
      "风险：多形状的块秩分布可能与圆差异大；若 OOD 失败，退回“圆 + 更大 N”并如实写边界。",
      size=14, color=GRAY)
footer(s, 12)

# ---------------------------------------------------------------- S13 谢谢
s = add_slide()
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
txbox(s, 1.0, 2.3, 11.3, 1.0, "谢谢，欢迎批评", size=44, bold=True, color=WHITE)
txbox(s, 1.0, 3.6, 11.3, 0.6, "代码与实验：github.com/Tony-Stank-shift/Differential-Equations",
      size=16, color=RGBColor(0xD9, 0xE2, 0xF3))
txbox(s, 1.0, 4.35, 11.3, 0.6, "论文初稿：论文/main.pdf（20 页）", size=16,
      color=RGBColor(0xD9, 0xE2, 0xF3))
txbox(s, 1.0, 5.9, 11.3, 0.5, "黄锦添 · 25121605 · 上海大学未来技术学院", size=14,
      color=RGBColor(0xB4, 0xC7, 0xE7))

prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
