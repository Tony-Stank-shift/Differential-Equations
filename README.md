# 二维电磁积分散射问题的快速矩阵分解与神经网络加速

> 《微分方程》课程论文 · 上海大学 · 2026 秋冬

> **📌 给组员（3 分钟任务）**：有一个补测点需要**可用内存 ≥ 8.3 GiB** 的电脑
> （本机 15.38 GiB，关掉所有程序后实测只有 **7.46 GiB**，物理上不够）。
> 详情与完整命令见 **[队友任务-14000补测.md](队友任务-14000补测.md)**；
> 先用 `python experiments/check_mem.py` 判断你的机器行不行。

## 1. 题目

**基于快速矩阵分解算法的电磁积分散射问题的求解**

研究内容:利用快速矩阵分解算法,设计高效的神经网络模型,来求解二维的电磁积分散射问题。

## 2. 技术路线(R2)

```
二维 TM 电磁散射(理想导体 PEC 圆柱)
        │
        ├─ 电场积分方程 EFIE
        │
        ├─ 矩量法 MoM 离散  ──→  稠密阻抗矩阵 Z
        │                              │
        │                              ├─ 基线:直接 LU 求解
        │                              │        O(N^3) 时间 / O(N^2) 内存
        │                              │
        │                              └─ 加速:ACA + H 矩阵
        │                                       近 O(N log N) 时间 / 近 O(N) 内存
        │                                            │
        │                                            └─ 神经网络预测远场块秩
        │                                               免去自适应判秩的迭代开销
        │
        └─ Mie 级数解析解  ──→  正确性验证
```

## 3. 实验清单

| 编号 | 内容 | 目的 | 状态 |
|---|---|---|---|
| E1 | MoM 解 vs Mie 级数解析解 | 正确性验证 | 内容已覆盖（`tests/check_mom.py`），**无独立模块** |
| E2 | 稠密求解时间 / 内存 vs N | 展示 O(N^3) 增长与内存墙 | **时间已完成**（`experiments/exp02_dense_scaling.py`，2026-10-13）；**内存也已完成**（2026-10-19，`results/exp02c_dense_memory.json`） |
| E3 | ACA 块秩特性 | 低秩性的经验证据 | 3.1 聚类 + 3.2 `aca.py` 已完成（87 项）；块秩 vs ka 由 **`exp04`（E5）** 给出 |
| E4 | H 矩阵组装 / 求解时间 vs N | 展示加速效果 | **H 矩阵已完成**（`src/hmatrix.py`，3.3）；`exp04_hmatrix_scaling`（求解时间 vs N）未开始 |
| E5 | 块秩 vs 电尺寸 ka | 找出失效边界 | **已完成**（`exp04`，2026-11-29）：中位秩 4→13；线性 `rank=0.0397·ka+5.281`（R²=0.979），但 **sqrt 更好（R²=0.991）**、线性外推高估；固定秩 10 的块级退化在 ka∈(100,120)、全局 matvec 在 (120,150) |
| E6 | 固定秩 / ACA 自适应 / NN 预测 三方对比 | 端到端收益 | **已完成 + 稳健性**（`exp08` 4.4；`exp09` 多 N×seed：等存储 NN 仍不及 ACA（中位 1.5–18×），N=3200 例外 0.57；NN 对均匀固定秩稳定占优） |

⚠️ **E2 的关键结论（别照着"O(N³)"想当然）**：纯求解的幂律只有在**每 flop 吞吐为常数**时才等于 3。
本机多线程默认下吞吐随 N 从 32 爬到 458 GFLOP/s，拟合出的**有效指数只有 1.69**；
把 `OPENBLAS_NUM_THREADS=1` 钉死后吞吐变成近常数，指数立刻回到 **2.926**。
而且**时间墙在可达 N 上由装配（O(N²)）决定，不是求解**（60 s 预算处装配占 98.8%）。
细节见 `STATE.md` 的 2.1 节与 D28。

⚠️ **E2 内存（2.2，2026-10-19）**：`peak = 72.7 MiB + 32.32·N²`（残差 5.0 MiB，系数/32 = 1.010），
Z 足迹系数 **16.01 B/元**（complex128）；**峰值首次 > 4.0 GB 是实测**：N=11,400 → 4,275 MB。
⚠️ 内存墙必须**按运行时可用量**报：当刻可用 6.20 GiB → **N≈11,690**（真实守卫 `guard_capacity`；拟合口径 11,815 偏松 1.1%），而按总量 15.38 GiB 报会得 20,158（高估 **72.4%**）。
GB(4e9) 与 GiB(4·2^30) 差 7.4%，两个口径必须分开标"实测/外推"（见 D30）：4.0 GB 已实测越过；**4 GiB 仍未实测**（11,400 差 0.47%，补测 N=11,600 需可用 ≥6.13 GiB）。


复现：
```
python experiments/exp02_dense_scaling.py --part time     # 主套件（装配 + 求解）
python experiments/exp02_dense_scaling.py --part solve    # 求解幂律（多线程）
OPENBLAS_NUM_THREADS=1 python experiments/exp02_dense_scaling.py --part solve   # 单线程对照
python experiments/exp02_dense_scaling.py --part memory   # 2.2 内存（2026-10-19 已跑；顶部锚点由内存守卫决定）
python experiments/exp04_block_rank_vs_ka.py              # E5 块秩 vs ka（~9 min）
python experiments/exp05_label_dataset.py                 # 4.1 数据集（~10 min；--verify 复现检查）
python experiments/exp06_features.py                      # 4.2 特征与相关性分析（秒级）
python experiments/exp07_nn_train.py                      # 4.3 网络训练（~1 min）
python experiments/exp08_endtoend.py                      # 4.4 三方端到端（~8 min）
python experiments/exp09_robustness.py                    # 4.4 稳健性（多 N×seed，~15 min）
```

## 4. 环境

任意 Python 3.12(标准安装,已有 numpy / matplotlib / torch):

```
python
```

实测版本:

| 包 | 版本 |
|---|---|
| Python | 3.12.10 |
| numpy | 2.5.1 |
| scipy | 1.18.1 |
| matplotlib | 3.11.1 |
| torch | 2.13.0+cpu |

无 GPU,全部计算走 CPU。

### 补齐依赖

本机已装齐。若在其他机器重建:

```
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
```

### 一键复现

```
python run_all.py
```

### 验证脚本

```
python tests/check_green.py      # 1.1 格林函数
python tests/check_quad.py       # 1.2 奇异积分
python tests/check_mom.py        # 1.3 矩量法(含黄金值 J 与鉴别力 K 判据)
python tests/check_rcs.py        # 1.4 远场 RCS 对 Mie 解析解(含判据 A/M/E/S/R/C 与鉴别力 K)
python tests/check_cluster.py    # 3.1 二叉树聚类(48 项 = 42 鉴别力 + 6 基线)
python tests/mut_check_cluster.py  # 3.1 的鉴别力审计:10 个变异体必须全部变红
python tests/check_aca.py        # 3.2 部分主元 ACA(87 项,全部有鉴别力)
python tests/mut_check_aca.py    # 3.2 的鉴别力审计:20 个变异体必须全部变红
python tests/check_hmatrix.py    # 3.3 H 矩阵组装/matvec(79 项 = 76 鉴别力 + 1 基线 + 2 元测试)
python tests/mut_check_hmatrix.py  # 3.3 的鉴别力审计:14 个变异体必须全部变红
python tests/check_features.py     # 4.2 特征/切分(65 项 = 63 鉴别力 + 2 元测试)
python tests/mut_check_features.py # 4.2 的鉴别力审计:9 个变异体必须全部变红
python tests/check_nnrank.py       # 4.3 网络/损失/校准(33 项 = 27 鉴别力 + 6 基线)
python tests/mut_check_nnrank.py   # 4.3 的鉴别力审计:7 个变异体
```

四套共 **189 项**(green 17 / quad 28 / mom 72 / rcs 72),全部 `exit 0`(2026-10-13 实测;第 12 轮复核把 `check_quad` 的一条"已知事实"从判据降级为 `[info]`,故 29→28)。
**新增第五套 `check_cluster` = 48 项**(42 条有鉴别力 + 6 条基线,2026-10-19)、**第六套 `check_aca` = 87 项**(87 + 0,2026-11-24)、**第七套 `check_hmatrix` = 71 项**(68 + 1 基线 + 2 元测试,2026-11-27);它们不在那 189 项里 —— 几套数字**不要相加后混报**(D24:口径要分开写)。
计数口径见 D24:数字要分开报"有鉴别力的判据"与"恒定 PASS 的冒烟基线"——`check_rcs` 已甄别出 **71 + 1 基线(M4)**,`check_cluster` **42 + 6**,`check_aca` **87 + 0**,`check_hmatrix` **68 + 1 + 2 元测试**;其余三套尚**未逐条甄别**是否有同类基线。
**每个判据都必须能变红**(纪律 D14):`check_*.py` 里的
`K` 组就是"故意做错,必须变红"的孪生反例 —— 一个无论对错都 PASS 的判据是装饰。
`check_cluster` 还额外带一个**元测试** `mut_check_cluster.py`:把模块/检查器逐个改坏,
自检必须变红(2026-10-19 复核发现旧版有 8 个分支删掉仍全绿,这条就是那次返修的产物)。


### 1.4 的归一化基准(引用 RCS 数字前必读)

```
f(φ)    := lim_{ρ→∞} √ρ·e^{+jkρ}·E_z^sca(ρ,φ)
           ⚠️ 换算到 carrier 还差一个常数:f = G·lim E_z^sca/C(k,ρ),
              G = √(2/(πk))·e^{+jπ/4}(= `rcs._amplitude_factor`),C = `rcs.carrier`
f_M(φ)   = √(2/(πk))·e^{+jπ/4}·Σ_n (−1)ⁿ·C_n·e^{jn(φ−θ_i)},   C_n = −J_n(ka)/H_n⁽²⁾(ka)
σ_2D(φ)  = |f(φ)|²/|A|²        ← 每弧度约定:∫σ_2D dφ = 总散射宽度 = (4/k)Σ|C_n|²
σ_ext    = −2π·Re[G·conj(f(θ_i+π))] = −(4/k)·Re[Σ_n C_n]      ← 二维光学定理(D20)
```

⚠️ **光学定理的前向方向是 `θ_i+π`,不是 `θ_i`**(本约定的入射波朝 `−(cosθ_i,sinθ_i)` 传播,
θ_i=0 时影子在 φ=π)。用 `rcs.forward_direction(theta_i)`,误写会让 σ 差 65%。

⚠️ **角核是 `(−1)ⁿC_n`**,不是 `C_n`(差 180° 旋转),也不是 `jⁿC_n`(差 90°)。那个 `jⁿ`
藏在 `H_n⁽²⁾(kρ)` 的渐近相位里,而**不在** Mie 系数里 —— 四步推导见 `DECISIONS.md` 的 D19
与 `src/rcs.py` 模块 docstring 顶端。

⚠️ 文献里的"回波宽度"约定 `σ_echo = 2πρ|E_s|²/|E_i|²` 比本项目的 `σ_2D` **大 2π**;
用它时总宽度必须写 `(1/2π)∫σ_echo dφ`。两个约定不能混写(判据 S 守这条)。

⚠️ "N=320 误差 < 2%" 的实质是 **`N/ka`(每波长段数)≳ 20**,误差 ~ `(ka/N)²`;
且该门槛**只在 ka ≲ 40 成立**(ka=50/N=1000 会掉到 2.07e-02)。只报 N 是错的。

⚠️ **引用 `E1`/`E2`(节点残差判据)必须写明 `quad_order`**:它们依赖 `total_field_residual`
自己的求积阶,而那条路径 **Q=16 处远未饱和**(**端点**对数奇异 ⇒ O(Q⁻²),Q=64 距平台仍差约 0.026)。默认 Q=16 时
E1 = `1.0084`、E2 = `1.4039`;Q=64 时 `0.6444` / `0.8414`。**孤立地报一个 E1 数字是不可复现的**,
详见 `STATE.md` 1.3 表与 D26。

### 自耦合积分走哪条路(容易记反,务必看这条)

统一入口 `quad.self_coupling_integral(k, half_len)`,默认 `method="auto"`,按 `k*a` 自动选:

| 条件 | 实际选中 | 说明 |
|---|---|---|
| `k*a <= 0.5` | `series_self_integral`(级数逐项解析) | **真实 MoM 网格恒落在这一支** |
| `k*a > 0.5` | `closed_self_integral`(Struve 闭式) | D10 的"主路径",本项目里未被 `auto` 选中过 |

`mom.py` 的段长用**弦长** `2R sin(π/N)`,故 `k*a = π·ka/N ≈ 1e-2`(实测 ka=5/N=400 时
`3.93e-2`)。两条路数值都正确,但**论文里不要写"默认走 Struve 闭式"**。详见
`DECISIONS.md` 的 D10 补充更正与 `src/quad.py` 模块 docstring 顶端。

## 5. 目录

```
proj/
├─ README.md          本文件
├─ requirements.txt   依赖
├─ run_all.py         一键复现
├─ STATE.md           当前进度
├─ DECISIONS.md       关键技术决策与理由
├─ 题目要求对照.md     ⚠️ 原题硬要求 R1–R5 与现状对照(解 R2/R1 前必读,见 D27)
├─ src/
│    green.py         格林函数(含 R->0 渐近分支)
│    quad.py          奇异积分处理
│    mom.py           矩量法:填充 Z、V
│    rcs.py           远场幅度与散射宽度(含 Mie 级数远场,Mie 角核见 D19)
│    cluster.py       二叉树聚类(高度平衡;叶子大小 ∈{⌊N/k⌋,⌈N/k⌉})  [3.1 已完成]
│    aca.py           部分主元 ACA(逐层契约 + 主元回退)              [3.2 已完成]
│    hmatrix.py       H 矩阵组装/matvec(递归分块 + ACA 低秩块)     [3.3 已完成]
│    nnrank.py        神经网络秩预测        [路线图 4.x,尚未实现]
│    solve.py         线性求解              [路线图 4.x,尚未实现]
├─ tests/
│    check_green.py   1.1 自检
│    check_quad.py    1.2 自检
│    check_mom.py     1.3 自检
│    check_rcs.py     1.4 自检
│    check_cluster.py 3.1 自检(48 项)
│    mut_check_cluster.py  3.1 的鉴别力元测试(变异体必须变红)
│    check_aca.py     3.2 自检(87 项)
│    mut_check_aca.py 3.2 的鉴别力元测试(变异体必须变红)
│    check_hmatrix.py 3.3 自检(79 项)
│    mut_check_hmatrix.py 3.3 的鉴别力元测试(变异体必须变红)
│    check_features.py 4.2 特征/切分(65 项)
│    mut_check_features.py 4.2 的鉴别力元测试(9 个变异体)
├─ experiments/
│    registry.md      实验登记簿(配置 -> 脚本 -> 输出 -> 图)
│    exp02_dense_scaling.py  E2:稠密时间 / 内存 vs N(已实现)
│    exp0*.py         其余路线图 3.x-4.x 的实验模块,尚未实现
├─ results/           数值结果
└─ figures/           图(dpi >= 300)
```

## 6. 相关文档

- ⚠️ **题目要求**：`题目要求对照.md` —— 原题拆成的 R1–R5 硬要求与现状对照。
  **读代码/做实验前先看这张表**：NN 是题目的硬要求（不是加分项），见 D27。
- 进度:`STATE.md`
- 决策:`DECISIONS.md`
- 实验记录:`experiments/registry.md`

## 论文
- `论文/结果章.md` —— 第 5 章初稿（E1–E6 表 + 图 + 口径/限制 + 数字→文件对照；2026-11-29）

