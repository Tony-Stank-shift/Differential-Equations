# -*- coding: utf-8 -*-
"""4.3 自检：秩预测网络 / 非对称损失 / 校准（src/nnrank.py）。

要点（与验收对应）：
- **非对称性**：同样 1 个秩的误差，低估必须比高估罚得更重（默认 3:1）；
- **低估率** = P(r̂ < r)，方向不能写反；
- **四舍五入**：2.4→2、2.6→3（不是截断）；
- **校准偏置只在验证集选**：fit_bias 的输出必须让 val 低估率 ≤ 目标；
- **切分**：用 4.2 的分量切分，train/val/test 之间分量无重叠；
- **标准化**：训练集 z-score 后均值≈0、方差≈1（否则 MLP 条件数差）；
- **确定性**：同 seed 两次训练 → 预测逐位相同。

运行：python tests/check_nnrank.py   # 期望 exit 0
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import class_id, component_id                      # noqa: E402
from nnrank import (asymmetric_l1, evaluate, fit_bias, predict_ranks,  # noqa: E402
                    prepare_data, train_model)

DATA = ROOT / "results" / "exp05_labels_full.npz"

failures: list[str] = []
COUNTS = {"disc": 0, "base": 0, "meta": 0}


def ok(label: str, cond: bool, detail: str = "", *, kind: str = "disc") -> None:
    COUNTS[kind] += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}{('   ' + detail) if detail else ''}")
    if not cond:
        failures.append(label)


def raises(fn) -> bool:
    try:
        fn()
    except (ValueError, TypeError):
        return True
    return False


class FakeModel:
    """可控的假模型：返回常数（用于测 predict/evaluate/fit_bias，不依赖训练）。"""

    def __init__(self, value: float):
        self.value = float(value)

    def __call__(self, x):
        import torch
        return torch.full((x.shape[0],), self.value, dtype=torch.float32)


def main() -> int:
    import torch

    print("=" * 78)
    print("4.3 自检：nnrank.py（非对称损失 / 校准 / 切分 / 确定性）")
    print("=" * 78)

    # ------------------------------------------------------------ 损失
    print("\n[① 非对称损失：低估必须罚得更重]")
    p = torch.tensor([2.0])
    ok("预测=真值 时损失为 0", float(asymmetric_l1(p, torch.tensor([2.0]))) == 0.0, kind="base")
    under = float(asymmetric_l1(torch.tensor([2.0]), torch.tensor([3.0]), under_weight=3.0))
    over = float(asymmetric_l1(torch.tensor([4.0]), torch.tensor([3.0]), under_weight=3.0))
    ok("低估 1 秩的损失 = 3× 高估 1 秩", abs(under - 3.0 * over) < 1e-6,
       f"under={under:.3f} over={over:.3f}")
    ok("低估损失 = 3.0（w=3、误差 1）", abs(under - 3.0) < 1e-6)
    ok("误差越大损失越大",
       float(asymmetric_l1(torch.tensor([1.0]), torch.tensor([3.0]), 3.0))
       > float(asymmetric_l1(torch.tensor([2.0]), torch.tensor([3.0]), 3.0)))
    ok("under_weight<=0 -> ValueError", raises(lambda: asymmetric_l1(p, p, under_weight=0.0)))
    ok("under_weight=1 时对称",
       abs(float(asymmetric_l1(torch.tensor([2.0]), torch.tensor([3.0]), 1.0))
           - float(asymmetric_l1(torch.tensor([4.0]), torch.tensor([3.0]), 1.0))) < 1e-6)

    # ------------------------------------------------------------ 四舍五入
    print("\n[② 输出取整：四舍五入，不是截断]")
    X = np.zeros((3, 4), dtype=np.float32)
    ok("2.4 -> 2", np.array_equal(predict_ranks(FakeModel(2.4), X), [2, 2, 2]))
    ok("2.6 -> 3", np.array_equal(predict_ranks(FakeModel(2.6), X), [3, 3, 3]))
    ok("2.4 + bias 0.5 -> 3", np.array_equal(predict_ranks(FakeModel(2.4), X, bias=0.5), [3, 3, 3]))
    ok("predict 返回整数 dtype", np.issubdtype(predict_ranks(FakeModel(2.4), X).dtype, np.integer),
       kind="base")

    # ------------------------------------------------------------ 指标
    print("\n[③ 指标方向：低估率 = P(r̂ < r)]")
    y = np.array([2, 3, 4, 5])
    perfect = evaluate(FakeModel(3.0), np.zeros((4, 1), dtype=np.float32), np.array([3, 3, 3, 3]))
    ok("完美模型 exact=1、under=0", perfect["exact"] == 1.0 and perfect["under_rate"] == 0.0)
    low = evaluate(FakeModel(2.0), np.zeros((4, 1), dtype=np.float32), np.array([3, 3, 3, 3]))
    ok("恒低 1 秩：under_rate=1、over_rate=0",
       low["under_rate"] == 1.0 and low["over_rate"] == 0.0)
    high = evaluate(FakeModel(5.0), np.zeros((4, 1), dtype=np.float32), np.array([3, 3, 3, 3]))
    ok("恒高 2 秩：over_rate=1、under_rate=0",
       high["over_rate"] == 1.0 and high["under_rate"] == 0.0)
    ok("MAE 正确", abs(evaluate(FakeModel(2.0), np.zeros((4, 1), dtype=np.float32),
                                np.array([3, 3, 3, 3]))["mae"] - 1.0) < 1e-12)

    # ------------------------------------------------------------ 校准
    print("\n[④ 校准：偏置只在验证集上选，且必须让 val 低估率达标]")
    Xv = np.zeros((200, 1), dtype=np.float32)
    yv = np.full(200, 3.0)
    m = FakeModel(2.4)                     # 未校准：全部低估
    ok("未校准 val 低估率 = 1", evaluate(m, Xv, yv)["under_rate"] == 1.0)
    b = fit_bias(m, Xv, yv, target_under=0.01)
    ok("fit_bias 使 val 低估率 ≤ 1%", evaluate(m, Xv, yv, bias=b)["under_rate"] <= 0.01,
       f"bias={b:.2f}")
    ok("fit_bias 返回最小可行偏置（2.4+0.1=2.5+，float32 上已 >2.5 → 3）", abs(b - 0.1) < 1e-9, f"{b}")
    ok("fit_bias 对 target_under 越界 -> ValueError",
       raises(lambda: fit_bias(m, Xv, yv, target_under=1.0)))

    # 校准悬崖护栏（复核 H1/M3）：b 能翻过 3.0035，但会把大量正确的 3 翻成 4
    from nnrank import fit_bias_pred
    pred_cliff = np.concatenate([np.full(100, 3.4), np.full(10, 3.0035)])
    y_cliff = np.concatenate([np.full(100, 3), np.full(10, 4)])
    b_cliff = fit_bias_pred(pred_cliff, y_cliff, target_under=0.0, max_exact_drop=0.05)
    ok("护栏：翻过 3.0035 的偏置被拒绝（返回 0，不硬抬）", b_cliff == 0.0, f"b={b_cliff}")
    b_ok = fit_bias_pred(np.full(200, 2.4), np.full(200, 3.0), target_under=0.5,
                         max_exact_drop=0.05)
    ok("护栏：目标宽松时给出可行偏置", b_ok > 0.0, f"b={b_ok:.2f}")

    # ------------------------------------------------------- 真实数据切分
    print("\n[⑤ 真实数据：分量切分 + 标准化]")
    if not DATA.exists():
        ok("缺少数据集", False, f"{DATA}")
    else:
        d = prepare_data(DATA, seed=0)
        X, y = d["X"], d["y"]
        tr, va, te = d["train"], d["val"], d["test"]
        ok("三份不重叠且覆盖全部",
           np.array_equal(np.sort(np.concatenate([tr, va, te])), np.arange(len(y))))
        comp = d["components"]
        ok("切分按分量：train/val/test 分量两两不交",
           len(set(comp[tr]) & set(comp[va])) == 0
           and len(set(comp[tr]) & set(comp[te])) == 0
           and len(set(comp[va]) & set(comp[te])) == 0)
        ok("分量数 = 246", len(np.unique(comp)) == 246, f"{len(np.unique(comp))}")
        Xtr64 = X[tr].astype(np.float64)
        ok("训练集 X 均值≈0", float(np.max(np.abs(Xtr64.mean(axis=0)))) < 1e-5,
           f"{np.max(np.abs(Xtr64.mean(axis=0))):.1e}")
        ok("训练集 X 标准差≈1", float(np.max(np.abs(Xtr64.std(axis=0) - 1.0))) < 1e-5,
           f"{np.max(np.abs(Xtr64.std(axis=0) - 1.0)):.1e}")
        ok("X 无 NaN/Inf", bool(np.isfinite(X).all()), kind="base")
        ok("y 在 2..9", int(y.min()) >= 2 and int(y.max()) <= 9, kind="base")

    # ------------------------------------------------------------ 训练
    print("\n[⑥ 训练：确定性 + 学得动 + 输入校验]")
    rng = np.random.default_rng(0)
    N = 600
    Xtr = rng.normal(size=(N, 3)).astype(np.float32)
    ytr = np.clip(np.rint(4 + 1.2 * Xtr[:, 0] - 0.6 * Xtr[:, 1]), 2, 9).astype(np.float32)
    Xva = Xtr[:100]
    yva = ytr[:100]
    m1, h1 = train_model(Xtr, ytr, Xva, yva, epochs=40, batch=64, seed=0)
    m2, h2 = train_model(Xtr, ytr, Xva, yva, epochs=40, batch=64, seed=0)
    p1 = predict_ranks(m1, Xva)
    p2 = predict_ranks(m2, Xva)
    ok("同 seed 两次训练预测逐位相同", np.array_equal(p1, p2))
    ok("能学到信号（训练集 MAE < 1）",
       float(np.mean(np.abs(p1 - yva.astype(int)))) < 1.0,
       f"{np.mean(np.abs(p1 - yva.astype(int))):.3f}", kind="base")
    ok("训练返回 best_epoch", 0 <= h1["best_epoch"] < 40, kind="base")
    ok("维度不一致 -> ValueError",
       raises(lambda: train_model(Xtr, ytr, Xtr[:, :2], yva, epochs=5)))
    ok("under_weight=0 -> ValueError",
       raises(lambda: train_model(Xtr, ytr, Xva, yva, epochs=5, under_weight=0.0)))
    ok("epochs=0 -> ValueError",
       raises(lambda: train_model(Xtr, ytr, Xva, yva, epochs=0)))

    print("\n" + "=" * 78)
    total = sum(COUNTS.values())
    if failures:
        print(f"结果:FAIL({len(failures)} 项)-> {failures}")
        print(f"计数:{total} = {COUNTS['disc']} 有鉴别力 + {COUNTS['base']} 基线"
              f" + {COUNTS['meta']} 元测试")
        return 1
    print(f"结果:PASS —— {total} 项 = {COUNTS['disc']} 有鉴别力 + {COUNTS['base']} 基线"
          f" + {COUNTS['meta']} 元测试")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
