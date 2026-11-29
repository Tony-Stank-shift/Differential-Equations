# -*- coding: utf-8 -*-
"""秩预测网络（4.3）：MLP + **非对称损失** + 校准偏置。

============================================================================
为什么是非对称损失
============================================================================
预测的秩 r̂ 用来决定 ACA 的块秩上限：
- **低估**（r̂ < r）：块达不到 ε 精度 ⇒ 精度损失（最坏情况直接违约）；
- **高估**（r̂ > r）：多花存储/计算，但结果仍然对。
所以两边的代价不对称：`loss = w_under·(r − r̂)`（低估）或 `w_over·(r̂ − r)`（高估），
默认 `w_under = 3`、`w_over = 1`（3:1 是工程选择，不是定理；可调）。

============================================================================
校准偏置（`fit_bias`）
============================================================================
训练完的回归器在验证集上可能仍有 ~10% 低估。**在验证集上**扫一个加性偏置 b
（r̂ = round(pred + b)），选**最小的 b** 使验证集低估率 ≤ 目标（默认 1%）——
只动验证集，测试集不参与。这样测试集的"低估率"才是可报告的；
不校准时也照实报，两个数都给。

============================================================================
切分（4.2 的结论）
============================================================================
用 `features.component_id(group_id, class_id(features))` 的**连通分量**切分
（本数据 246 个分量）：train/val/test 之间同组、同类副本都是 0。
"""
from __future__ import annotations

import numpy as np

__all__ = ["RankNet", "asymmetric_l1", "train_model", "predict_ranks",
           "evaluate", "fit_bias", "prepare_data"]

HIDDEN_DEFAULT = 64
EPOCHS_DEFAULT = 200
LR_DEFAULT = 1e-3
BATCH_DEFAULT = 256
UNDER_WEIGHT_DEFAULT = 3.0
PATIENCE_DEFAULT = 30


def _torch():
    import torch  # 延迟 import：没装 torch 的环境仍可 import 本模块做静态检查
    return torch


class RankNet:
    """两层 MLP（tanh），输出 1 个实数。用类而不是 nn.Module 以便不 import torch 也能 import 模块。"""

    def __init__(self, n_in: int, hidden: int = HIDDEN_DEFAULT, seed: int = 0):
        torch = _torch()
        import torch.nn as nn

        self.torch = torch
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def __call__(self, x):
        return self.net(x).squeeze(-1)

    def parameters(self):
        return self.net.parameters()

    def train(self):
        self.net.train()

    def eval(self):
        self.net.eval()


def asymmetric_l1(pred, target, under_weight: float = UNDER_WEIGHT_DEFAULT):
    """非对称 L1：低估的误差乘 `under_weight`，高估乘 1。

    pred/target 是 torch tensor；返回标量。低估 ⇔ target > pred。
    """
    if under_weight <= 0:
        raise ValueError(f"under_weight 必须为正,收到 {under_weight}")
    err = target - pred
    w = _torch().where(err > 0, _torch().full_like(err, float(under_weight)),
                       _torch().ones_like(err))
    return (w * err.abs()).mean()


def prepare_data(npz_path, *, seed: int = 0, fractions=(0.7, 0.15, 0.15)):
    """读数据集 → X/y/切分索引（分量切分）+ **用训练集统计量做 z-score 标准化**。

    为什么标准化：特征量纲差 3 个数量级（n_segments 1600 vs kL 0.1），
    不标准化时 MLP 第一层条件数很差，实测训练 60 epoch 只到 68% exact；
    OLS 在标准化后 R²=0.87 —— 网络必须吃到同量纲的输入。
    """
    from features import build_matrix, class_id, component_id, load_dataset, split_by_key

    d = load_dataset(npz_path)
    X, y = build_matrix(d, log_scale=True)
    cls = class_id(d["features"], names=d["names"])
    comp = component_id(d["group_id"], cls)
    tr, va, te = split_by_key(comp, seed=seed, fractions=fractions)
    mu = X[tr].mean(axis=0)
    sd = X[tr].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Xs = (X - mu) / sd
    return {"X": Xs.astype(np.float32), "y": y.astype(np.float32),
            "train": tr, "val": va, "test": te,
            "components": comp, "classes": cls, "groups": d["group_id"],
            "mu": mu.astype(np.float32), "sd": sd.astype(np.float32)}


def train_model(X_tr, y_tr, X_va, y_va, *, hidden: int = HIDDEN_DEFAULT,
                epochs: int = EPOCHS_DEFAULT, lr: float = LR_DEFAULT,
                batch: int = BATCH_DEFAULT, under_weight: float = UNDER_WEIGHT_DEFAULT,
                patience: int = PATIENCE_DEFAULT, seed: int = 0, verbose: bool = False):
    """训练回归器；按验证集非对称损失早停。返回 (model, history)。"""
    torch = _torch()
    if X_tr.shape[1] != X_va.shape[1]:
        raise ValueError("train/val 特征维度不一致")
    if X_tr.shape[0] != y_tr.size or X_va.shape[0] != y_va.size:
        raise ValueError("X/y 行数不一致")
    if under_weight <= 0 or epochs <= 0 or batch <= 0:
        raise ValueError("under_weight/epochs/batch 必须为正")

    Xt = torch.as_tensor(X_tr, dtype=torch.float32)
    yt = torch.as_tensor(y_tr, dtype=torch.float32)
    Xv = torch.as_tensor(X_va, dtype=torch.float32)
    yv = torch.as_tensor(y_va, dtype=torch.float32)
    model = RankNet(X_tr.shape[1], hidden=hidden, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    n = X_tr.shape[0]
    best = (float("inf"), None, -1)
    history = []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = asymmetric_l1(model(Xt[idx]), yt[idx], under_weight)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(asymmetric_l1(model(Xv), yv, under_weight))
        history.append(vl)
        if vl < best[0] - 1e-6:
            best = (vl, {k: v.clone() for k, v in model.net.state_dict().items()}, ep)
        elif ep - best[2] >= patience:
            break
        if verbose and ep % 20 == 0:
            print(f"    ep {ep:3d}  val asym-L1 {vl:.4f}")
    if best[1] is not None:
        model.net.load_state_dict(best[1])
    model.eval()
    return model, {"val_loss": history, "best_epoch": best[2], "best_val": best[0]}


def predict_continuous(model, X) -> np.ndarray:
    """模型连续输出（不取整）。"""
    torch = _torch()
    with torch.no_grad():
        pred = model(torch.as_tensor(X, dtype=torch.float32)).numpy()
    if not np.isfinite(pred).all():
        raise ValueError("模型输出出现非有限值")
    return pred.astype(np.float64)


def predict_ranks(model, X, *, bias: float = 0.0) -> np.ndarray:
    """连续输出 + 偏置，取整到秩（`np.rint`，**half-to-even**）。"""
    return np.rint(predict_continuous(model, X) + bias).astype(np.int64)


def evaluate_pred(pred: np.ndarray, y, *, bias: float = 0.0) -> dict:
    """对**连续预测数组**算指标（供模型与基线共用）。"""
    y = np.asarray(y, dtype=np.int64)
    p = np.rint(np.asarray(pred, dtype=np.float64) + bias).astype(np.int64)
    if p.size != y.size:
        raise ValueError("pred/y 长度不一致")
    d = p - y
    return {
        "n": int(y.size),
        "exact": float(np.mean(d == 0)),
        "within1": float(np.mean(np.abs(d) <= 1)),
        "mae": float(np.mean(np.abs(d))),
        "under_rate": float(np.mean(d < 0)),
        "over_rate": float(np.mean(d > 0)),
        "bias": float(bias),
        "pred_min": int(p.min()), "pred_max": int(p.max()),
    }


def evaluate(model, X, y, *, bias: float = 0.0) -> dict:
    """模型在 (X,y) 上的指标。**低估率 = P(r̂ < r)**（验收口径）。"""
    return evaluate_pred(predict_continuous(model, X), y, bias=bias)


def fit_bias_pred(pred: np.ndarray, y, *, target_under: float = 0.02,
                  max_exact_drop: float = 0.05, grid: np.ndarray | None = None) -> float:
    """在**验证集**上选加性偏置（对连续预测数组）：

    - 约束 ①：验证低估率 ≤ target_under；
    - 约束 ②：验证 exact 不能比 b=0 时掉超过 `max_exact_drop`（防"校准悬崖"：
      复核实测某 seed 在 b=0.5 处 val under 归零、val exact 从 78% 崩到 33%）；
    - 在满足两条的 b 里选**验证 MAE 最小**的；一条都不满足就返回 0（不硬抬）。
    """
    if not (0.0 <= target_under < 1.0):
        raise ValueError(f"target_under 必须在 [0,1),收到 {target_under}")
    if not (0.0 <= max_exact_drop < 1.0):
        raise ValueError(f"max_exact_drop 必须在 [0,1),收到 {max_exact_drop}")
    grid = np.arange(0.0, 3.001, 0.01) if grid is None else np.asarray(grid, dtype=float)
    exact0 = evaluate_pred(pred, y, bias=0.0)["exact"]
    best = None
    for b in grid:
        ev = evaluate_pred(pred, y, bias=float(b))
        if ev["under_rate"] <= target_under and ev["exact"] >= exact0 - max_exact_drop:
            if best is None or ev["mae"] < best[0] - 1e-12:
                best = (ev["mae"], float(b))
    return best[1] if best is not None else 0.0


def fit_bias(model, X_va, y_va, *, target_under: float = 0.02,
             max_exact_drop: float = 0.05, grid: np.ndarray | None = None) -> float:
    """模型版 `fit_bias_pred`：偏置只在验证集上选。"""
    return fit_bias_pred(predict_continuous(model, X_va), y_va,
                         target_under=target_under, max_exact_drop=max_exact_drop, grid=grid)
