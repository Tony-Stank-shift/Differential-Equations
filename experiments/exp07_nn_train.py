# -*- coding: utf-8 -*-
"""4.3 秩预测网络：训练 + 非对称损失 + 校准（exp07）。

验收（台账 4.3）：
  · **测试集低估率 < 2%**（低估 = r̂ < r；这是精度风险方向）
  · 报告测试集 MAE（同时报 exact / ±1 / 高估率，不只报一个数）

口径：
  · 标签 = SVD 数值秩（D3）；切分 = 分量切分（D38，246 个分量）；
  · 损失 = 非对称 L1（低估 3×，高估 1×）；
  · **校准偏置只在验证集上选**（目标验证低估率 ≤1%），测试集不参与；
  · 3 个 seed 各训一次，报均值与区间，不只挑最好看的。

基线（同一分量切分）：线性 OLS、1-NN —— NN 必须跑赢它们才算有增益。

运行：python experiments/exp07_nn_train.py [--quick]
输出：results/exp07_nn_train.json、figures/exp07_nn_train.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from features import build_matrix, load_dataset                    # noqa: E402
from nnrank import evaluate, fit_bias, predict_ranks, prepare_data, train_model  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = RESULTS / "exp05_labels_full.npz"
SEEDS = (0, 1, 2)
TARGET_UNDER_VAL = 0.01


def ols_baseline(X_tr, y_tr, X_te, y_te) -> dict:
    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    A = np.column_stack([(X_tr - mu) / sd, np.ones(len(tr := X_tr))])
    c = np.linalg.lstsq(A, y_tr, rcond=None)[0]
    pred = np.rint(np.column_stack([(X_te - mu) / sd, np.ones(len(X_te))]) @ c).astype(np.int64)
    d = pred - y_te.astype(np.int64)
    return {"exact": float(np.mean(d == 0)), "mae": float(np.mean(np.abs(d))),
            "under_rate": float(np.mean(d < 0)), "over_rate": float(np.mean(d > 0))}


def knn_baseline(X_tr, y_tr, X_te, y_te) -> dict:
    from scipy.spatial import cKDTree

    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    _, idx = cKDTree((X_tr - mu) / sd).query((X_te - mu) / sd, k=1)
    pred = y_tr.astype(np.int64)[idx]
    d = pred - y_te.astype(np.int64)
    return {"exact": float(np.mean(d == 0)), "mae": float(np.mean(np.abs(d))),
            "under_rate": float(np.mean(d < 0)), "over_rate": float(np.mean(d > 0))}


def per_rank(y: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for r in np.unique(y):
        m = y == r
        out[str(int(r))] = {"n": int(m.sum()),
                            "exact": float(np.mean(pred[m] == r)),
                            "under": float(np.mean(pred[m] < r)),
                            "over": float(np.mean(pred[m] > r))}
    return out


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    if not DATA.exists():
        print(f"缺少 {DATA}；先跑 exp05")
        return 1
    d = prepare_data(DATA, seed=0)
    X, y = d["X"], d["y"]
    tr, va, te = d["train"], d["val"], d["test"]
    Xtr, ytr = X[tr], y[tr]
    Xva, yva = X[va], y[va]
    Xte, yte = X[te], y[te]
    print("=" * 80)
    print(f"4.3 秩预测网络：train/val/test = {len(tr)}/{len(va)}/{len(te)}；分量 {len(np.unique(d['components']))}")
    print("=" * 80)

    seeds = SEEDS[:1] if quick else SEEDS
    runs = []
    t0 = time.perf_counter()
    for seed in seeds:
        model, hist = train_model(Xtr, ytr, Xva, yva, seed=seed,
                                  epochs=60 if quick else 200)
        ev_un = evaluate(model, Xte, yte)          # 未校准
        b = fit_bias(model, Xva, yva, target_under=TARGET_UNDER_VAL)
        ev_cal = evaluate(model, Xte, yte, bias=b)  # 校准后（偏置只在 val 上选）
        pred = predict_ranks(model, Xte, bias=b)
        runs.append({"seed": seed, "best_epoch": hist["best_epoch"],
                     "best_val": hist["best_val"], "val_curve": hist["val_loss"][-1],
                     "uncalibrated": ev_un, "calibrated": ev_cal,
                     "per_rank": per_rank(yte.astype(np.int64), pred)})
        print(f"  seed={seed}: best_ep {hist['best_epoch']:3d}  "
              f"未校准 under {ev_un['under_rate']:.1%} / exact {ev_un['exact']:.1%}   "
              f"校准(b={b:.2f}) under {ev_cal['under_rate']:.1%} / exact {ev_cal['exact']:.1%} / "
              f"MAE {ev_cal['mae']:.3f}")

    def agg(key, field):
        v = [r[key][field] for r in runs]
        return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}

    cal = {f: agg("calibrated", f) for f in ("under_rate", "over_rate", "exact", "within1", "mae")}
    unc = {f: agg("uncalibrated", f) for f in ("under_rate", "over_rate", "exact", "within1", "mae")}
    print(f"\n  校准后（{len(seeds)} seeds）：低估率 {cal['under_rate']['mean']:.2%}"
          f"（{cal['under_rate']['min']:.2%}–{cal['under_rate']['max']:.2%}）、"
          f"exact {cal['exact']['mean']:.1%}、MAE {cal['mae']['mean']:.3f}")

    ols = ols_baseline(Xtr, ytr, Xte, yte)
    knn = knn_baseline(Xtr, ytr, Xte, yte)
    print(f"  基线 OLS：exact {ols['exact']:.1%}、MAE {ols['mae']:.3f}、under {ols['under_rate']:.1%}")
    print(f"  基线 1-NN：exact {knn['exact']:.1%}、MAE {knn['mae']:.3f}、under {knn['under_rate']:.1%}")

    ok_under = cal["under_rate"]["max"] < 0.02
    ok_mae = cal["mae"]["mean"] < ols["mae"]
    print(f"\n  验收 ① 低估率 < 2%：{cal['under_rate']['max']:.2%} -> {'PASS' if ok_under else 'FAIL'}")
    print(f"  验收 ② MAE 优于 OLS：{cal['mae']['mean']:.3f} vs {ols['mae']:.3f} -> "
          f"{'PASS' if ok_mae else 'FAIL'}")

    payload = {
        "meta": {"data": DATA.name, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                 "seeds": list(seeds), "under_weight": 3.0,
                 "target_under_val": TARGET_UNDER_VAL,
                 "acceptance": {"under_rate_lt_2pct": bool(ok_under),
                                "mae_better_than_ols": bool(ok_mae)},
                 "note": "标签 SVD 数值秩；分量切分；校准偏置只在 val 上选；3 seeds 报区间",
                 "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "runs": runs,
        "calibrated_agg": cal,
        "uncalibrated_agg": unc,
        "baselines": {"ols": ols, "knn1": knn},
        "elapsed_s": time.perf_counter() - t0,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp07_nn_train.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(runs)
    print(f"\n  已写入 results/exp07_nn_train.json / figures/exp07_nn_train.png（{payload['elapsed_s']:.0f}s）")
    return 0 if (ok_under and ok_mae) else 1


def make_figure(runs: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for r in runs:
        axes[0].plot(r["val_curve"], label=f"seed {r['seed']}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("val asymmetric L1")
    axes[0].set_title("training curve")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    labels = sorted({k for r in runs for k in r["per_rank"]}, key=int)
    under = [np.mean([r["per_rank"][k]["under"] for r in runs if k in r["per_rank"]]) for k in labels]
    over = [np.mean([r["per_rank"][k]["over"] for r in runs if k in r["per_rank"]]) for k in labels]
    exact = [np.mean([r["per_rank"][k]["exact"] for r in runs if k in r["per_rank"]]) for k in labels]
    x = np.arange(len(labels))
    axes[1].bar(x - 0.25, under, width=0.25, label="under", color="tab:red")
    axes[1].bar(x, over, width=0.25, label="over", color="tab:orange")
    axes[1].bar(x + 0.25, exact, width=0.25, label="exact", color="tab:blue")
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("true rank")
    axes[1].set_title("per-rank behaviour (test, calibrated)")
    axes[1].grid(alpha=0.3, axis="y")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "exp07_nn_train.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
