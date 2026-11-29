# -*- coding: utf-8 -*-
"""4.3 秩预测网络：训练 + 非对称损失 + 校准（exp07，复核后重做）。

验收（台账 4.3）：
  · **测试集低估率 < 2%**（行口径；同时给分量聚类的 bootstrap CI）
  · 报告测试集 MAE（同时给 exact / 高估率 / per-rank 低估率）

第 1 轮复核后改的口径：
  · 校准目标从 1% 改成 **2%**（与验收一致；复核实测 2% 目标 Pareto 更优）；
  · **6 个 seed**，报 median/range（不再只报 0/1/2 三个）；
  · 加**校准护栏**：偏置若让验证 exact 掉 >5pp 就拒绝（防 seed-5 式悬崖）；
  · 基线也**同款校准**（OLS/1-NN 不再拿未校准去比校准后的 NN）；
  · 报 **per-rank 低估率**与 **per-component 分布 + cluster bootstrap CI**
    （测试集只有 49 个分量，行级二项 SE 是假精度）；
  · 非对称权重扫 1/2/3/5（权重 3 是工程选择，要给曲线）；
  · 修 `val_curve` 只存标量导致图左 panel 空白的问题（存整条曲线）。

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

from nnrank import (evaluate, evaluate_pred, fit_bias, fit_bias_pred,  # noqa: E402
                    predict_continuous, predict_ranks, prepare_data, train_model)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = RESULTS / "exp05_labels_full.npz"
SEEDS = (0, 1, 2, 3, 4, 5)
QUICK_SEEDS = (0,)
TARGET_UNDER_VAL = 0.02          # 与验收一致（复核：1% 目标会把 exact 压垮）
MAX_EXACT_DROP = 0.05            # 校准护栏：val exact 掉超过 5pp 就拒绝
WEIGHT_SWEEP = (1.0, 2.0, 3.0, 5.0)


def ols_pred(X_tr, y_tr, X_te):
    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    A = np.column_stack([(X_tr - mu) / sd, np.ones(len(X_tr))])
    c = np.linalg.lstsq(A, y_tr.astype(float), rcond=None)[0]
    return np.column_stack([(X_te - mu) / sd, np.ones(len(X_te))]) @ c


def knn_pred(X_tr, y_tr, X_te):
    from scipy.spatial import cKDTree

    mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    _, idx = cKDTree((X_tr - mu) / sd).query((X_te - mu) / sd, k=1)
    return y_tr.astype(np.float64)[idx]


def per_rank(y, pred) -> dict:
    out = {}
    for r in np.unique(y):
        m = y == r
        out[str(int(r))] = {"n": int(m.sum()),
                            "exact": float(np.mean(pred[m] == r)),
                            "under": float(np.mean(pred[m] < r)),
                            "over": float(np.mean(pred[m] > r))}
    return out


def cluster_stats(y, pred, comp_te, n_boot: int = 2000, seed: int = 0) -> dict:
    """按**分量**聚类的低估率：分量内取均值，再对分量做 bootstrap。"""
    comps = np.unique(comp_te)
    per = []
    for c in comps:
        m = comp_te == c
        per.append(float(np.mean(pred[m] < y[m])))
    per = np.array(per)
    rng = np.random.default_rng(seed)
    boots = np.array([np.mean(rng.choice(per, size=per.size, replace=True))
                      for _ in range(n_boot)])
    return {"n_components_test": int(comps.size),
            "component_under_mean": float(per.mean()),
            "component_under_p50": float(np.median(per)),
            "component_under_max": float(per.max()),
            "components_with_any_under": int(np.sum(per > 0)),
            "bootstrap_ci95": [float(np.percentile(boots, 2.5)),
                               float(np.percentile(boots, 97.5))],
            "n_boot": n_boot}


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    if not DATA.exists():
        print(f"缺少 {DATA}；先跑 exp05")
        return 1
    d = prepare_data(DATA, seed=0)
    X, y = d["X"], d["y"]
    tr, va, te = d["train"], d["val"], d["test"]
    comp_te = d["components"][te]
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
    print("=" * 84)
    print(f"4.3 秩预测网络：train/val/test = {len(tr)}/{len(va)}/{len(te)} 行；"
          f"测试分量 {len(np.unique(comp_te))} 个")
    print("=" * 84)

    seeds = QUICK_SEEDS if quick else SEEDS
    epochs = 60 if quick else 200
    runs = []
    curves = []
    t0 = time.perf_counter()
    for seed in seeds:
        model, hist = train_model(Xtr, ytr, Xva, yva, seed=seed, epochs=epochs)
        b = fit_bias(model, Xva, yva, target_under=TARGET_UNDER_VAL,
                     max_exact_drop=MAX_EXACT_DROP)
        ev_un = evaluate(model, Xte, yte)
        ev_cal = evaluate(model, Xte, yte, bias=b)
        pred = predict_ranks(model, Xte, bias=b)
        curves.append(hist["val_loss"])
        runs.append({"seed": seed, "best_epoch": hist["best_epoch"], "bias": b,
                     "val_loss_at_best": hist["best_val"],
                     "val_curve": hist["val_loss"][-1] if quick else hist["val_loss"],
                     "uncalibrated": ev_un, "calibrated": ev_cal,
                     "per_rank": per_rank(yte.astype(np.int64), pred),
                     "cluster": cluster_stats(yte.astype(np.int64), pred, comp_te)})
        print(f"  seed={seed}: b={b:.2f}  未校准 under {ev_un['under_rate']:.2%}/exact {ev_un['exact']:.1%}"
              f"  →  校准 under {ev_cal['under_rate']:.2%}/exact {ev_cal['exact']:.1%}/MAE {ev_cal['mae']:.3f}"
              f"  (分量 CI95 [{runs[-1]['cluster']['bootstrap_ci95'][0]:.2%},"
              f"{runs[-1]['cluster']['bootstrap_ci95'][1]:.2%}])")

    def agg(key, field):
        v = [r[key][field] for r in runs]
        return {"mean": float(np.mean(v)), "median": float(np.median(v)),
                "min": float(np.min(v)), "max": float(np.max(v))}

    cal = {f: agg("calibrated", f) for f in ("under_rate", "over_rate", "exact", "within1", "mae")}
    unc = {f: agg("uncalibrated", f) for f in ("under_rate", "over_rate", "exact", "within1", "mae")}
    print(f"\n  校准后（{len(seeds)} seeds）：低估率 median {cal['under_rate']['median']:.2%}"
          f"（{cal['under_rate']['min']:.2%}–{cal['under_rate']['max']:.2%}）、"
          f"exact median {cal['exact']['median']:.1%}、MAE median {cal['mae']['median']:.3f}")
    print(f"  未校准：低估率 {unc['under_rate']['min']:.2%}–{unc['under_rate']['max']:.2%}、"
          f"exact median {unc['exact']['median']:.1%}、MAE median {unc['mae']['median']:.3f}")

    # 基线：同款 val 校准
    ols_te = ols_pred(Xtr, ytr, Xte)
    knn_te = knn_pred(Xtr, ytr, Xte)
    base = {}
    for name, pred_te, pred_va in (("ols", ols_te, ols_pred(Xtr, ytr, Xva)),
                                   ("knn1", knn_te, knn_pred(Xtr, ytr, Xva))):
        b0 = fit_bias_pred(pred_va, yva, target_under=TARGET_UNDER_VAL,
                           max_exact_drop=MAX_EXACT_DROP)
        base[name] = {"raw": evaluate_pred(pred_te, yte),
                      "calibrated": evaluate_pred(pred_te, yte, bias=b0),
                      "bias": float(b0)}
        print(f"  基线 {name:<5s}：未校准 under {base[name]['raw']['under_rate']:.2%}/"
              f"exact {base[name]['raw']['exact']:.1%}  →  校准 b={b0:.2f} under "
              f"{base[name]['calibrated']['under_rate']:.2%}/exact {base[name]['calibrated']['exact']:.1%}/"
              f"MAE {base[name]['calibrated']['mae']:.3f}")

    # 非对称权重扫描（复核要求；2 seeds 受控比较）
    sweep = []
    for w in WEIGHT_SWEEP:
        per_seed = []
        for seed in (seeds[0], seeds[-1]) if len(seeds) > 1 else seeds:
            m, _ = train_model(Xtr, ytr, Xva, yva, seed=seed, epochs=epochs, under_weight=w)
            b = fit_bias(m, Xva, yva, target_under=TARGET_UNDER_VAL,
                         max_exact_drop=MAX_EXACT_DROP)
            per_seed.append({"uncalibrated": evaluate(m, Xte, yte),
                             "calibrated": evaluate(m, Xte, yte, bias=b), "bias": b})
        sweep.append({"under_weight": w,
                      "uncalibrated_under_mean": float(np.mean([p["uncalibrated"]["under_rate"] for p in per_seed])),
                      "calibrated_under_mean": float(np.mean([p["calibrated"]["under_rate"] for p in per_seed])),
                      "calibrated_exact_mean": float(np.mean([p["calibrated"]["exact"] for p in per_seed])),
                      "calibrated_mae_mean": float(np.mean([p["calibrated"]["mae"] for p in per_seed])),
                      "per_seed": per_seed})
        print(f"  权重 w={w:.0f}: 未校准 under {sweep[-1]['uncalibrated_under_mean']:.2%}；"
              f"校准 under {sweep[-1]['calibrated_under_mean']:.2%}、exact {sweep[-1]['calibrated_exact_mean']:.1%}、"
              f"MAE {sweep[-1]['calibrated_mae_mean']:.3f}")

    ok_under = cal["under_rate"]["max"] < 0.02
    print(f"\n  验收 ① 行口径低估率 < 2%：max {cal['under_rate']['max']:.2%} -> "
          f"{'PASS' if ok_under else 'FAIL'}")
    print(f"  验收 ② 报告测试集 MAE：median {cal['mae']['median']:.3f}"
          f"（OLS {base['ols']['calibrated']['mae']:.3f}、1-NN {base['knn1']['calibrated']['mae']:.3f}）")

    payload = {
        "meta": {"data": DATA.name, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
                 "seeds": list(seeds), "under_weight": 3.0,
                 "target_under_val": TARGET_UNDER_VAL, "max_exact_drop": MAX_EXACT_DROP,
                 "n_components": {"train": int(len(np.unique(d["components"][tr]))),
                                  "val": int(len(np.unique(d["components"][va]))),
                                  "test": int(len(np.unique(comp_te)))},
                 "acceptance": {"under_rate_lt_2pct_rows": bool(ok_under)},
                 "note": "标签 SVD 数值秩；分量切分；校准偏置只在 val 上选 + 护栏；"
                         "行级 under 与分量聚类 bootstrap CI 都报",
                 "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "runs": runs,
        "calibrated_agg": cal,
        "uncalibrated_agg": unc,
        "baselines": base,
        "weight_sweep": sweep,
        "elapsed_s": time.perf_counter() - t0,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp07_nn_train.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(runs, curves)
    print(f"\n  已写入 results/exp07_nn_train.json / figures/exp07_nn_train.png"
          f"（{payload['elapsed_s']:.0f}s）")
    return 0 if ok_under else 1


def make_figure(runs: list[dict], curves: list[list[float]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    if curves and isinstance(curves[0], list):
        for r, c in zip(runs, curves):
            axes[0].plot(c, label=f"seed {r['seed']}")
        axes[0].set_yscale("log")
        axes[0].legend(fontsize=7)
    else:
        axes[0].plot([runs[0]["val_loss_at_best"]], "o")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("val asymmetric L1")
    axes[0].set_title("training curve")
    axes[0].grid(alpha=0.3)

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
