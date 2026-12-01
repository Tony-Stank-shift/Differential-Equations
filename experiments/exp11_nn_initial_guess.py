# -*- coding: utf-8 -*-
"""R2 补强：NN 预测表面电流作为 GMRES 初值 vs 零初值（exp11，第 2 版）。

第 1 版被复核打回的三点，第 2 版全部修掉：
  1. **截断误差与预测误差分开报**：K=40（81 个模态）下先算“精确电流的截断误差”，
     再算“NN 相对截断投影的超额误差”；不再把基座不足当成 NN 预测差。
  2. **确定性**：`torch.set_num_threads(1)` + `use_deterministic_algorithms(True)`，
     同 seed 复跑逐位一致；论文里的数不会再变。
  3. **旋转用 Fourier 相移**（c_k ← c_k e^{-j k θ}），不是 np.roll 的整数段近似。

口径：
  · N=200，ka∈[0.5,20] 共 320 个训练点，θ=0；留出 8 个 ka（网格中点，属内插留出）；
  · 标签 = J0 的 81 个傅里叶系数（实/虚共 162 维，逐维标准化）；
  · GMRES(rtol=1e-8, restart=60)，用 LinearOperator 精确统计 matvec 次数；
  · 同时报迭代数与 matvec 数（matvec = 迭代数 + 初始残差 1 次，x0 另加 1 次）。

⚠️ 负结果照实报：本规模下 NN 初值对迭代数没有可测收益。

运行：python experiments/exp11_nn_initial_guess.py
输出：results/exp11_nn_initial_guess.json、figures/exp11_nn_initial_guess.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mom import assemble_excitation, assemble_impedance, circle_geometry, solve_dense  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
N_SEG = 200
K_MODE = 40                      # 81 个模态（-40..40）
KA_TRAIN = np.linspace(0.5, 20.0, 320)
KA_HELD = np.array([1.75, 4.25, 7.125, 10.375, 13.25, 16.875, 19.125, 19.875])
RTOL = 1e-8
MAXITER = 600
EPOCHS = 8000


def coefficients(J: np.ndarray, K: int = K_MODE) -> np.ndarray:
    n = J.size
    phi = 2.0 * np.pi * np.arange(n) / n
    ks = np.arange(-K, K + 1)
    return (np.exp(-1j * np.outer(ks, phi)) @ J) / n


def synthesize(c: np.ndarray, n: int, K: int = K_MODE) -> np.ndarray:
    phi = 2.0 * np.pi * np.arange(n) / n
    ks = np.arange(-K, K + 1)
    return np.exp(1j * np.outer(phi, ks)) @ c


def rotate_coeffs(c: np.ndarray, theta: float, K: int = K_MODE) -> np.ndarray:
    """J_θ(φ) = J_0(φ−θ) ⇒ c_k^θ = c_k · e^{−j k θ}（精确，无离散化）。"""
    ks = np.arange(-K, K + 1)
    return c * np.exp(-1j * ks * theta)


def gmres_count(Z, V, x0) -> dict:
    from scipy.sparse.linalg import LinearOperator, gmres

    counter = {"mv": 0}

    def mv(x):
        counter["mv"] += 1
        return Z @ x

    op = LinearOperator(Z.shape, matvec=mv, dtype=Z.dtype)
    n_iter = {"it": 0}

    def cb(_xk):
        n_iter["it"] += 1

    t0 = time.perf_counter()
    x, info = gmres(op, V, x0=x0, rtol=RTOL, atol=0.0, restart=min(60, N_SEG),
                    maxiter=MAXITER, callback=cb, callback_type="pr_norm")
    dt = time.perf_counter() - t0
    return {"iters": n_iter["it"], "matvecs": counter["mv"], "info": int(info),
            "rel_residual": float(np.linalg.norm(Z @ x - V) / np.linalg.norm(V)),
            "time_s": dt, "x": x}


def spectral_diagnostics(Z, V, J, target_rel: float = 1e-3) -> list[dict]:
    """同残差幅度、不同方向的初值对照（复核 H-1）。

    每个“非零扰动”都被缩放到 r0 = target_rel（相对 ||V||），从而隔离“方向”这一变量。
    说明：Z 是循环/正规矩阵（正规性缺陷 ~1e-15），Fourier 模态是其特征向量，
    单个特征向量必然 1 步收敛——这不是“正交性的功劳”。
    """
    n = J.size
    phi = 2.0 * np.pi * np.arange(n) / n
    w, vec = np.linalg.eig(Z)
    slow = vec[:, int(np.argmin(np.abs(w)))]

    def with_residual(direction):
        z = Z @ direction
        alpha = target_rel * np.linalg.norm(V) / np.linalg.norm(z)
        return J + alpha * direction

    rng = np.random.default_rng(7)
    rand = rng.normal(size=n) + 1j * rng.normal(size=n)
    rand /= np.linalg.norm(rand)

    cases = [
        ("zero", np.zeros(n, dtype=complex)),
        ("exact*(1-1e-3)", J * (1.0 - 1e-3)),
        ("Fourier mode (r0=1e-3)", with_residual(np.exp(2j * np.pi * np.arange(n) / n))),
        ("random direction (r0=1e-3)", with_residual(rand)),
        ("2-mode mixture (r0=1e-3)", with_residual(np.exp(2j * np.pi * np.arange(n) / n)
                                                   + np.exp(-2j * np.pi * np.arange(n) / n))),
        ("slowest eigenvector (r0=1e-3)", with_residual(slow)),
    ]
    out = []
    for label, x0 in cases:
        g = gmres_count(Z, V, x0)
        out.append({"init": label, "iters": g["iters"], "matvecs": g["matvecs"],
                    "init_rel": float(np.linalg.norm(Z @ x0 - V) / np.linalg.norm(V)),
                    "rel_residual": g["rel_residual"]})
    return out


def diag_only() -> int:
    """只重算谱诊断并回写 JSON（不重训 NN）。"""
    ka = float(KA_HELD[1])
    geom = circle_geometry(ka, N_SEG)
    Z = assemble_impedance(1.0, geom)
    V = assemble_excitation(1.0, geom, theta_i=0.0)
    J, _ = solve_dense(Z, V)
    diag = spectral_diagnostics(Z, V, J)
    p = RESULTS / "exp11_nn_initial_guess.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["gmres_sensitivity"] = diag
    d["meta"]["diag_note"] = ("gmres_sensitivity 由 --diag-only 在同一几何（ka=4.25）重算："
                              "非零扰动统一缩放到 r0=1e-3，隔离方向变量")
    d["meta"]["matrix_structure"] = {
        "circulant_deviation": float(np.max(np.abs(Z - np.roll(Z, (1, 1), axis=(0, 1))))),
        "normality_defect": float(np.max(np.abs(Z @ Z.conj().T - Z.conj().T @ Z))),
    }
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for x in diag:
        print(f"  {x['init']:<32s} {x['iters']:3d} 步  r0={x['init_rel']:.2e}")
    print(f"  循环偏差 {d['meta']['matrix_structure']['circulant_deviation']:.2e}，"
          f"正规性缺陷 {d['meta']['matrix_structure']['normality_defect']:.2e}")
    return 0


def main() -> int:
    torch = __import__("torch")
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    np.random.seed(0)

    print(f"生成训练数据：N={N_SEG}，{len(KA_TRAIN)} 个 ka，K={K_MODE} ...", flush=True)
    coeffs = []
    t0 = time.perf_counter()
    for i, ka in enumerate(KA_TRAIN):
        geom = circle_geometry(ka, N_SEG)
        Z = assemble_impedance(1.0, geom)
        V = assemble_excitation(1.0, geom, theta_i=0.0)
        J, _ = solve_dense(Z, V)
        coeffs.append(coefficients(J))
        if (i + 1) % 80 == 0:
            print(f"  {i + 1}/{len(KA_TRAIN)}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    coeffs = np.array(coeffs)
    print(f"  数据完成（{time.perf_counter() - t0:.0f}s）", flush=True)

    X = ((KA_TRAIN - KA_TRAIN.mean()) / KA_TRAIN.std()).astype(np.float32)[:, None]
    Yraw = np.hstack([coeffs.real, coeffs.imag]).astype(np.float64)
    Ymu, Ysd = Yraw.mean(axis=0), Yraw.std(axis=0)
    Ysd = np.where(Ysd > 1e-12, Ysd, 1.0)
    Y = ((Yraw - Ymu) / Ysd).astype(np.float32)

    net = nn.Sequential(nn.Linear(1, 256), nn.Tanh(), nn.Linear(256, 512), nn.Tanh(),
                        nn.Linear(512, Y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
    for ep in range(EPOCHS):
        opt.zero_grad()
        loss = ((net(Xt) - Yt) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
        if (ep + 1) % 2000 == 0:
            print(f"  ep {ep + 1}: train MSE {float(loss):.3e}", flush=True)
    net.eval()

    def predict_c(ka: float) -> np.ndarray:
        x = torch.tensor([[(ka - KA_TRAIN.mean()) / KA_TRAIN.std()]], dtype=torch.float32)
        with torch.no_grad():
            y = net(x)[0].numpy().astype(np.float64) * Ysd + Ymu
        n2 = coeffs.shape[1]
        return (y[:n2] + 1j * y[n2:]).astype(np.complex128)

    rows = []
    for ka in KA_HELD:
        geom = circle_geometry(float(ka), N_SEG)
        Z = assemble_impedance(1.0, geom)
        V = assemble_excitation(1.0, geom, theta_i=0.0)
        J_exact, _ = solve_dense(Z, V)
        c_exact = coefficients(J_exact)
        J_trunc = synthesize(c_exact, N_SEG)
        trunc = float(np.linalg.norm(J_trunc - J_exact) / np.linalg.norm(J_exact))
        c_nn = predict_c(float(ka))
        J_init = synthesize(c_nn, N_SEG)
        nn_excess = float(np.linalg.norm(J_init - J_trunc) / np.linalg.norm(J_trunc))
        init_rel = float(np.linalg.norm(Z @ J_init - V) / np.linalg.norm(V))
        gz = gmres_count(Z, V, np.zeros(N_SEG, dtype=complex))
        gn = gmres_count(Z, V, J_init)
        rows.append({"ka": float(ka), "trunc_error": trunc, "nn_excess_error": nn_excess,
                     "init_rel_residual": init_rel,
                     "iters_zero": gz["iters"], "iters_nn": gn["iters"],
                     "matvec_zero": gz["matvecs"], "matvec_nn": gn["matvecs"],
                     "res_zero": gz["rel_residual"], "res_nn": gn["rel_residual"]})
        print(f"  ka={ka:6.3f}: 截断 {trunc:.2e}  NN 超额 {nn_excess:.2e}  初值残差 {init_rel:.2e}  "
              f"迭代 {gz['iters']:2d}→{gn['iters']:2d}  matvec {gz['matvecs']:2d}→{gn['matvecs']:2d}",
              flush=True)

    # θ=π/3：Fourier 相移（精确），不再用 np.roll
    theta = np.pi / 3.0
    ka_theta = 10.0
    geom = circle_geometry(ka_theta, N_SEG)
    Z = assemble_impedance(1.0, geom)
    V = assemble_excitation(1.0, geom, theta_i=theta)
    J_exact, _ = solve_dense(Z, V)
    c_theta = rotate_coeffs(predict_c(ka_theta), theta)
    J_theta = synthesize(c_theta, N_SEG)
    rot_excess = float(np.linalg.norm(J_theta - J_exact) / np.linalg.norm(J_exact))
    gz = gmres_count(Z, V, np.zeros(N_SEG, dtype=complex))
    gr = gmres_count(Z, V, J_theta)
    print(f"  θ=π/3（ka=10）: 相移初值误差 {rot_excess:.2e}  "
          f"迭代 {gz['iters']}→{gr['iters']}  matvec {gz['matvecs']}→{gr['matvecs']}", flush=True)

    its_z = [r["iters_zero"] for r in rows]
    its_n = [r["iters_nn"] for r in rows]
    mv_z = [r["matvec_zero"] for r in rows]
    mv_n = [r["matvec_nn"] for r in rows]

    # GMRES 谱诊断：同残差幅度、不同方向（复核 H-1 要求）
    ka_diag = float(KA_HELD[1])
    geom_d = circle_geometry(ka_diag, N_SEG)
    Z_d = assemble_impedance(1.0, geom_d)
    V_d = assemble_excitation(1.0, geom_d, theta_i=0.0)
    J_d, _ = solve_dense(Z_d, V_d)
    diag = spectral_diagnostics(Z_d, V_d, J_d)
    print(f"  谱诊断（ka={ka_diag}）：" + "；".join(
        f"{d['init']} {d['iters']} 步/r0 {d['init_rel']:.1e}" for d in diag), flush=True)

    payload = {
        "meta": {"n_segments": N_SEG, "k_modes": K_MODE, "ka_train": [float(KA_TRAIN[0]), float(KA_TRAIN[-1]), len(KA_TRAIN)],
                 "ka_held": [float(x) for x in KA_HELD], "rtol": RTOL, "epochs": EPOCHS,
                 "note": "K=40（81 模态）下先报精确电流的截断误差、再报 NN 超额误差；"
                         "GMRES 用 LinearOperator 精确计 matvec；torch 单线程+deterministic；"
                         "θ=π/3 用 Fourier 相移（精确）",
                 "matrix_structure": {
                     "circulant_deviation": float(np.max(np.abs(Z_d - np.roll(Z_d, (1, 1), axis=(0, 1))))),
                     "normality_defect": float(np.max(np.abs(Z_d @ Z_d.conj().T - Z_d.conj().T @ Z_d))),
                 },
                 "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "rows": rows,
        "summary": {"iters_zero_mean": float(np.mean(its_z)), "iters_nn_mean": float(np.mean(its_n)),
                    "matvec_zero_mean": float(np.mean(mv_z)), "matvec_nn_mean": float(np.mean(mv_n)),
                    "iters_wins": int(sum(a < b for a, b in zip(its_n, its_z))),
                    "iters_losses": int(sum(a > b for a, b in zip(its_n, its_z))),
                    "iters_ties": int(sum(a == b for a, b in zip(its_n, its_z))),
                    "matvec_wins": int(sum(a < b for a, b in zip(mv_n, mv_z))),
                    "matvec_losses": int(sum(a > b for a, b in zip(mv_n, mv_z))),
                    "matvec_ties": int(sum(a == b for a, b in zip(mv_n, mv_z)))},
        "theta_pi_over_3": {"ka": ka_theta, "excess_error": rot_excess,
                            "iters_zero": gz["iters"], "iters_rot": gr["iters"],
                            "matvec_zero": gz["matvecs"], "matvec_rot": gr["matvecs"]},
        "gmres_sensitivity": diag,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp11_nn_initial_guess.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(rows)
    s = payload["summary"]
    print(f"\n  汇总：迭代 {s['iters_zero_mean']:.1f} vs {s['iters_nn_mean']:.1f} 步"
          f"（win {s['iters_wins']}/lose {s['iters_losses']}）；"
          f"matvec {s['matvec_zero_mean']:.1f} vs {s['matvec_nn_mean']:.1f}"
          f"（win {s['matvec_wins']}/lose {s['matvec_losses']}）；"
          f"θ=π/3 {gz['iters']}→{gr['iters']}")
    print("  已写入 results/exp11_nn_initial_guess.json / figures/exp11_nn_initial_guess.png")
    return 0


def make_figure(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(rows))
    axes[0].bar(x - 0.2, [r["matvec_zero"] for r in rows], width=0.4, label="zero init")
    axes[0].bar(x + 0.2, [r["matvec_nn"] for r in rows], width=0.4, label="NN init")
    axes[0].set_xticks(x, [f"{r['ka']:.2f}" for r in rows], rotation=45)
    axes[0].set_xlabel("ka (held out)")
    axes[0].set_ylabel("GMRES matvecs (rtol=1e-8)")
    axes[0].set_title("matvec cost: zero vs NN init")
    axes[0].grid(alpha=0.3, axis="y")
    axes[0].legend()
    axes[1].bar(x - 0.2, [r["trunc_error"] for r in rows], width=0.4, label="truncation (K=40)")
    axes[1].bar(x + 0.2, [r["nn_excess_error"] for r in rows], width=0.4, label="NN excess error")
    axes[1].set_xticks(x, [f"{r['ka']:.2f}" for r in rows], rotation=45)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("ka (held out)")
    axes[1].set_ylabel("relative error")
    axes[1].set_title("representation vs prediction error")
    axes[1].grid(alpha=0.3, axis="y")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "exp11_nn_initial_guess.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(diag_only() if "--diag-only" in sys.argv[1:] else main())
