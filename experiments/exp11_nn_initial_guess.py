# -*- coding: utf-8 -*-
"""R2 补强：NN 预测表面电流作为迭代初值 vs 零初值（exp11）。

背景（题目要求对照 R2 的风险）：本项目原来的 NN 只预测“块秩”，严格读题
“用神经网络模型来**求解**”时可能被判为查表器。本实验做一个最小但真实的补强：

  1. 圆是旋转对称的 ⇒ Z 只依赖 ka，不依赖入射角；对每个 ka 只装配一次 Z；
  2. 取 θ=0 的 MoM 电流 J0，用沿圆周的傅里叶系数（K=12，25 个复模态）表示；
  3. 训练 MLP：ka → 傅里叶系数（50 个实数输出）；
  4. 在**留出的 ka** 上：NN 预测系数 → 合成 J_init → 与零初值分别跑 GMRES
     （rtol=1e-8），比较收敛迭代数；
  5. 对 θ=π/3：J_init 按圆周旋转（物理上精确），同样对比。

⚠️ 诚实口径：这是**小规模演示**（N=200、ka≤20、单圆），不是完整求解器；
   若某些 ka 上 NN 初值反而更慢，照实报。

运行：python experiments/exp11_nn_initial_guess.py [--quick]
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
K_MODE = 12
KA_TRAIN = np.linspace(0.5, 20.0, 320)
KA_HELD = np.array([1.75, 4.25, 7.125, 10.375, 13.25, 16.875, 19.125, 19.875])
RTOL = 1e-8
MAXITER = 600


def coefficients(J: np.ndarray, K: int = K_MODE) -> np.ndarray:
    """沿圆周的傅里叶系数 c_k = (1/N) Σ_m J[m] e^{-j k φ_m}，k=-K..K（25 个复数）。"""
    n = J.size
    phi = 2.0 * np.pi * np.arange(n) / n
    ks = np.arange(-K, K + 1)
    return (np.exp(-1j * np.outer(ks, phi)) @ J) / n


def synthesize(c: np.ndarray, n: int, K: int = K_MODE) -> np.ndarray:
    phi = 2.0 * np.pi * np.arange(n) / n
    ks = np.arange(-K, K + 1)
    return np.exp(1j * np.outer(phi, ks)) @ c


def gmres_count(Z, V, x0) -> dict:
    from scipy.sparse.linalg import gmres

    state = {"it": 0}

    def cb(_xk):
        state["it"] += 1

    t0 = time.perf_counter()
    x, info = gmres(Z, V, x0=x0, rtol=RTOL, atol=0.0, restart=min(60, N_SEG),
                    maxiter=MAXITER, callback=cb, callback_type="pr_norm")
    dt = time.perf_counter() - t0
    rel = float(np.linalg.norm(Z @ x - V) / np.linalg.norm(V))
    return {"iters": state["it"], "info": int(info), "rel_residual": rel,
            "time_s": dt, "x": x}


def main(argv: list[str]) -> int:
    quick = "--quick" in argv
    torch = __import__("torch")
    import torch.nn as nn

    print(f"生成训练数据：N={N_SEG}，{len(KA_TRAIN)} 个 ka ...", flush=True)
    coeffs = []
    t0 = time.perf_counter()
    for i, ka in enumerate(KA_TRAIN):
        geom = circle_geometry(ka, N_SEG)
        Z = assemble_impedance(1.0, geom)
        V = assemble_excitation(1.0, geom, theta_i=0.0)
        J, _ = solve_dense(Z, V)
        coeffs.append(coefficients(J))
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(KA_TRAIN)}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    coeffs = np.array(coeffs)
    print(f"  数据完成（{time.perf_counter() - t0:.0f}s）", flush=True)

    # 重构检查：只用 25 个模态能表示多少电流
    geom0 = circle_geometry(KA_TRAIN[0], N_SEG)
    Z0 = assemble_impedance(1.0, geom0)
    V0 = assemble_excitation(1.0, geom0, theta_i=0.0)
    J0, _ = solve_dense(Z0, V0)
    rec = synthesize(coefficients(J0), N_SEG)
    rec_err = float(np.linalg.norm(rec - J0) / np.linalg.norm(J0))
    print(f"  25 模态重构误差（ka={KA_TRAIN[0]:.2f}）：{rec_err:.2e}")

    X = ((KA_TRAIN - KA_TRAIN.mean()) / KA_TRAIN.std()).astype(np.float32)[:, None]
    Yraw = np.hstack([coeffs.real, coeffs.imag]).astype(np.float64)
    Ymu, Ysd = Yraw.mean(axis=0), Yraw.std(axis=0)
    Ysd = np.where(Ysd > 1e-12, Ysd, 1.0)
    Y = ((Yraw - Ymu) / Ysd).astype(np.float32)
    net = nn.Sequential(nn.Linear(1, 128), nn.Tanh(), nn.Linear(128, 256), nn.Tanh(),
                        nn.Linear(256, Y.shape[1]))
    torch.manual_seed(0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, Yt = torch.as_tensor(X), torch.as_tensor(Y)
    epochs = 200 if quick else 5000
    for ep in range(epochs):
        opt.zero_grad()
        loss = ((net(Xt) - Yt) ** 2).mean()
        loss.backward()
        opt.step()
        if (ep + 1) % 500 == 0:
            print(f"  ep {ep + 1}: train MSE {float(loss):.3e}", flush=True)
    net.eval()

    def predict_J(ka: float) -> np.ndarray:
        x = torch.tensor([[(ka - KA_TRAIN.mean()) / KA_TRAIN.std()]], dtype=torch.float32)
        with torch.no_grad():
            y = net(x)[0].numpy().astype(np.float64) * Ysd + Ymu
        n2 = coeffs.shape[1]
        c = (y[:n2] + 1j * y[n2:]).astype(np.complex128)
        return synthesize(c, N_SEG)

    rows = []
    for ka in KA_HELD:
        geom = circle_geometry(float(ka), N_SEG)
        Z = assemble_impedance(1.0, geom)
        V = assemble_excitation(1.0, geom, theta_i=0.0)
        J_exact, _ = solve_dense(Z, V)
        J_init = predict_J(float(ka))
        init_rel = float(np.linalg.norm(Z @ J_init - V) / np.linalg.norm(V))
        true_rel = float(np.linalg.norm(J_init - J_exact) / np.linalg.norm(J_exact))
        gz = gmres_count(Z, V, np.zeros(N_SEG, dtype=complex))
        gn = gmres_count(Z, V, J_init)
        rows.append({"ka": float(ka), "init_rel_residual": init_rel,
                     "init_rel_error": true_rel,
                     "iters_zero": gz["iters"], "iters_nn": gn["iters"],
                     "res_zero": gz["rel_residual"], "res_nn": gn["rel_residual"],
                     "time_zero_s": gz["time_s"], "time_nn_s": gn["time_s"]})
        print(f"  ka={ka:6.3f}: 初始相对残差 {init_rel:.2e}（电流误差 {true_rel:.2e}）  "
              f"GMRES 零初值 {gz['iters']:3d} → NN 初值 {gn['iters']:3d}", flush=True)

    # 入射角 π/3：把 ka=10 的 J_init 旋转过去，验证物理旋转是否成立
    theta = np.pi / 3.0
    ka_theta = 10.0
    geom = circle_geometry(ka_theta, N_SEG)
    Z = assemble_impedance(1.0, geom)
    V = assemble_excitation(1.0, geom, theta_i=theta)
    J_exact, _ = solve_dense(Z, V)
    J0_init = predict_J(ka_theta)
    shift = int(round(theta * N_SEG / (2.0 * np.pi)))
    J_rot = np.roll(J0_init, shift)          # J_θ[m] = J_0[m - shift] ⇒ np.roll(+shift)
    rot_err = float(np.linalg.norm(J_rot - J_exact) / np.linalg.norm(J_exact))
    gz = gmres_count(Z, V, np.zeros(N_SEG, dtype=complex))
    gr = gmres_count(Z, V, J_rot)
    print(f"  θ=π/3（ka=10）: 旋转初值误差 {rot_err:.2e}  "
          f"GMRES 零初值 {gz['iters']} → 旋转初值 {gr['iters']}", flush=True)

    its_z = [r["iters_zero"] for r in rows]
    its_n = [r["iters_nn"] for r in rows]

    # 诊断：GMRES 对"初始残差"的敏感度（解释为什么 NN 初值收益有限）
    ka_diag = float(KA_HELD[1])
    geom_d = circle_geometry(ka_diag, N_SEG)
    Z_d = assemble_impedance(1.0, geom_d)
    V_d = assemble_excitation(1.0, geom_d, theta_i=0.0)
    J_d, _ = solve_dense(Z_d, V_d)
    diag = []
    for eps in (0.0, 1e-3, 1e-2):
        x0 = np.zeros(N_SEG, dtype=complex) if eps == 0 else J_d * (1.0 - eps)
        g = gmres_count(Z_d, V_d, x0)
        diag.append({"scale_error": eps, "iters": g["iters"],
                     "init_rel": float(np.linalg.norm(Z_d @ x0 - V_d) / np.linalg.norm(V_d))})
    print(f"  诊断（ka={ka_diag}）：零初值 {diag[0]['iters']} 步；"
          f"1e-3 缩放 {diag[1]['iters']} 步；1e-2 缩放 {diag[2]['iters']} 步", flush=True)
    payload = {
        "meta": {"n_segments": N_SEG, "k_modes": K_MODE, "ka_train": [float(KA_TRAIN[0]), float(KA_TRAIN[-1]), len(KA_TRAIN)],
                 "ka_held": [float(x) for x in KA_HELD], "rtol": RTOL,
                 "epochs": epochs, "reconstruction_error": rec_err,
                 "note": "NN 预测 J 的傅里叶系数作为 GMRES 初值；圆旋转对称 ⇒ 每个 ka 只装配一次 Z",
                 "at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        "rows": rows,
        "summary": {"iters_zero_mean": float(np.mean(its_z)), "iters_nn_mean": float(np.mean(its_n)),
                    "wins": int(sum(a < b for a, b in zip(its_n, its_z))),
                    "losses": int(sum(a > b for a, b in zip(its_n, its_z)))},
        "theta_pi_over_3": {"ka": ka_theta, "rot_err": rot_err,
                            "iters_zero": gz["iters"], "iters_rot": gr["iters"]},
        "gmres_sensitivity": diag,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp11_nn_initial_guess.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figure(rows)
    s = payload["summary"]
    print(f"\n  汇总：零初值 {s['iters_zero_mean']:.1f} 步 vs NN 初值 {s['iters_nn_mean']:.1f} 步；"
          f"NN 更好 {s['wins']}/{len(rows)}、更差 {s['losses']}/{len(rows)}；"
          f"θ=π/3：{gz['iters']} → {gr['iters']}")
    print("  已写入 results/exp11_nn_initial_guess.json / figures/exp11_nn_initial_guess.png")
    return 0


def make_figure(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["iters_zero"] for r in rows], width=0.4, label="zero init")
    ax.bar(x + 0.2, [r["iters_nn"] for r in rows], width=0.4, label="NN init")
    ax.set_xticks(x, [f"{r['ka']:.2f}" for r in rows], rotation=45)
    ax.set_xlabel("ka (held out)")
    ax.set_ylabel("GMRES iterations (rtol=1e-8)")
    ax.set_title("initial guess: zero vs NN-predicted current")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "exp11_nn_initial_guess.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
