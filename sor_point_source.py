#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二维格点点源模型中的 SOR 方法。

方程：
    -(laplacian) u + m^2 u = s
离散：
    (4+m^2)u_ij - u_{i+1,j} - u_{i-1,j}
    - u_{i,j+1} - u_{i,j-1} = s_ij

输出：
    figures/fig1_task1.png
    figures/fig2_m_slices.png
    figures/fig3_omega_scan_*.png
    figures/fig4_omega_vs_m.png
    figures/fig5_residual_curves.png
    results.txt
    report.md

依赖：
    pip install numpy matplotlib
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
TOL = 1.0e-6
MAX_ITER = 5000
N1 = 31
M1 = 0.5
OMEGA1 = 1.5
N_MAIN = 63
M_LIST = [0.2, 0.5, 1.0]
COARSE_OMEGAS = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 1.95]


# ---------------------------------------------------------------------------
# SOR
# ---------------------------------------------------------------------------
def point_source(N: int) -> np.ndarray:
    """返回包含边界一圈的源数组，中心内部格点源强为 1。"""
    s = np.zeros((N + 2, N + 2), dtype=float)
    c = N // 2
    s[c + 1, c + 1] = 1.0
    return s


def sor_solve(
    N: int,
    m: float,
    omega: float,
    *,
    tol: float = TOL,
    max_iter: int = MAX_ITER,
    history: bool = False,
) -> tuple[np.ndarray, int, float, bool, np.ndarray]:
    """
    逐点 SOR（固定 i 外层、j 内层的扫描顺序）。

    返回：
        u, iterations, final_residual, converged, residual_history
    """
    if not (0.0 < omega < 2.0):
        raise ValueError("SOR 要求 0 < omega < 2")

    u = np.zeros((N + 2, N + 2), dtype=float)
    s = point_source(N)
    denom = 4.0 + m * m
    hist: list[float] = []
    converged = False
    rmax = math.inf

    for k in range(max_iter):
        # 一次完整的逐点扫描；邻点使用本次扫描中已经更新的值。
        for i in range(1, N + 1):
            for j in range(1, N + 1):
                gs = (
                    s[i, j]
                    + u[i + 1, j]
                    + u[i - 1, j]
                    + u[i, j + 1]
                    + u[i, j - 1]
                ) / denom
                old = u[i, j]
                u[i, j] = old + omega * (gs - old)

        # 扫描结束后计算最大绝对残差。
        r = s[1:-1, 1:-1] - (
            denom * u[1:-1, 1:-1]
            - u[2:, 1:-1]
            - u[:-2, 1:-1]
            - u[1:-1, 2:]
            - u[1:-1, :-2]
        )
        rmax = float(np.max(np.abs(r)))
        if history:
            hist.append(rmax)

        if not math.isfinite(rmax):
            break
        if rmax < tol:
            converged = True
            iterations = k + 1
            return u, iterations, rmax, converged, np.asarray(hist)

    iterations = max_iter
    return u, iterations, rmax, converged, np.asarray(hist)


def interior(U: np.ndarray) -> np.ndarray:
    return U[1:-1, 1:-1]


def symmetry_error(U: np.ndarray) -> float:
    """水平翻转、垂直翻转、180 度旋转下的最大差异。"""
    A = interior(U)
    e1 = float(np.max(np.abs(A - A[::-1, :])))
    e2 = float(np.max(np.abs(A - A[:, ::-1])))
    e3 = float(np.max(np.abs(A - A[::-1, ::-1])))
    return max(e1, e2, e3)


def center_value(U: np.ndarray, N: int) -> float:
    c = N // 2
    return float(U[c + 1, c + 1])


def horizontal_slice(U: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    """穿过源点的水平截面 u(i,j0)，返回 (相对 x, u)。"""
    c = N // 2
    x = np.arange(-c, N - c, dtype=float)
    y = np.asarray(U[1:-1, c + 1], dtype=float)
    return x, y


def efold_distance(U: np.ndarray, N: int) -> float:
    """
    沿正 x 方向，归一化响应首次降到 e^{-1} 以下的距离。
    用相邻格点线性插值，返回以格点间距为单位的非整数距离。
    """
    c = N // 2
    vals = np.asarray(U[c + 1 : N + 1, c + 1], dtype=float)
    vals = vals / vals[0]
    target = math.exp(-1.0)
    for k in range(1, len(vals)):
        if vals[k] < target:
            v0, v1 = vals[k - 1], vals[k]
            if v0 == v1:
                return float(k)
            frac = (target - v0) / (v1 - v0)
            return float(k - 1 + frac)
    return float("nan")


# ---------------------------------------------------------------------------
# 直接解验证
# ---------------------------------------------------------------------------
def direct_solve(N: int, m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造 A u = b，用 numpy 直接求解，返回 (u, A, b)。"""
    n = N * N
    A = np.zeros((n, n), dtype=float)
    b = np.zeros(n, dtype=float)
    denom = 4.0 + m * m

    for i in range(N):
        for j in range(N):
            p = i * N + j
            A[p, p] = denom
            if i > 0:
                A[p, p - N] = -1.0
            if i < N - 1:
                A[p, p + N] = -1.0
            if j > 0:
                A[p, p - 1] = -1.0
            if j < N - 1:
                A[p, p + 1] = -1.0

    c = N // 2
    b[c * N + c] = 1.0
    sol = np.linalg.solve(A, b)
    return sol.reshape(N, N), A, b


def theoretical_omega(N: int, m: float) -> tuple[float, float]:
    """方形网格五点 Laplacian 的 Jacobi 谱半径和理论最优 SOR 参数。"""
    rho_j = 4.0 / (4.0 + m * m) * math.cos(math.pi / (N + 1))
    omega_th = 2.0 / (1.0 + math.sqrt(max(0.0, 1.0 - rho_j * rho_j)))
    return omega_th, rho_j


# ---------------------------------------------------------------------------
# 扫描
# ---------------------------------------------------------------------------
def scan_omegas(N: int, m: float, omegas: list[float]) -> list[dict]:
    rows = []
    for omega in omegas:
        u, it, res, conv, _ = sor_solve(N, m, omega, history=False)
        rows.append(
            {
                "omega": float(omega),
                "iters": int(it),
                "residual": float(res),
                "converged": bool(conv),
            }
        )
        print(
            f"  omega={omega:.3f}: iters={it}, "
            f"res={res:.3e}, converged={conv}"
        )
    return rows


def best_row(rows: list[dict]) -> dict:
    converged = [r for r in rows if r["converged"]]
    if converged:
        return min(converged, key=lambda r: r["iters"])
    return min(rows, key=lambda r: r["residual"])


def scan_with_fine(N: int, m: float) -> dict:
    """粗扫 + 在最优点附近细扫。"""
    print(f"Scanning omega for N={N}, m={m} ...")
    coarse = scan_omegas(N, m, COARSE_OMEGAS)
    b0 = best_row(coarse)["omega"]

    if b0 <= 1.0 + 1.0e-12:
        fine_grid = np.arange(1.0, 1.061, 0.01)
    elif b0 >= 1.95 - 1.0e-12:
        fine_grid = np.arange(1.90, 1.951, 0.01)
    else:
        lo = max(1.0, b0 - 0.06)
        hi = min(1.95, b0 + 0.06)
        fine_grid = np.arange(lo, hi + 1.0e-9, 0.01)

    print(f"Fine scan around omega={b0:.3f} ...")
    fine = scan_omegas(N, m, [round(float(x), 4) for x in fine_grid])

    # 合并去重
    merged: dict[float, dict] = {}
    for r in coarse + fine:
        merged[round(r["omega"], 4)] = r
    rows = sorted(merged.values(), key=lambda r: r["omega"])
    best = best_row(rows)
    gs = min(rows, key=lambda r: abs(r["omega"] - 1.0))
    theory, rho = theoretical_omega(N, m)

    return {
        "N": N,
        "m": m,
        "coarse": coarse,
        "fine": fine,
        "rows": rows,
        "best": best,
        "gs": gs,
        "ratio": gs["iters"] / max(best["iters"], 1),
        "theory": theory,
        "rho_j": rho,
        "coarse_best": b0,
    }


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def plot_task1(U: np.ndarray, N: int, it: int, res: float, outdir: Path) -> Path:
    A = interior(U)
    x, y = horizontal_slice(U, N)
    c = N // 2

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    im = axes[0].imshow(
        A,
        origin="lower",
        cmap="viridis",
        extent=[0.5, N + 0.5, 0.5, N + 0.5],
    )
    axes[0].plot(c + 1, c + 1, "r+", ms=12, mew=2)
    axes[0].set_title(f"u(i,j), N={N}, m={M1}, omega={OMEGA1}")
    axes[0].set_xlabel("i")
    axes[0].set_ylabel("j")
    fig.colorbar(im, ax=axes[0], label="u")

    axes[1].plot(x, y, "o-", ms=3, lw=1.2)
    axes[1].axhline(y[c] * math.exp(-1.0), color="r", ls="--", lw=0.8, label=r"$u_0/e$")
    axes[1].set_xlim(-N / 2, N / 2)
    axes[1].set_xlabel("distance from source (grid points)")
    axes[1].set_ylabel("u")
    axes[1].set_title(f"horizontal slice, iterations={it}, residual={res:.2e}")
    axes[1].grid(alpha=0.25, linewidth=0.5)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    path = outdir / "fig1_task1.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_m_slices(slices: dict[float, tuple[np.ndarray, np.ndarray]], outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for m in M_LIST:
        x, y = slices[m]
        c = len(y) // 2
        r = np.arange(c + 1, dtype=float)
        yn = y[c:] / y[c]
        ax.plot(r, yn, "o-", ms=3, lw=1.2, label=f"m={m}")
    ax.axhline(math.exp(-1.0), color="k", ls="--", lw=0.8, label=r"$e^{-1}$")
    ax.set_xlabel("distance from source (grid points)")
    ax.set_ylabel(r"$u(i,j_0)/u(i_0,j_0)$")
    ax.set_title("Normalized response for different m (N=63)")
    ax.set_xlim(0, 20)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend()
    fig.tight_layout()
    path = outdir / "fig2_m_slices.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_omega_scan(scan: dict, outdir: Path, label: str) -> Path:
    rows = scan["rows"]
    coarse = {round(r["omega"], 4) for r in scan["coarse"]}
    fine = {round(r["omega"], 4) for r in scan["fine"]}

    fig, ax = plt.subplots(figsize=(7, 4.8))
    for r in rows:
        w = round(r["omega"], 4)
        marker = "o" if w in coarse else "."
        color = "tab:blue" if w in coarse else "tab:red"
        ax.plot(r["omega"], max(r["iters"], 1), marker, color=color, ms=5 if marker == "o" else 3)
    ax.axvline(scan["best"]["omega"], color="tab:green", ls="--", lw=1.0,
               label=f"best omega={scan['best']['omega']:.2f}")
    ax.axvline(scan["theory"], color="k", ls=":", lw=1.0,
               label=f"theory omega={scan['theory']:.3f}")
    ax.set_xlabel(r"$\omega$")
    ax.set_ylabel("full sweeps")
    ax.set_title(f"Iterations vs omega, {label}")
    ax.set_yscale("log")
    ax.grid(alpha=0.25, which="both", linewidth=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = outdir / f"fig3_omega_scan_{scan['m']:.1f}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_omega_vs_m(scans: dict[float, dict], outdir: Path) -> Path:
    ms = sorted(scans)
    best = [scans[m]["best"]["omega"] for m in ms]
    theory = [scans[m]["theory"] for m in ms]
    iters = [scans[m]["best"]["iters"] for m in ms]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(ms, best, "o-", label="experiment")
    axes[0].plot(ms, theory, "s--", label="theory")
    axes[0].set_xlabel("m")
    axes[0].set_ylabel(r"best $\omega$")
    axes[0].set_title("Best omega vs m")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(ms, iters, "o-")
    axes[1].set_xlabel("m")
    axes[1].set_ylabel("iterations at best omega")
    axes[1].set_title("Convergence cost vs m")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    path = outdir / "fig4_omega_vs_m.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_residual_curves(curves: dict[float, np.ndarray], outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for w, hist in curves.items():
        ax.semilogy(np.arange(1, len(hist) + 1), hist, lw=1.2, label=rf"$\omega={w:.2f}$")
    ax.axhline(TOL, color="k", ls="--", lw=0.8, label=r"$10^{-6}$")
    ax.set_xlabel("full sweeps")
    ax.set_ylabel(r"$\|r\|_\infty$")
    ax.set_title("Residual convergence (N=63, m=0.5)")
    ax.grid(alpha=0.25, which="both", linewidth=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = outdir / "fig5_residual_curves.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def build_report(
    task1: dict,
    validation: dict,
    m_results: dict,
    scans: dict,
    task1_fig: Path,
    m_fig: Path,
    omega_figs: dict,
    omega_m_fig: Path,
    residual_fig: Path,
) -> str:
    lines: list[str] = []
    lines.append("# 二维格点点源模型中的 SOR 方法\n")
    lines.append("## 1. 模型与算法\n")
    lines.append(
        "离散方程为\n\n"
        "$$(4+m^2)u_{i,j}-u_{i+1,j}-u_{i-1,j}"
        "-u_{i,j+1}-u_{i,j-1}=s_{i,j}.$$\n\n"
        "边界固定为 0，中心内部格点放单位源。采用固定顺序逐点 SOR：\n\n"
        "$$u^{GS}_{i,j}=\\frac{s_{i,j}+u_{i+1,j}+u_{i-1,j}"
        "+u_{i,j+1}+u_{i,j-1}}{4+m^2},$$\n\n"
        "$$u^{new}_{i,j}=(1-\\omega)u^{old}_{i,j}+\\omega u^{GS}_{i,j}.$$\n\n"
        "每完成一次全格点扫描，用残差的无穷范数判断是否满足 "
        "\(\\|r\\|_\\infty<10^{-6}\)。\n"
    )

    lines.append("## 2. 程序验证（N=9 直接解对照）\n")
    lines.append(
        "在 N=9、m=0.5 时构造稀疏矩阵 A 和右端 b，用 numpy 直接求解，"
        "并与从零初值出发的 SOR 解比较。\n\n"
        f"- 直接解与 SOR 解的最大差：`{validation['err']:.3e}`；\n"
        f"- SOR 最终残差：`{validation['res']:.3e}`；\n"
        f"- SOR 扫描次数：`{validation['iters']}`；\n"
        f"- 直接解与 SOR 解的对称性误差：`{validation['sym_ref']:.3e}`，"
        f"`{validation['sym_sor']:.3e}`。\n\n"
        "两者使用相同的五点差分、相同的边界条件和相同的源项；"
        "小网格直接解说明 SOR 程序没有符号或索引错误。\n"
    )

    lines.append("## 3. 任务 1：N=31, m=0.5, omega=1.5\n")
    lines.append(f"![任务 1]({task1_fig.as_posix()})\n")
    lines.append(
        f"- 响应最大格点：内部 1-based 坐标 ({task1['peak_idx'][0]}, {task1['peak_idx'][1]})；\n"
        f"- 最大响应：`{task1['peak']:.6f}`；\n"
        f"- 源点值：`{task1['center']:.6f}`；\n"
        f"- 最终残差：`{task1['res']:.3e}`；\n"
        f"- 完整扫描次数：`{task1['iters']}`；\n"
        f"- 对称性误差：`{task1['sym']:.3e}`。\n\n"
        "最大响应出现在源点；离开源点后响应单调下降，并近似具有"
        "关于源点的水平、垂直和 180 度旋转对称性。\n"
    )

    lines.append("## 4. 任务 2：m 对响应范围的影响（N=63）\n")
    lines.append(f"![不同 m 的归一化响应]({m_fig.as_posix()})\n")
    lines.append("| m | 中心值 | e 折叠距离（格点） | 迭代次数 | 最终残差 |")
    lines.append("|---:|---:|---:|---:|---:|")
    for m in M_LIST:
        r = m_results[m]
        lines.append(
            f"| {m:.1f} | {r['center']:.6f} | {r['efold']:.2f} | "
            f"{r['iters']} | {r['res']:.2e} |"
        )
    lines.append("")
    lines.append(
        "m 越大，响应随距离下降越快，e 折叠距离越短。m 较小时响应范围大，"
        "更容易受到有限边界的影响：边界固定为零会把远处的响应压低，"
        "因此 N=63 的结果在大 m 时比较可靠，而在 m=0.2 时只能看作"
        "有限区域内的有效响应。\n"
    )

    lines.append("## 5. 任务 3：omega 扫描（N=63, m=0.5）\n")
    lines.append(f"![omega 扫描]({omega_figs[0.5].as_posix()})\n")
    s05 = scans[0.5]
    lines.append(
        f"- 粗扫最佳：`omega={s05['coarse_best']:.2f}`；\n"
        f"- 细扫最佳：`omega={s05['best']['omega']:.2f}`，"
        f"迭代次数 `{s05['best']['iters']}`；\n"
        f"- Gauss–Seidel（omega=1）迭代次数：`{s05['gs']['iters']}`；\n"
        f"- 相对 GS 的迭代次数比：`S={s05['ratio']:.2f}`；\n"
        f"- 理论值 `omega_th={s05['theory']:.4f}`，"
        f"`rho_J={s05['rho_j']:.5f}`。\n\n"
        "omega 接近 2 时收敛速度明显变差，甚至可能超过最大迭代次数。"
        "合适的 omega 约在 1.4–1.6；与 omega=1 的 Gauss–Seidel 相比，"
        "最佳 SOR 的扫描次数显著减少。粗扫和细扫的最佳值可能略有不同，"
        "这是扫描间隔、残差阈值和离散化共同造成的。\n"
    )

    lines.append("## 6. 任务 4：m 对最佳 omega 的影响\n")
    lines.append(f"![最佳 omega 与 m]({omega_m_fig.as_posix()})\n")
    lines.append(
        "| m | 实验最佳 omega | 对应迭代次数 | GS 迭代次数 | 比值 S | 理论 omega |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for m in M_LIST:
        s = scans[m]
        lines.append(
            f"| {m:.1f} | {s['best']['omega']:.2f} | {s['best']['iters']} | "
            f"{s['gs']['iters']} | {s['ratio']:.2f} | {s['theory']:.4f} |"
        )
    lines.append("")
    lines.append(
        "m 增大时，Jacobi 谱半径减小，理论最优 omega 也随之减小；"
        "实验趋势与理论一致。实验最佳值仍会受到扫描步长和停止阈值的影响，"
        "所以不要求与理论公式完全一致。\n"
    )

    lines.append("## 7. 残差收敛曲线（选做）\n")
    lines.append(f"![残差曲线]({residual_fig.as_posix()})\n")
    lines.append(
        "图中给出 N=63、m=0.5 时 omega=1.0、1.5、1.9 的残差随扫描次数"
        "的变化。omega=1 收敛最慢，omega=1.5 接近最佳值，omega=1.9 "
        "因过大而收敛变慢。\n"
    )

    lines.append("## 8. 讨论与局限\n")
    lines.append(
        "1. 本模型是二维标量场在格点上的经典差分方程，不是 QCD 模拟；"
        "m 只是控制响应衰减的有效质量参数。\n"
        "2. 边界固定为零会截断长程响应。m 越小，响应范围越大，"
        "有限 N 的影响越明显。\n"
        "3. SOR 的最佳 omega 与网格、m、扫描顺序和残差阈值有关；"
        "理论公式只适用于本问题的标准方形网格五点差分。\n"
        "4. 残差小于 10^-6 只说明离散方程基本解出，不等于连续问题"
        "的误差小于 10^-6；网格间距 h=1，离散误差本身可能更大。\n"
    )
    lines.append("## 9. 复现\n")
    lines.append("```bash\npip install -r requirements.txt\npython sor_point_source.py\n```\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main() -> None:
    outdir = Path("figures")
    outdir.mkdir(parents=True, exist_ok=True)

    # 任务 1
    print("Task 1: N=31, m=0.5, omega=1.5 ...")
    U1, it1, res1, conv1, hist1 = sor_solve(N1, M1, OMEGA1, history=True)
    A1 = interior(U1)
    peak_flat = int(np.argmax(A1))
    pi, pj = np.unravel_index(peak_flat, A1.shape)
    task1 = {
        "peak": float(A1[pi, pj]),
        "peak_idx": (pi + 1, pj + 1),
        "center": center_value(U1, N1),
        "res": res1,
        "iters": it1,
        "sym": symmetry_error(U1),
    }
    fig1 = plot_task1(U1, N1, it1, res1, outdir)

    # 任务 2
    print("Task 2: N=63, m=0.2,0.5,1.0 ...")
    m_results: dict[float, dict] = {}
    slices: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for m in M_LIST:
        U, it, res, conv, _ = sor_solve(N_MAIN, m, 1.5)
        m_results[m] = {
            "center": center_value(U, N_MAIN),
            "efold": efold_distance(U, N_MAIN),
            "iters": it,
            "res": res,
            "converged": conv,
        }
        slices[m] = horizontal_slice(U, N_MAIN)
    fig2 = plot_m_slices(slices, outdir)

    # 任务 3
    print("Task 3: N=63, m=0.5 omega scan ...")
    scan05 = scan_with_fine(N_MAIN, 0.5)
    fig3_05 = plot_omega_scan(scan05, outdir, "N=63, m=0.5")

    # 任务 4
    print("Task 4: omega scans for m=0.2,1.0 ...")
    scans = {0.5: scan05}
    omega_figs = {0.5: fig3_05}
    for m in [0.2, 1.0]:
        scans[m] = scan_with_fine(N_MAIN, m)
        omega_figs[m] = plot_omega_scan(scans[m], outdir, f"N=63, m={m:.1f}")

    fig4 = plot_omega_vs_m(scans, outdir)

    # 残差曲线（选做）：取 omega=1.0、1.5、1.9
    print("Residual curves ...")
    curves = {}
    for w in [1.0, 1.5, 1.9]:
        _, _, _, _, hist = sor_solve(N_MAIN, 0.5, w, history=True)
        curves[w] = hist
    fig5 = plot_residual_curves(curves, outdir)

    # 验证：N=9 直接解
    print("Validation: N=9 direct solve ...")
    Uref, _, _ = direct_solve(9, 0.5)
    Usor, itv, resv, convv, _ = sor_solve(9, 0.5, 1.5, tol=1.0e-10, max_iter=10000)
    err = float(np.max(np.abs(interior(Usor) - Uref)))
    validation = {
        "err": err,
        "res": resv,
        "iters": itv,
        "sym_ref": symmetry_error(np.pad(Uref, 1)),
        "sym_sor": symmetry_error(Usor),
    }

    report = build_report(
        task1,
        validation,
        m_results,
        scans,
        fig1,
        fig2,
        omega_figs,
        fig4,
        fig5,
    )
    Path("report.md").write_text(report, encoding="utf-8")

    with Path("results.txt").open("w", encoding="utf-8") as f:
        f.write("SOR point-source model: numerical summary\n")
        f.write("=" * 60 + "\n")
        f.write(f"Task 1: N={N1}, m={M1}, omega={OMEGA1}\n")
        f.write(
            f"  peak={task1['peak']:.6f}, center={task1['center']:.6f}, "
            f"iters={task1['iters']}, residual={task1['res']:.3e}, "
            f"symmetry_error={task1['sym']:.3e}\n"
        )
        f.write("\nValidation N=9:\n")
        f.write(
            f"  max_abs_error={validation['err']:.3e}, "
            f"iters={validation['iters']}, residual={validation['res']:.3e}\n"
        )
        f.write("\nTask 2:\n")
        for m in M_LIST:
            r = m_results[m]
            f.write(
                f"  m={m}: center={r['center']:.6f}, efold={r['efold']:.3f}, "
                f"iters={r['iters']}, res={r['res']:.3e}\n"
            )
        f.write("\nOmega scans:\n")
        for m in M_LIST:
            s = scans[m]
            f.write(
                f"  m={m}: best_omega={s['best']['omega']:.3f}, "
                f"iters={s['best']['iters']}, GS={s['gs']['iters']}, "
                f"S={s['ratio']:.3f}, theory={s['theory']:.4f}, "
                f"rho_J={s['rho_j']:.5f}\n"
            )
            f.write("    all rows:\n")
            for r in s["rows"]:
                f.write(
                    f"      omega={r['omega']:.3f}, iters={r['iters']}, "
                    f"res={r['residual']:.3e}, converged={r['converged']}\n"
                )

    print(report)
    print("Saved: report.md, results.txt, figures/")


if __name__ == "__main__":
    main()
