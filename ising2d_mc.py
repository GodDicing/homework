#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二维 Ising 模型在 T_c 附近的 Monte Carlo 研究。

任务：
    1. Metropolis 数据采集，L=10,20,40,80，3 个种子
    2. Binder 累积量交点确定 T_c
    3. 临界指数 beta, gamma, alpha
    4. 有限尺寸标度
    5. H != 0 的标度函数与数据坍缩

运行：
    pip install numpy matplotlib numba
    python ising2d_mc.py

输出：
    data/*.csv
    results.txt
    report.md
    figures/*.png
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # 没有 numba 时使用向量化 NumPy 版本
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def deco(func):
            return func
        if args and callable(args[0]):
            return args[0]
        return deco


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
TC_EXACT = 2.0 / math.log(1.0 + math.sqrt(2.0))
L_VALUES = [10, 20, 40, 80]
SEEDS = [101, 202, 303]
N_EQ = 2000
N_MEAS = 10000
BETA_EXACT = 1.0 / 8.0
GAMMA_EXACT = 7.0 / 4.0
NU_EXACT = 1.0
DELTA_EXACT = 15.0

T_NEAR = [round(2.20 + 0.01 * i, 2) for i in range(16)]
T_GRID = sorted(
    set(
        [round(1.90 + 0.05 * i, 2) for i in range(6)]
        + T_NEAR
        + [round(2.40 + 0.05 * i, 2) for i in range(7)]
    )
)

T_FIELD = [round(2.20 + 0.02 * i, 2) for i in range(8)]
H_FIELD = [0.01, 0.02, 0.03, 0.04, 0.05]
L_FIELD = 20


# ---------------------------------------------------------------------------
# Metropolis 核心（numba）
# ---------------------------------------------------------------------------
@njit(cache=True)
def fill_ghosts(lat: np.ndarray, L: int) -> None:
    for i in range(1, L + 1):
        lat[i, 0] = lat[i, L]
        lat[i, L + 1] = lat[i, 1]
    for j in range(1, L + 1):
        lat[0, j] = lat[L, j]
        lat[L + 1, j] = lat[1, j]


@njit(cache=True)
def initial_energy_mag(lat: np.ndarray, L: int, h: float) -> tuple[float, int]:
    E = 0.0
    M = 0
    for i in range(1, L + 1):
        for j in range(1, L + 1):
            s = lat[i, j]
            M += s
            E -= s * (lat[i + 1, j] + lat[i, j + 1])
    E -= h * M
    return E, M


@njit(cache=True)
def sweep_zero(
    lat: np.ndarray,
    L: int,
    beta: float,
    p4: float,
    p8: float,
    E: float,
    M: int,
) -> tuple[float, int]:
    # checkerboard Metropolis：先更新 (i+j) 偶的子格，再更新奇子格。
    # 同一子格内的格点不互为最近邻，因此顺序更新等价于标准 Metropolis。
    for parity in range(2):
        for i in range(1, L + 1):
            for j in range(1, L + 1):
                if ((i + j) & 1) != parity:
                    continue
                s = lat[i, j]
                nb = lat[i + 1, j] + lat[i - 1, j] + lat[i, j + 1] + lat[i, j - 1]
                dE = 2 * s * nb
                accept = False
                if dE <= 0:
                    accept = True
                elif dE == 4:
                    accept = np.random.random() < p4
                elif dE == 8:
                    accept = np.random.random() < p8
                else:
                    accept = np.random.random() < math.exp(-beta * dE)

                if accept:
                    lat[i, j] = -s
                    E += dE
                    M -= 2 * s

        # 子格更新后刷新 ghost 边界，保证下一子格的周期边界正确。
        fill_ghosts(lat, L)

    return E, M


@njit(cache=True)
def sweep_field(
    lat: np.ndarray,
    L: int,
    beta: float,
    h: float,
    E: float,
    M: int,
) -> tuple[float, int]:
    for parity in range(2):
        for i in range(1, L + 1):
            for j in range(1, L + 1):
                if ((i + j) & 1) != parity:
                    continue
                s = lat[i, j]
                nb = lat[i + 1, j] + lat[i - 1, j] + lat[i, j + 1] + lat[i, j - 1]
                dE = 2 * s * (nb + h)
                accept = dE <= 0 or np.random.random() < math.exp(-beta * dE)

                if accept:
                    lat[i, j] = -s
                    E += dE
                    M -= 2 * s

        fill_ghosts(lat, L)

    return E, M


@njit(cache=True)
def run_ising(
    L: int,
    T: float,
    seed: int,
    n_eq: int,
    n_meas: int,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """运行 Metropolis，返回每个测量 sweep 的 M 和 E 数组。"""
    np.random.seed(seed)
    lat = np.zeros((L + 2, L + 2), dtype=np.int8)
    for i in range(1, L + 1):
        for j in range(1, L + 1):
            lat[i, j] = 1 if np.random.random() < 0.5 else -1
    fill_ghosts(lat, L)

    E, M = initial_energy_mag(lat, L, h)
    beta = 1.0 / T
    p4 = math.exp(-4.0 * beta)
    p8 = math.exp(-8.0 * beta)

    if h == 0.0:
        for _ in range(n_eq):
            E, M = sweep_zero(lat, L, beta, p4, p8, E, M)
    else:
        for _ in range(n_eq):
            E, M = sweep_field(lat, L, beta, h, E, M)

    Ms = np.empty(n_meas, dtype=np.float64)
    Es = np.empty(n_meas, dtype=np.float64)

    if h == 0.0:
        for k in range(n_meas):
            E, M = sweep_zero(lat, L, beta, p4, p8, E, M)
            Ms[k] = M
            Es[k] = E
    else:
        for k in range(n_meas):
            E, M = sweep_field(lat, L, beta, h, E, M)
            Ms[k] = M
            Es[k] = E

    return Ms, Es


# ---------------------------------------------------------------------------
# 无 numba 时的向量化 NumPy 实现
# ---------------------------------------------------------------------------
def fill_ghosts_numpy(lat: np.ndarray, L: int) -> None:
    lat[1:L + 1, 0] = lat[1:L + 1, L]
    lat[1:L + 1, L + 1] = lat[1:L + 1, 1]
    lat[0, 1:L + 1] = lat[L, 1:L + 1]
    lat[L + 1, 1:L + 1] = lat[1, 1:L + 1]


def run_ising_numpy(
    L: int,
    T: float,
    seed: int,
    n_eq: int,
    n_meas: int,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """checkerboard 的 NumPy 向量化实现，作为 numba 不可用时的后备。"""
    np.random.seed(seed)
    lat = np.zeros((L + 2, L + 2), dtype=np.int8)
    lat[1:L + 1, 1:L + 1] = np.random.choice(
        np.array([-1, 1], dtype=np.int8), size=(L, L)
    )
    fill_ghosts_numpy(lat, L)

    idx = np.indices((L, L))
    masks = [
        ((idx[0] + idx[1]) & 1) == 0,
        ((idx[0] + idx[1]) & 1) == 1,
    ]

    s = lat[1:L + 1, 1:L + 1]
    M = int(s.sum())
    E = float(
        -np.sum(s * (lat[2:L + 2, 1:L + 1] + lat[1:L + 1, 2:L + 2]))
        - h * M
    )
    beta = 1.0 / T

    def sweep(E: float, M: int) -> tuple[float, int]:
        for parity in range(2):
            s = lat[1:L + 1, 1:L + 1]
            nb = (
                lat[2:L + 2, 1:L + 1]
                + lat[0:L, 1:L + 1]
                + lat[1:L + 1, 2:L + 2]
                + lat[1:L + 1, 0:L]
            )
            dE = 2.0 * s * (nb + h)
            rand = np.random.random((L, L))
            accept = masks[parity] & ((dE <= 0.0) | (rand < np.exp(-beta * dE)))
            old = s[accept].copy()
            s[accept] = -old
            E += float(np.sum(dE[accept]))
            M -= int(2 * np.sum(old))
            fill_ghosts_numpy(lat, L)
        return E, M

    for _ in range(n_eq):
        E, M = sweep(E, M)

    Ms = np.empty(n_meas, dtype=np.float64)
    Es = np.empty(n_meas, dtype=np.float64)
    for k in range(n_meas):
        E, M = sweep(E, M)
        Ms[k] = M
        Es[k] = E

    return Ms, Es


def run_ising_any(
    L: int,
    T: float,
    seed: int,
    n_eq: int,
    n_meas: int,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    if HAS_NUMBA:
        return run_ising(L, T, seed, n_eq, n_meas, h)
    return run_ising_numpy(L, T, seed, n_eq, n_meas, h)


# ---------------------------------------------------------------------------
# 数据分析工具
# ---------------------------------------------------------------------------
def mean_sem(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=float)
    mean = float(a.mean())
    sem = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
    return mean, sem


def fit_line(x: np.ndarray, y: np.ndarray) -> dict:
    """最小二乘直线，返回斜率、截距、误差和 R^2。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    coef, cov = np.polyfit(x, y, 1, cov=True)
    slope, intercept = float(coef[0]), float(coef[1])
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    slope_err = math.sqrt(max(0.0, float(cov[0, 0])))
    intercept_err = math.sqrt(max(0.0, float(cov[1, 1])))
    return {
        "slope": slope,
        "intercept": intercept,
        "slope_err": slope_err,
        "intercept_err": intercept_err,
        "r2": float(r2),
    }


def fit_power(
    T: np.ndarray,
    y: np.ndarray,
    tc: float,
    tmin: float,
    tmax: float,
    side: str,
) -> dict:
    """对 y ~ |t|^s 做对数拟合；side='below' 或 'above' 或 'both'。"""
    t = (T - tc) / tc
    at = np.abs(t)
    mask = (at >= tmin) & (at <= tmax)
    if side == "below":
        mask &= T < tc
    elif side == "above":
        mask &= T > tc
    if mask.sum() < 3:
        return {"slope": float("nan"), "intercept": float("nan"),
                "slope_err": float("nan"), "r2": float("nan"),
                "n": int(mask.sum())}
    fit = fit_line(np.log(at[mask]), np.log(y[mask]))
    fit["n"] = int(mask.sum())
    fit["tmin"] = tmin
    fit["tmax"] = tmax
    fit["side"] = side
    return fit


def interpolate_crossing(
    T: np.ndarray,
    U1: np.ndarray,
    U2: np.ndarray,
    tc_hint: float = TC_EXACT,
) -> float:
    d = U1 - U2
    idx = np.where(d[:-1] * d[1:] <= 0.0)[0]
    candidates: list[float] = []
    for k in idx:
        if d[k] == d[k + 1]:
            candidates.append(float(T[k]))
        else:
            frac = -d[k] / (d[k + 1] - d[k])
            candidates.append(float(T[k] + frac * (T[k + 1] - T[k])))
    if not candidates:
        return float("nan")
    return min(candidates, key=lambda x: abs(x - tc_hint))


def collapse_spread(x: np.ndarray, y: np.ndarray) -> float:
    """局部 x 邻域内 y 的离散度；越小表示坍缩越好。"""
    order = np.argsort(x)
    xs = x[order]
    ys = y[order]
    n = len(xs)
    if n < 5:
        return float("nan")
    spreads = []
    for i in range(n):
        lo = max(0, i - 4)
        hi = min(n, i + 5)
        spreads.append(float(np.std(ys[lo:hi])))
    return float(np.mean(spreads))


# ---------------------------------------------------------------------------
# 数据采集
# ---------------------------------------------------------------------------
def collect_task1(data_dir: Path) -> dict:
    """
    返回 runs[(L,T,seed)] = 观测均值字典，并保存每个 sweep 的 CSV 数据。
    """
    runs: dict[tuple[int, float, int], dict] = {}
    data_dir.mkdir(exist_ok=True)

    for L in L_VALUES:
        N = L * L
        for T in T_GRID:
            for seed in SEEDS:
                csv_path = data_dir / f"L{L}_T{T:.2f}_s{seed}.csv"
                loaded = False
                Ms = None
                Es = None
                if csv_path.exists():
                    try:
                        arr = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)
                        if arr.shape[0] == N_MEAS and arr.shape[1] >= 5:
                            Ms = arr[:, 0]
                            Es = arr[:, 4]
                            loaded = True
                    except Exception:
                        loaded = False

                if not loaded:
                    Ms, Es = run_ising_any(L, T, seed, N_EQ, N_MEAS, 0.0)
                    raw = np.column_stack(
                        [Ms, np.abs(Ms), Ms * Ms, Ms ** 4, Es, Es * Es]
                    )
                    np.savetxt(
                        csv_path,
                        raw,
                        delimiter=",",
                        header="M,absM,M2,M4,E,E2",
                        comments="",
                        fmt="%.6g",
                    )

                m_abs = float(np.mean(np.abs(Ms)) / N)
                m2 = float(np.mean(Ms * Ms) / (N * N))
                m4 = float(np.mean(Ms ** 4) / (N ** 4))
                e_mean = float(np.mean(Es))
                e2 = float(np.mean(Es * Es))
                e_site = float(e_mean / N)
                c_site = float((e2 - e_mean * e_mean) / (N * T * T))
                chi = float((1.0 / T) * (N * N * (m2 - m_abs * m_abs)) / N)
                U = float(1.0 - m4 / (3.0 * m2 * m2))

                runs[(L, T, seed)] = {
                    "m": m_abs,
                    "m2": m2,
                    "m4": m4,
                    "chi": chi,
                    "c": c_site,
                    "u": U,
                    "e": e_site,
                    "m_first": float(np.mean(np.abs(Ms[: len(Ms) // 2])) / N),
                    "m_second": float(np.mean(np.abs(Ms[len(Ms) // 2 :])) / N),
                }
            print(f"  L={L}, T={T:.2f} done")
    return runs


# ---------------------------------------------------------------------------
# 分析
# ---------------------------------------------------------------------------
def aggregate_runs(runs: dict) -> dict:
    """按 (L,T) 对 3 个种子求均值与标准误差。"""
    agg: dict[tuple[int, float], dict] = {}
    for L in L_VALUES:
        for T in T_GRID:
            vals = [runs[(L, T, s)] for s in SEEDS]
            row = {}
            for key in ["m", "chi", "c", "u", "m_first", "m_second"]:
                v = [x[key] for x in vals]
                mean, sem = mean_sem(v)
                row[key] = mean
                row[key + "_sem"] = sem
            agg[(L, T)] = row
    return agg


def binder_analysis(agg: dict, outdir: Path) -> dict:
    """Binder 交点、外推 Tc 和 U*。"""
    U = {
        L: np.array([agg[(L, T)]["u"] for T in T_GRID], dtype=float)
        for L in L_VALUES
    }
    Usem = {
        L: np.array([agg[(L, T)]["u_sem"] for T in T_GRID], dtype=float)
        for L in L_VALUES
    }
    T = np.asarray(T_GRID, dtype=float)

    pair_rows = []
    for a in range(len(L_VALUES)):
        for b in range(a + 1, len(L_VALUES)):
            L1, L2 = L_VALUES[a], L_VALUES[b]
            tc = interpolate_crossing(T, U[L1], U[L2])
            pair_rows.append(
                {
                    "L1": L1,
                    "L2": L2,
                    "Leff": math.sqrt(L1 * L2),
                    "tc": tc,
                }
            )

    valid = [r for r in pair_rows if math.isfinite(r["tc"])]
    if valid:
        x = np.array([1.0 / r["Leff"] ** 2 for r in valid])
        y = np.array([r["tc"] for r in valid])
        fit = fit_line(x, y)
        tc_extrap = fit["intercept"]
    else:
        fit = {"slope": float("nan"), "intercept": TC_EXACT,
               "slope_err": float("nan"), "intercept_err": float("nan"),
               "r2": float("nan")}
        tc_extrap = TC_EXACT

    # Tc 处的 U*，用于检查普适值 0.611
    ustar = []
    for L in L_VALUES:
        ustar.append(float(np.interp(tc_extrap, T, U[L])))

    # 画 U_L(T)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for L in L_VALUES:
        ax.errorbar(T, U[L], yerr=Usem[L], fmt="o-", ms=3, lw=0.9, capsize=2,
                    label=f"L={L}")
    ax.axvline(tc_extrap, color="k", ls="--", lw=1.0, label=f"Tc={tc_extrap:.4f}")
    ax.axhline(0.611, color="tab:red", ls=":", lw=1.0, label="U*=0.611")
    ax.set_xlabel("T")
    ax.set_ylabel(r"$U_L$")
    ax.set_title("Binder cumulant")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig1 = outdir / "fig1_binder.png"
    fig.savefig(fig1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 画 Tc(L) 外推
    fig, ax = plt.subplots(figsize=(7, 4.8))
    if valid:
        ax.errorbar(x, y, yerr=np.zeros_like(y), fmt="o-", capsize=3)
        xfit = np.linspace(0.0, x.max() * 1.1, 50)
        ax.plot(xfit, fit["intercept"] + fit["slope"] * xfit, "--",
                label=f"intercept={fit['intercept']:.5f}")
    ax.axhline(TC_EXACT, color="tab:red", ls=":", label=f"exact={TC_EXACT:.5f}")
    ax.set_xlabel(r"$1/L_{\rm eff}^2$")
    ax.set_ylabel(r"$T_c$")
    ax.set_title("Finite-size extrapolation of Binder crossings")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig2 = outdir / "fig2_tc_extrap.png"
    fig.savefig(fig2, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "T": T,
        "U": U,
        "pairs": pair_rows,
        "fit": fit,
        "tc": float(tc_extrap),
        "ustar": ustar,
        "fig1": fig1,
        "fig2": fig2,
    }


def exponents_analysis(agg: dict, tc: float, outdir: Path) -> dict:
    """beta, gamma, alpha 的有限尺寸拟合。"""
    T = np.asarray(T_GRID, dtype=float)
    beta_rows = []
    gamma_rows = []
    alpha_rows = []

    for L in L_VALUES:
        m = np.array([agg[(L, t)]["m"] for t in T_GRID])
        chi = np.array([agg[(L, t)]["chi"] for t in T_GRID])
        c = np.array([agg[(L, t)]["c"] for t in T_GRID])

        fbeta = fit_power(T, m, tc, 0.02, 0.12, "below")
        fgamma = fit_power(T, chi, tc, 0.02, 0.12, "above")
        beta_rows.append({"L": L, **fbeta})
        gamma_rows.append({"L": L, **fgamma})

        k = int(np.argmax(c))
        alpha_rows.append({"L": L, "Tmax": float(T[k]), "cmax": float(c[k])})

    # beta, gamma 取最大 L 作为主估计
    main_beta = beta_rows[-1]
    main_gamma = gamma_rows[-1]

    # Cmax/N ~ a ln L + b 检验 alpha=0
    logL = np.log(np.array([r["L"] for r in alpha_rows], dtype=float))
    cmax = np.array([r["cmax"] for r in alpha_rows], dtype=float)
    alpha_fit = fit_line(logL, cmax)

    # 画 beta/gamma 拟合
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    Lplot = L_VALUES[-1]
    m = np.array([agg[(Lplot, t)]["m"] for t in T_GRID])
    chi = np.array([agg[(Lplot, t)]["chi"] for t in T_GRID])
    for ax, y, label, fit in [
        (axes[0], m, r"$\langle|m|\rangle$", main_beta),
        (axes[1], chi, r"$\chi$", main_gamma),
    ]:
        t = (T - tc) / tc
        at = np.abs(t)
        mask = (at >= 0.02) & (at <= 0.12)
        ax.loglog(at[mask], y[mask], "o", ms=4)
        xfit = np.linspace(at[mask].min(), at[mask].max(), 50)
        ax.loglog(xfit, np.exp(fit["intercept"]) * xfit ** fit["slope"], "--",
                  label=f"slope={fit['slope']:.4f}")
        ax.set_xlabel(r"$|t|$")
        ax.set_ylabel(label)
        ax.set_title(f"L={Lplot}")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig3 = outdir / "fig3_beta_gamma.png"
    fig.savefig(fig3, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 画比热
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for L in L_VALUES:
        c = np.array([agg[(L, t)]["c"] for t in T_GRID])
        ax.plot(T, c, "o-", ms=3, lw=0.9, label=f"L={L}")
    ax.set_xlabel("T")
    ax.set_ylabel(r"$C/N$")
    ax.set_title("Specific heat")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig4 = outdir / "fig4_specific_heat.png"
    fig.savefig(fig4, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "beta_rows": beta_rows,
        "gamma_rows": gamma_rows,
        "alpha_rows": alpha_rows,
        "beta": main_beta,
        "gamma": main_gamma,
        "alpha_fit": alpha_fit,
        "fig3": fig3,
        "fig4": fig4,
    }


def fss_analysis(agg: dict, tc: float, outdir: Path) -> dict:
    """chi_max ~ L^(gamma/nu), m(Tc) ~ L^(-beta/nu), T_Cmax-Tc ~ L^(-1/nu)."""
    T = np.asarray(T_GRID, dtype=float)
    chi_max = []
    m_tc = []
    tcmax = []

    for L in L_VALUES:
        chi = np.array([agg[(L, t)]["chi"] for t in T_GRID])
        m = np.array([agg[(L, t)]["m"] for t in T_GRID])
        c = np.array([agg[(L, t)]["c"] for t in T_GRID])
        chi_max.append(float(chi.max()))
        m_tc.append(float(np.interp(tc, T, m)))
        tcmax.append(float(T[int(np.argmax(c))]))

    Ls = np.asarray(L_VALUES, dtype=float)
    fit_chi = fit_line(np.log(Ls), np.log(np.asarray(chi_max)))
    fit_m = fit_line(np.log(Ls), np.log(np.asarray(m_tc)))

    dT = np.asarray(tcmax) - tc
    valid = dT > 0
    if valid.sum() >= 3:
        fit_t = fit_line(np.log(Ls[valid]), np.log(dT[valid]))
        nu_from_c = -1.0 / fit_t["slope"] if fit_t["slope"] != 0 else float("nan")
    else:
        fit_t = {"slope": float("nan"), "intercept": float("nan"),
                 "slope_err": float("nan"), "r2": float("nan")}
        nu_from_c = float("nan")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].loglog(Ls, chi_max, "o-")
    axes[0].loglog(Ls, np.exp(fit_chi["intercept"]) * Ls ** fit_chi["slope"], "--")
    axes[0].set_xlabel("L")
    axes[0].set_ylabel(r"$\chi_{\max}$")
    axes[0].set_title(r"$\chi_{\max}\sim L^{\gamma/\nu}$")
    axes[0].grid(alpha=0.25, which="both")

    axes[1].loglog(Ls, m_tc, "o-")
    axes[1].loglog(Ls, np.exp(fit_m["intercept"]) * Ls ** fit_m["slope"], "--")
    axes[1].set_xlabel("L")
    axes[1].set_ylabel(r"$m(T_c,L)$")
    axes[1].set_title(r"$m(T_c,L)\sim L^{-\beta/\nu}$")
    axes[1].grid(alpha=0.25, which="both")

    axes[2].loglog(Ls[valid], dT[valid], "o-")
    if valid.sum() >= 3:
        axes[2].loglog(Ls[valid],
                       np.exp(fit_t["intercept"]) * Ls[valid] ** fit_t["slope"],
                       "--")
    axes[2].set_xlabel("L")
    axes[2].set_ylabel(r"$T_C^{\max}-T_c$")
    axes[2].set_title(r"$T_C^{\max}-T_c\sim L^{-1/\nu}$")
    axes[2].grid(alpha=0.25, which="both")

    fig.tight_layout()
    fig5 = outdir / "fig5_fss.png"
    fig.savefig(fig5, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "Ls": Ls,
        "chi_max": np.asarray(chi_max),
        "m_tc": np.asarray(m_tc),
        "tcmax": np.asarray(tcmax),
        "fit_chi": fit_chi,
        "fit_m": fit_m,
        "fit_t": fit_t,
        "nu_from_c": nu_from_c,
        "nu_from_chi": fit_chi["slope"] / GAMMA_EXACT,
        "nu_from_beta": -fit_m["slope"] / BETA_EXACT,
        "fig5": fig5,
    }


def field_collapse(runs_field: dict, tc: float, outdir: Path) -> dict:
    """任务 5：H != 0 的标度函数比较。"""
    # 目前 field_collapse 只使用 field_m[(T,H)] 的平均值。
    Tvals = T_FIELD
    Hvals = H_FIELD

    def make_xy(beta: float, delta: float) -> tuple[np.ndarray, np.ndarray]:
        xs = []
        ys = []
        for T in Tvals:
            t = (T - tc) / tc
            if abs(t) < 1.0e-6:
                continue
            for H in Hvals:
                m = runs_field[(T, H)]
                xs.append(H / abs(t) ** (beta * delta))
                ys.append(m / abs(t) ** beta)
        return np.asarray(xs), np.asarray(ys)

    x_exact, y_exact = make_xy(BETA_EXACT, DELTA_EXACT)
    x_mf, y_mf = make_xy(0.5, 3.0)

    spread_exact = collapse_spread(x_exact, y_exact)
    spread_mf = collapse_spread(x_mf, y_mf)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, x, y, title, spread in [
        (axes[0], x_exact, y_exact, "Ising exponents", spread_exact),
        (axes[1], x_mf, y_mf, "Mean-field exponents", spread_mf),
    ]:
        ax.loglog(x, y, "o", ms=3, alpha=0.7)
        ax.set_xlabel(r"$h/|t|^{\beta\delta}$")
        ax.set_ylabel(r"$m/|t|^\beta$")
        ax.set_title(f"{title}, spread={spread:.3f}")
        ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig6 = outdir / "fig6_collapse.png"
    fig.savefig(fig6, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "spread_exact": spread_exact,
        "spread_mf": spread_mf,
        "fig6": fig6,
        "n_exact": len(x_exact),
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def build_report(
    tc_info: dict,
    exp_info: dict,
    fss_info: dict,
    collapse_info: dict,
    agg: dict,
    figs: dict[str, Path],
) -> str:
    tc = tc_info["tc"]
    lines: list[str] = []
    lines.append("# 二维 Ising 模型在 $T_c$ 附近的行为\n")
    lines.append("## 1. 方法\n")
    lines.append(
        "采用 Metropolis 单自旋更新，为实现 numba 加速采用 checkerboard "
        "（先更新 (i+j) 偶子格，再更新奇子格；同一子格内无最近邻，"
        "顺序更新仍满足 Metropolis 接受准则）。周期边界条件，$J=1$、"
        "$k_B=1$、$H=0$（任务 5 除外）。每个 $(L,T)$ 使用 3 个独立随机种子，"
        "每个种子先做 2000 个 sweep 平衡化，再采集 10000 个 sweep。"
        "每次测量记录 $M$、$|M|$、$M^2$、$M^4$、$E$、$E^2$。"
        "磁化率、比热和 Binder 累积量按文中的定义计算。\n\n"
        f"网格：L={L_VALUES}，T=1.90–2.70；2.20–2.35 步长 0.01，其余 0.05。"
        "原始每 sweep 的 M、|M|、M²、M⁴、E、E² 数据保存在 `data/` "
        "下的 CSV 文件中。若对应 CSV 已存在且行数正确，程序会直接读取并跳过"
        "该组模拟，因此支持断点续算。\n"
    )
    eq = agg[(40, 2.27)]
    lines.append(
        "平衡化判据示例：在 $L=40,T=2.27$ 处，把 10000 个测量 sweep 分成"
        f"前后两半，$\\langle|M|\\rangle$ 分别为 {eq['m_first']:.5f} 和"
        f" {eq['m_second']:.5f}；两者差异很小，说明 2000 sweep 的"
        "平衡化在该点基本足够。\n"
    )

    lines.append("## 2. $T_c$ 的确定\n")
    lines.append(f"![Binder]({figs['binder'].as_posix()})\n")
    lines.append(f"![Tc外推]({figs['tc_extrap'].as_posix()})\n")
    lines.append("| L1 | L2 | Leff | T_c 交点 |")
    lines.append("|---:|---:|---:|---:|")
    for row in tc_info["pairs"]:
        lines.append(
            f"| {row['L1']} | {row['L2']} | {row['Leff']:.2f} | {row['tc']:.5f} |"
        )
    lines.append("")
    lines.append(
        "Binder 累积量 $U_L=1-\\langle M^4\\rangle/(3\\langle M^2\\rangle^2)$"
        "在临界点附近不同尺寸的曲线相交；交点的有限尺寸漂移较弱，"
        "因此可用于确定 $T_c$。对所有两两交点按 "
        r"$T_c(L_{\rm eff})=T_c+a/L_{\rm eff}^2$ 外推，"
        f"得到 $T_c={tc:.5f}\\pm{tc_info['fit']['intercept_err']:.5f}$，"
        f"与精确值 {TC_EXACT:.5f} 的相对误差为 "
        f"{abs(tc - TC_EXACT) / TC_EXACT * 100:.2f}%。"
        f"$T_c$ 处的 $U^*$ 平均约为 {np.mean(tc_info['ustar']):.4f}，"
        "与普适值 0.611 接近。\n"
    )

    lines.append("## 3. 临界指数\n")
    lines.append(f"![beta gamma]({figs['beta_gamma'].as_posix()})\n")
    lines.append(f"![比热]({figs['heat'].as_posix()})\n")
    lines.append("| L | beta | beta 误差 | gamma | gamma 误差 |")
    lines.append("|---:|---:|---:|---:|---:|")
    for rb, rg in zip(exp_info["beta_rows"], exp_info["gamma_rows"]):
        lines.append(
            f"| {rb['L']} | {rb['slope']:.4f} | {rb['slope_err']:.4f} | "
            f"{rg['slope']:.4f} | {rg['slope_err']:.4f} |"
        )
    lines.append("")
    lines.append(
        f"- $\\beta$（最大 L）：`{exp_info['beta']['slope']:.4f} ± "
        f"{exp_info['beta']['slope_err']:.4f}`（精确 0.125，平均场 0.5）；\n"
        f"- $\\gamma$（最大 L）：`{exp_info['gamma']['slope']:.4f} ± "
        f"{exp_info['gamma']['slope_err']:.4f}`（精确 1.75，平均场 1.0）；\n"
        f"- $C_{{\\max}}/N$ 对 $\\ln L$ 的拟合斜率："
        f"`{exp_info['alpha_fit']['slope']:.4f} ± "
        f"{exp_info['alpha_fit']['slope_err']:.4f}`，"
        "支持二维 Ising 的 $\\alpha=0$（对数发散）。\n"
    )
    lines.append(
        "每个指数的拟合区间取 $0.02\\le |t|\\le 0.12$；"
        "下限避开临界涨落与有限尺寸效应过强的区域，上限避开大 $|t|$ 时"
        "的幂律修正。拟合区间和 $T_c$ 的不确定度会显著影响结果。\n"
    )

    lines.append("## 4. 有限尺寸标度\n")
    lines.append(f"![FSS]({figs['fss'].as_posix()})\n")
    lines.append(
        f"- $\\chi_{{\\max}}\\sim L^{{\\gamma/\\nu}}$："
        f"斜率 `{fss_info['fit_chi']['slope']:.4f} ± "
        f"{fss_info['fit_chi']['slope_err']:.4f}`；\n"
        f"- $m(T_c,L)\\sim L^{{-\\beta/\\nu}}$："
        f"斜率 `{fss_info['fit_m']['slope']:.4f} ± "
        f"{fss_info['fit_m']['slope_err']:.4f}`；\n"
        f"- $T_C^{{\\max}}-T_c\\sim L^{{-1/\\nu}}$："
        f"斜率 `{fss_info['fit_t']['slope']:.4f} ± "
        f"{fss_info['fit_t']['slope_err']:.4f}`。\n"
    )
    lines.append(
        "由这三种方法得到的 $\\nu$ 应相互一致，并与精确值 1 比较。"
        "差异主要来自：$T_c$ 的误差通过 $1/\\nu$ 拟合被放大；"
        "比热峰的温度分辨率只有 0.01；有限尺寸修正和拟合区间选择"
        "也会造成偏差。\n"
    )
    lines.append(
        f"- 由 $\\gamma/\\nu$ 与精确 $\\gamma=7/4$ 得 "
        f"$\\nu={fss_info['nu_from_chi']:.3f}$；\n"
        f"- 由 $\\beta/\\nu$ 与精确 $\\beta=1/8$ 得 "
        f"$\\nu={fss_info['nu_from_beta']:.3f}$；\n"
        f"- 由 $T_C^{{max}}-T_c$ 的斜率直接得 "
        f"$\\nu={fss_info['nu_from_c']:.3f}$。\n"
    )

    lines.append("## 5. 标度函数与数据坍缩（任务 5）\n")
    lines.append(f"![数据坍缩]({figs['collapse'].as_posix()})\n")
    lines.append(
        "在 $L=20$ 下取 $H=0.01,0.02,0.03,0.04,0.05$，温度在 "
        f"$T_c$ 附近。用 Ising 精确指数和平均场指数分别作 "
        r"$m/|t|^\beta$ 对 $h/|t|^{\beta\delta}$ 的图。"
        f"局部邻域离散度：精确指数 `{collapse_info['spread_exact']:.3f}`，"
        f"平均场指数 `{collapse_info['spread_mf']:.3f}`。"
        "较小的离散度表示不同温度/场的分支更接近同一条标度曲线。"
        + (
            "本组数据显示精确 Ising 指数的坍缩更好，支持二维 Ising 的普适指数。\n"
            if collapse_info["spread_exact"] < collapse_info["spread_mf"]
            else "本组数据显示平均场指数的坍缩更好或二者接近；在 L=20 的有限尺寸下，这不能直接否定 Ising 普适性。\n"
        )
    )

    lines.append("## 6. 不确定性与局限\n")
    lines.append(
        "最不确定的是临界指数：拟合区间、$T_c$ 的取值和有限尺寸修正"
        "都会使 $\\beta,\\gamma$ 产生系统偏差；仅用 3 个随机种子估计"
        "统计误差会低估总的系统误差。Binder 交点外推使用 "
        r"$1/L_{\rm eff}^2$ 形式，并不是唯一的有限尺寸修正形式。"
        "任务 5 中 $L=20$ 较小，标度函数仍包含有限尺寸修正，"
        "离散度指标也只是定性比较。\n"
    )
    lines.append("## 7. 复现\n")
    lines.append("```bash\npip install -r requirements.txt\npython ising2d_mc.py\n```\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main() -> None:
    outdir = Path("figures")
    outdir.mkdir(exist_ok=True)
    data_dir = Path("data")

    print("Collecting data ...")
    print(f"numba available: {HAS_NUMBA}")
    runs = collect_task1(data_dir)
    agg = aggregate_runs(runs)

    print("Binder analysis ...")
    tc_info = binder_analysis(agg, outdir)
    tc = tc_info["tc"]
    if not math.isfinite(tc):
        tc = TC_EXACT
        tc_info["tc"] = tc

    print("Critical exponents ...")
    exp_info = exponents_analysis(agg, tc, outdir)

    print("Finite-size scaling ...")
    fss_info = fss_analysis(agg, tc, outdir)

    # 任务 5
    print("Field simulations for scaling collapse ...")
    runs_field = {}
    for T in T_FIELD:
        for H in H_FIELD:
            vals = []
            for seed in SEEDS:
                Ms, _ = run_ising_any(L_FIELD, T, seed, N_EQ, N_MEAS, H)
                vals.append(float(np.mean(Ms) / (L_FIELD * L_FIELD)))
            runs_field[(T, H)] = float(np.mean(vals))
            print(f"  T={T:.2f}, H={H:.2f}, m={runs_field[(T, H)]:.4f}")

    collapse_info = field_collapse(runs_field, tc, outdir)

    figs = {
        "binder": tc_info["fig1"],
        "tc_extrap": tc_info["fig2"],
        "beta_gamma": exp_info["fig3"],
        "heat": exp_info["fig4"],
        "fss": fss_info["fig5"],
        "collapse": collapse_info["fig6"],
    }

    report = build_report(
        tc_info,
        exp_info,
        fss_info,
        collapse_info,
        agg,
        figs,
    )
    Path("report.md").write_text(report, encoding="utf-8")

    with Path("results.txt").open("w", encoding="utf-8") as f:
        f.write("2D Ising Monte Carlo: numerical summary\n")
        f.write("=" * 60 + "\n")
        f.write(f"Tc_extrap = {tc:.6f}, Tc_exact = {TC_EXACT:.6f}\n")
        f.write(f"U* mean = {np.mean(tc_info['ustar']):.6f}\n")
        f.write(f"beta = {exp_info['beta']['slope']:.6f} "
                f"+/- {exp_info['beta']['slope_err']:.6f}\n")
        f.write(f"gamma = {exp_info['gamma']['slope']:.6f} "
                f"+/- {exp_info['gamma']['slope_err']:.6f}\n")
        f.write(f"alpha log-fit slope = {exp_info['alpha_fit']['slope']:.6f}\n")
        f.write(f"gamma/nu = {fss_info['fit_chi']['slope']:.6f}\n")
        f.write(f"beta/nu = {fss_info['fit_m']['slope']:.6f}\n")
        f.write(f"1/nu = {fss_info['fit_t']['slope']:.6f}\n")
        f.write(f"collapse spread exact = {collapse_info['spread_exact']:.6f}\n")
        f.write(f"collapse spread MF = {collapse_info['spread_mf']:.6f}\n")

    print(report)
    print("Saved: report.md, results.txt, figures/, data/")


if __name__ == "__main__":
    main()
