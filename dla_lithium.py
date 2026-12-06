#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三维锂沉积的扩散限制生长（DLA）与一维 Sand 时间。

Part 1  点种子 3D DLA，N=1000/3000/10000，多种子，回转半径维数
Part 2  平面电极 3D DLA，W=48，p=1 和 0.1
Part 3  z 方向偏置，delta=0 和 0.3
Part 4  一维扩散有限差分，Sand 时间 tau_S(J)

依赖：
    pip install numpy matplotlib
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 公共参数
# ---------------------------------------------------------------------------
DIRS6 = [
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
]
DIRS_H = [(1, 0), (-1, 0), (0, 1), (0, -1)]

POINT_N = [1000, 3000, 10000]
SEEDS = [11, 22, 33]
W = 48
PLANE_N = 15000
P_VALUES = [1.0, 0.1]
DELTA_VALUES = [0.0, 0.3]
J_VALUES = [0.2, 0.4, 0.8, 1.6]


# ---------------------------------------------------------------------------
# 点种子 3D DLA
# ---------------------------------------------------------------------------
def has_neighbor(x: int, y: int, z: int, occ: set[tuple[int, int, int]]) -> bool:
    for dx, dy, dz in DIRS6:
        if (x + dx, y + dy, z + dz) in occ:
            return True
    return False


def random_sphere_point(radius: float, rng: random.Random) -> tuple[int, int, int]:
    """在半径约 radius 的球面上随机取一个整数格点。"""
    while True:
        x = rng.uniform(-1.0, 1.0)
        y = rng.uniform(-1.0, 1.0)
        z = rng.uniform(-1.0, 1.0)
        r = math.sqrt(x * x + y * y + z * z)
        if 1.0e-9 < r <= 1.0:
            s = radius / r
            return int(round(x * s)), int(round(y * s)), int(round(z * s))


def grow_point_dla(
    N: int,
    seed: int,
    p: float = 1.0,
    release_offset: int = 3,
    kill_extra: int = 15,
    max_steps_per_particle: int = 2_000_000,
) -> dict:
    """
    点种子 DLA。

    释放：在当前最大半径 Rmax+release_offset 的球面上随机释放。
    丢弃：离原点超过释放半径 + kill_extra。
    """
    rng = random.Random(seed)
    occ: set[tuple[int, int, int]] = {(0, 0, 0)}
    positions: list[tuple[int, int, int]] = [(0, 0, 0)]
    rmax = 0.0
    discarded = 0
    total_steps = 0

    while len(positions) < N + 1:
        launch = rmax + release_offset
        kill2 = (launch + kill_extra) ** 2

        for _ in range(1000):
            x, y, z = random_sphere_point(launch, rng)
            if (x, y, z) not in occ:
                break
        else:
            raise RuntimeError("无法找到空的释放点")

        attached = False
        discarded_this = False
        for _ in range(max_steps_per_particle):
            total_steps += 1
            d = DIRS6[rng.randrange(6)]
            nx, ny, nz = x + d[0], y + d[1], z + d[2]

            if (nx, ny, nz) in occ:
                # 不能进入已占据格点；若当前已经相邻，可尝试粘附。
                if has_neighbor(x, y, z, occ) and rng.random() < p:
                    occ.add((x, y, z))
                    positions.append((x, y, z))
                    rmax = max(rmax, math.sqrt(x * x + y * y + z * z))
                    attached = True
                    break
                continue

            x, y, z = nx, ny, nz

            if x * x + y * y + z * z > kill2:
                discarded += 1
                discarded_this = True
                break

            if has_neighbor(x, y, z, occ):
                if rng.random() < p:
                    occ.add((x, y, z))
                    positions.append((x, y, z))
                    rmax = max(rmax, math.sqrt(x * x + y * y + z * z))
                    attached = True
                    break

        if not attached and not discarded_this and len(positions) < N + 1:
            discarded += 1

    return {
        "positions": np.asarray(positions, dtype=int),
        "rmax": float(rmax),
        "discarded": discarded,
        "steps": total_steps,
    }


def fractal_dimension(positions: np.ndarray) -> dict:
    """m(r) 方法：统计半径 r 内的点数并拟合 log m-log r。"""
    r = np.linalg.norm(positions.astype(float), axis=1)
    rmax = float(r.max())
    R = int(math.floor(rmax))
    rs = np.arange(1, R + 1, dtype=float)
    m = np.array([(r <= rr).sum() for rr in rs], dtype=float)

    upper = rmax / 2.0
    mask = (rs >= 3.0) & (rs <= upper)
    if mask.sum() < 3:
        mask = (rs >= 3.0) & (rs <= max(3.0, rmax))

    slope, intercept = np.polyfit(np.log(rs[mask]), np.log(m[mask]), 1)
    return {
        "df": float(slope),
        "rmax": rmax,
        "rs": rs,
        "m": m,
        "mask": mask,
    }


# ---------------------------------------------------------------------------
# 平面电极 DLA
# ---------------------------------------------------------------------------
def plane_step(delta: float, rng: random.Random) -> tuple[int, int, int]:
    """偏置随机行走的一步。向下 (1+delta)/6，向上 (1-delta)/6。"""
    down = (1.0 + delta) / 6.0
    up = (1.0 - delta) / 6.0
    r = rng.random()
    if r < down:
        return 0, 0, -1
    if r < down + up:
        return 0, 0, 1
    k = int((r - down - up) / (1.0 - down - up) * 4.0)
    k = min(3, max(0, k))
    dx, dy = DIRS_H[k]
    return dx, dy, 0


def plane_has_neighbor(
    x: int,
    y: int,
    z: int,
    occ: set[tuple[int, int, int]],
    W: int,
) -> bool:
    for dx, dy, dz in DIRS6:
        xx = (x + dx) % W
        yy = (y + dy) % W
        if (xx, yy, z + dz) in occ:
            return True
    return False


def grow_plane_dla(
    N: int,
    W: int,
    seed: int,
    p: float,
    delta: float,
    max_steps_per_particle: int = 2_000_000,
) -> dict:
    """平面电极生长，x/y 周期边界，z=0 全占据。"""
    rng = random.Random(seed)
    occ: set[tuple[int, int, int]] = {
        (x, y, 0) for x in range(W) for y in range(W)
    }
    height = np.zeros((W, W), dtype=int)
    hmax = 0
    hist = [0]
    discarded = 0
    total_steps = 0

    while len(hist) <= N:
        x = rng.randrange(W)
        y = rng.randrange(W)
        z = hmax + 5
        top_kill = hmax + 25
        attached = False
        discarded_this = False

        for _ in range(max_steps_per_particle):
            total_steps += 1
            dx, dy, dz = plane_step(delta, rng)
            nx = (x + dx) % W
            ny = (y + dy) % W
            nz = z + dz

            if nz < 0 or nz > top_kill:
                discarded += 1
                discarded_this = True
                break

            if (nx, ny, nz) in occ:
                # 不能进入占据格点；如果当前相邻，可尝试粘附。
                if plane_has_neighbor(x, y, z, occ, W) and rng.random() < p:
                    occ.add((x, y, z))
                    height[x, y] = max(height[x, y], z)
                    hmax = max(hmax, z)
                    hist.append(hmax)
                    attached = True
                    break
                continue

            x, y, z = nx, ny, nz

            if plane_has_neighbor(x, y, z, occ, W):
                if rng.random() < p:
                    occ.add((x, y, z))
                    height[x, y] = max(height[x, y], z)
                    hmax = max(hmax, z)
                    hist.append(hmax)
                    attached = True
                    break

        if not attached and not discarded_this:
            discarded += 1

    return {
        "positions": np.asarray(list(occ), dtype=int),
        "hmax": int(hmax),
        "height": height,
        "hist": np.asarray(hist, dtype=int),
        "discarded": discarded,
        "steps": total_steps,
    }


# ---------------------------------------------------------------------------
# 一维扩散
# ---------------------------------------------------------------------------
def sand_time(
    J: float,
    D: float = 1.0,
    c0: float = 1.0,
    L: float = 100.0,
    dx: float = 0.05,
    safety: float = 0.4,
    max_time: float = 1000.0,
) -> dict:
    """
    显式有限差分：
        c_t = D c_xx
        x=0: D c_x = J
        x=L: c=c0
    返回 c(0,t) 首次降到 0 的时间。
    """
    n = int(round(L / dx))
    x = np.linspace(0.0, L, n + 1)
    dt = safety * dx * dx / D
    r = D * dt / (dx * dx)
    c = np.full(n + 1, c0, dtype=float)
    t = 0.0
    steps = 0

    while t < max_time:
        cn = c.copy()
        cn[1:n] = c[1:n] + r * (c[2:] - 2.0 * c[1:n] + c[: n - 1])

        # x=0 的 ghost 点：D(c1-c_left)/(2dx)=J
        c_left = c[1] - 2.0 * dx * J / D
        cn[0] = c[0] + r * (c[1] - 2.0 * c[0] + c_left)
        cn[n] = c0

        steps += 1
        if cn[0] <= 0.0:
            frac = c[0] / (c[0] - cn[0]) if c[0] != cn[0] else 0.0
            return {
                "tau": float(t + frac * dt),
                "dt": dt,
                "dx": dx,
                "steps": steps,
                "c0_final": float(cn[0]),
            }

        c = cn
        t += dt

    return {
        "tau": float("nan"),
        "dt": dt,
        "dx": dx,
        "steps": steps,
        "c0_final": float(c[0]),
    }


def tau_analytic(J: float, D: float = 1.0, c0: float = 1.0) -> float:
    return math.pi * D * c0 * c0 / (4.0 * J * J)


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def plot_point_clusters(clusters: dict[int, np.ndarray], outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, N in zip(axes, POINT_N):
        pos = clusters[N]
        ax.scatter(pos[:, 0], pos[:, 1], s=0.7, c="k", alpha=0.6, linewidths=0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"N={N}, Rmax={np.linalg.norm(pos, axis=1).max():.1f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(alpha=0.2, linewidth=0.5)
    fig.suptitle("Point-seed 3D DLA: x-y projections")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = outdir / "fig1_point_clusters.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_point_fractal(
    reps: dict[int, dict],
    stats: dict[int, dict],
    outdir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    for N in POINT_N:
        d = reps[N]
        rs, m, mask = d["rs"], d["m"], d["mask"]
        ax.loglog(rs, m, ".", ms=3, label=f"N={N}")
        coef = np.polyfit(np.log(rs[mask]), np.log(m[mask]), 1)
        xfit = np.linspace(rs[mask].min(), rs[mask].max(), 50)
        ax.loglog(xfit, np.exp(coef[1]) * xfit ** coef[0], "--", lw=1.0)
    ax.set_xlabel("r")
    ax.set_ylabel("m(r)")
    ax.set_title("m(r) and power-law fits")
    ax.grid(alpha=0.25, which="both", linewidth=0.5)
    ax.legend(fontsize=8)

    ax = axes[1]
    xs = np.array(POINT_N)
    mean = np.array([stats[N]["mean"] for N in POINT_N])
    sem = np.array([stats[N]["sem"] for N in POINT_N])
    ax.errorbar(xs, mean, yerr=sem, fmt="o-", capsize=4)
    ax.set_xscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel(r"$d_f$")
    ax.set_title(r"$d_f$ vs N (mean $\pm$ standard error)")
    ax.grid(alpha=0.25, which="both", linewidth=0.5)

    fig.tight_layout()
    path = outdir / "fig2_point_fractal.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_plane_hmax(plane_sets: dict[float, dict], outdir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for p in P_VALUES:
        h = plane_sets[p]["hists"]
        mean = h.mean(axis=0)
        std = h.std(axis=0, ddof=1)
        n = np.arange(len(mean))
        ax.plot(n, mean, lw=1.2, label=f"p={p}")
        ax.fill_between(n, mean - std, mean + std, alpha=0.18)
    ax.set_xlabel("deposited particles N")
    ax.set_ylabel(r"$h_{\max}$")
    ax.set_title("Maximum height vs N (mean ± std over 3 seeds)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = outdir / "fig3_plane_hmax.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_plane_morphology(plane_sets: dict[float, dict], outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, p in zip(axes, P_VALUES):
        H = plane_sets[p]["height_first"]
        im = ax.imshow(
            H.T,
            origin="lower",
            cmap="viridis",
            extent=[0, W, 0, W],
            aspect="auto",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"p={p}, final height map")
        fig.colorbar(im, ax=ax, label="z")
    fig.tight_layout()
    path = outdir / "fig4_plane_morphology.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_bias(bias_sets: dict[float, dict], outdir: Path) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for d in DELTA_VALUES:
        h = bias_sets[d]["hists"]
        mean = h.mean(axis=0)
        std = h.std(axis=0, ddof=1)
        n = np.arange(len(mean))
        ax.plot(n, mean, lw=1.2, label=f"delta={d}")
        ax.fill_between(n, mean - std, mean + std, alpha=0.18)
    ax.set_xlabel("deposited particles N")
    ax.set_ylabel(r"$h_{\max}$")
    ax.set_title("Bias comparison (p=1)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path1 = outdir / "fig5_bias_hmax.png"
    fig.savefig(path1, dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, d in zip(axes, DELTA_VALUES):
        H = bias_sets[d]["height_first"]
        im = ax.imshow(
            H.T,
            origin="lower",
            cmap="viridis",
            extent=[0, W, 0, W],
            aspect="auto",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"delta={d}, final height map")
        fig.colorbar(im, ax=ax, label="z")
    fig.tight_layout()
    path2 = outdir / "fig6_bias_morphology.png"
    fig.savefig(path2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path1, path2


def plot_tau(taus: dict[float, float], fit: dict, outdir: Path) -> Path:
    js = np.array(sorted(taus))
    ts = np.array([taus[j] for j in js])
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.loglog(js, ts, "o-", label=r"numerical $\tau_S$")
    ax.loglog(js, [tau_analytic(j) for j in js], "s--", label="analytic")
    xfit = np.linspace(js.min(), js.max(), 50)
    ax.loglog(
        xfit,
        np.exp(fit["intercept"]) * xfit ** fit["slope"],
        ":",
        lw=1.2,
        label=f"fit slope={fit['slope']:.3f}",
    )
    ax.set_xlabel("J")
    ax.set_ylabel(r"$\tau_S$")
    ax.set_title("Sand time vs flux")
    ax.grid(alpha=0.25, which="both", linewidth=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = outdir / "fig7_tau.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def build_report(
    point_stats: dict[int, dict],
    point_reps: dict[int, dict],
    plane_sets: dict[float, dict],
    bias_sets: dict[float, dict],
    taus: dict[float, float],
    fit: dict,
    figs: dict[str, Path],
) -> str:
    lines: list[str] = []
    p1_h = plane_sets[1.0]["hmax_mean"]
    p01_h = plane_sets[0.1]["hmax_mean"]
    p_word = "低于" if p01_h < p1_h else "不低于"
    b0_h = bias_sets[0.0]["hmax_mean"]
    b3_h = bias_sets[0.3]["hmax_mean"]
    b_word = "低于" if b3_h < b0_h else "不低于"

    lines.append("# 三维锂沉积的扩散限制生长\n")
    lines.append("## 1. 模型与算法\n")
    lines.append(
        "三维立方格点上，粒子每步以等概率走向 6 个最近邻。"
        "粒子离开已占据格点后，如果新位置与已占据格点相邻，"
        "以概率 p 粘附；未粘附则从新位置继续随机行走。"
        "粒子不能进入已占据格点，走出设定边界则丢弃并重新释放。\n\n"
        "点种子部分取 p=1；平面电极部分取 p=1 和 p=0.1。"
        "平面电极的 x/y 方向周期边界，z=0 整层占据。\n\n"
        "点种子的粒子在当前最大半径 Rmax+3 的球面上释放，"
        "离开释放半径 15 个格点以上则丢弃；平面电极的粒子在 "
        "z=hmax+5 处释放，z>hmax+25 时丢弃。所有结果均使用 3 个"
        "独立随机种子。\n"
    )

    lines.append("## 2. 第一部分：点种子生长\n")
    lines.append(f"![点种子团簇]({figs['point_clusters'].as_posix()})\n")
    lines.append(f"![回转半径拟合]({figs['point_fractal'].as_posix()})\n")
    lines.append("| N | d_f 平均 | 标准误差 | Rmax 平均 | 拟合区间 |")
    lines.append("|---:|---:|---:|---:|---|")
    for N in POINT_N:
        s = point_stats[N]
        lines.append(
            f"| {N} | {s['mean']:.3f} | {s['sem']:.3f} | "
            f"{s['rmax_mean']:.2f} | 3 ≤ r ≤ r_max/2 |"
        )
    lines.append("")
    lines.append(
        "点种子 DLA 的拟合区间统一取 3 ≤ r ≤ r_max/2。"
        "下限 3 避免种子附近格点离散效应，上限取一半以减少有限团簇外层"
        "和释放边界的影响。三组 N 的 d_f 都明显低于 3 且高于 2，"
        "与三维 DLA 的非整数维数一致；d_f 随 N 的变化在统计误差内"
        "不显著，但 N 越大，外层未充分松弛和释放半径选择的影响越明显。\n"
    )

    lines.append("## 3. 第二部分：平面电极生长\n")
    lines.append(f"![平面电极 hmax]({figs['plane_hmax'].as_posix()})\n")
    lines.append(f"![平面电极形貌]({figs['plane_morphology'].as_posix()})\n")
    lines.append("| p | 最终 hmax 平均 | 标准误差 |")
    lines.append("|---:|---:|---:|")
    for p in P_VALUES:
        s = plane_sets[p]
        lines.append(f"| {p} | {s['hmax_mean']:.2f} | {s['hmax_sem']:.2f} |")
    lines.append("")
    lines.append(
        "p=1 时粒子一接触表面就粘附，容易形成较疏松、较高的枝状结构；"
        "p=0.1 时粒子在表面附近有更多次尝试和横向行走机会，"
        "更容易填入低处。在本组数据中，p=0.1 的最终 hmax "
        f"{p_word} p=1 的 hmax（{p01_h:.2f} 对 {p1_h:.2f}），"
        "高度图的颜色起伏也反映了这种致密程度差异。\n"
    )

    lines.append("## 4. 第三部分：电迁移偏置\n")
    lines.append(f"![偏置 hmax]({figs['bias_hmax'].as_posix()})\n")
    lines.append(f"![偏置形貌]({figs['bias_morphology'].as_posix()})\n")
    lines.append("| delta | p | 最终 hmax 平均 | 标准误差 |")
    lines.append("|---:|---:|---:|---:|")
    for d in DELTA_VALUES:
        s = bias_sets[d]
        lines.append(f"| {d} | 1.0 | {s['hmax_mean']:.2f} | {s['hmax_sem']:.2f} |")
    lines.append("")
    lines.append(
        "delta=0.3 时向下步概率为 0.2167、向上为 0.1167，水平四个方向仍各为"
        "1/6。在本组数据中，偏置后的 hmax "
        f"{b_word} delta=0 的 hmax（{b3_h:.2f} 对 {b0_h:.2f}）。"
        "向下偏置使粒子更快接近电极、减少横向扩散时间，通常会得到更致密、"
        "柱状更明显的沉积层；但粒子也可能较早被突出部捕获，形成局部尖峰。"
        "因此不能只凭“向下偏置”直觉判断 hmax 一定增大或减小，"
        "必须结合多种子高度曲线和高度图判断。\n"
    )

    lines.append("## 5. 第四部分：一维扩散与 Sand 时间\n")
    lines.append(f"![Sand 时间]({figs['tau'].as_posix()})\n")
    lines.append("| J | tau_S 数值 | tau_S 解析 |")
    lines.append("|---:|---:|---:|")
    for J in J_VALUES:
        lines.append(f"| {J} | {taus[J]:.4f} | {tau_analytic(J):.4f} |")
    lines.append("")
    lines.append(
        f"双对数拟合斜率为 `{fit['slope']:.3f}`，接近理论值 -2。"
        "半无限介质解析结果为 "
        r"\(\tau_S=\pi D c_0^2/(4J^2)\)。"
        "本计算取 D=1、c0=1、L=100；在最小 J=0.2 时扩散长度"
        r"\(\sqrt{D\tau_S}\approx 4.4\)，远小于 L，因此远端边界"
        "基本保持 c=c0，结果接近半无限介质。若 L 接近或小于该扩散长度，"
        "远端边界会提前“补货”，使 tau_S 偏小，J 的幂律也会被破坏。\n"
    )

    lines.append("## 6. 不确定性与局限\n")
    lines.append(
        "最不确定的是平面电极部分：p=0.1 时粒子在表面的有效停留和粘附"
        "历史依赖具体实现，W=48 的周期边界和 hmax+25 的顶部丢弃边界也会"
        "影响高处的稀有事件；三维 DLA 的释放半径和 kill 半径同样会引入"
        "有限尺寸偏差。此外，点种子 d_f 的拟合区间和 N=10000 的统计量"
        "仍受单个团簇各向异性的影响。所有结果均为有限时间、有限尺寸的"
        "数值结果，不能据此断言热力学极限下的普适指数。\n"
    )

    lines.append("## 7. 复现\n")
    lines.append("```bash\npip install -r requirements.txt\npython dla_lithium.py\n```\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main() -> None:
    outdir = Path("figures")
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------------- Part 1 ----------------
    print("Part 1: point-seed DLA ...")
    point_stats: dict[int, dict] = {}
    point_reps: dict[int, dict] = {}
    clusters: dict[int, np.ndarray] = {}

    for N in POINT_N:
        dfs = []
        rmaxs = []
        rep = None
        for seed in SEEDS:
            print(f"  N={N}, seed={seed}")
            r = grow_point_dla(N, seed, p=1.0)
            d = fractal_dimension(r["positions"])
            dfs.append(d["df"])
            rmaxs.append(d["rmax"])
            if rep is None:
                rep = d
                clusters[N] = r["positions"]
        dfs = np.asarray(dfs)
        point_stats[N] = {
            "mean": float(dfs.mean()),
            "std": float(dfs.std(ddof=1)),
            "sem": float(dfs.std(ddof=1) / math.sqrt(len(dfs))),
            "rmax_mean": float(np.mean(rmaxs)),
        }
        point_reps[N] = rep
        print(
            f"  N={N}: df={point_stats[N]['mean']:.3f} "
            f"+/- {point_stats[N]['sem']:.3f}"
        )

    fig_point_clusters = plot_point_clusters(clusters, outdir)
    fig_point_fractal = plot_point_fractal(point_reps, point_stats, outdir)

    # ---------------- Part 2 ----------------
    print("Part 2: plane electrode ...")
    plane_sets: dict[float, dict] = {}
    for p in P_VALUES:
        hists = []
        finals = []
        height_first = None
        for seed in SEEDS:
            print(f"  p={p}, seed={seed}")
            r = grow_plane_dla(PLANE_N, W, seed, p=p, delta=0.0)
            hists.append(r["hist"])
            finals.append(r["hmax"])
            if height_first is None:
                height_first = r["height"]
        hists = np.asarray(hists)
        finals = np.asarray(finals, dtype=float)
        plane_sets[p] = {
            "hists": hists,
            "hmax_mean": float(finals.mean()),
            "hmax_std": float(finals.std(ddof=1)),
            "hmax_sem": float(finals.std(ddof=1) / math.sqrt(len(finals))),
            "height_first": height_first,
        }

    fig_plane_hmax = plot_plane_hmax(plane_sets, outdir)
    fig_plane_morph = plot_plane_morphology(plane_sets, outdir)

    # ---------------- Part 3 ----------------
    print("Part 3: bias delta=0.3 ...")
    bias_sets: dict[float, dict] = {}
    bias_sets[0.0] = {
        "hists": plane_sets[1.0]["hists"],
        "hmax_mean": plane_sets[1.0]["hmax_mean"],
        "hmax_sem": plane_sets[1.0]["hmax_sem"],
        "height_first": plane_sets[1.0]["height_first"],
    }

    hists = []
    finals = []
    height_first = None
    for seed in SEEDS:
        print(f"  delta=0.3, seed={seed}")
        r = grow_plane_dla(PLANE_N, W, seed, p=1.0, delta=0.3)
        hists.append(r["hist"])
        finals.append(r["hmax"])
        if height_first is None:
            height_first = r["height"]
    hists = np.asarray(hists)
    finals = np.asarray(finals, dtype=float)
    bias_sets[0.3] = {
        "hists": hists,
        "hmax_mean": float(finals.mean()),
        "hmax_std": float(finals.std(ddof=1)),
        "hmax_sem": float(finals.std(ddof=1) / math.sqrt(len(finals))),
        "height_first": height_first,
    }

    fig_bias_hmax, fig_bias_morph = plot_bias(bias_sets, outdir)

    # ---------------- Part 4 ----------------
    print("Part 4: 1D diffusion ...")
    taus = {}
    for J in J_VALUES:
        r = sand_time(J, D=1.0, c0=1.0, L=100.0, dx=0.05)
        taus[J] = r["tau"]
        print(f"  J={J}: tau={r['tau']:.4f}, dt={r['dt']:.4e}, steps={r['steps']}")

    js = np.array(sorted(taus), dtype=float)
    ts = np.array([taus[j] for j in js], dtype=float)
    slope, intercept = np.polyfit(np.log(js), np.log(ts), 1)
    fit = {"slope": float(slope), "intercept": float(intercept)}
    fig_tau = plot_tau(taus, fit, outdir)

    figs = {
        "point_clusters": fig_point_clusters,
        "point_fractal": fig_point_fractal,
        "plane_hmax": fig_plane_hmax,
        "plane_morphology": fig_plane_morph,
        "bias_hmax": fig_bias_hmax,
        "bias_morphology": fig_bias_morph,
        "tau": fig_tau,
    }

    report = build_report(
        point_stats,
        point_reps,
        plane_sets,
        bias_sets,
        taus,
        fit,
        figs,
    )
    Path("report.md").write_text(report, encoding="utf-8")

    with Path("results.txt").open("w", encoding="utf-8") as f:
        f.write("3D DLA lithium deposition: numerical summary\n")
        f.write("=" * 60 + "\n")
        f.write("Part 1 point seed:\n")
        for N in POINT_N:
            s = point_stats[N]
            f.write(
                f"  N={N}: df={s['mean']:.4f} +/- {s['sem']:.4f} "
                f"(std={s['std']:.4f}), rmax={s['rmax_mean']:.2f}\n"
            )
        f.write("\nPart 2 plane electrode:\n")
        for p in P_VALUES:
            s = plane_sets[p]
            f.write(
                f"  p={p}: hmax={s['hmax_mean']:.3f} +/- {s['hmax_sem']:.3f}\n"
            )
        f.write("\nPart 3 bias:\n")
        for d in DELTA_VALUES:
            s = bias_sets[d]
            f.write(
                f"  delta={d}: hmax={s['hmax_mean']:.3f} +/- {s['hmax_sem']:.3f}\n"
            )
        f.write("\nPart 4 Sand time:\n")
        for J in J_VALUES:
            f.write(
                f"  J={J}: tau={taus[J]:.6f}, analytic={tau_analytic(J):.6f}\n"
            )
        f.write(f"  log-log fit slope = {fit['slope']:.6f}\n")

    print(report)
    print("Saved: report.md, results.txt, figures/")


if __name__ == "__main__":
    main()
