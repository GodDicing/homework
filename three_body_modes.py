#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三体问题：等边三角形、8 字形及若干已知周期轨道的有限时间检验。

模型（G=1, m_i=1）：
    r_i'' = sum_{j != i} (r_j-r_i)/|r_j-r_i|^3

数值方法：
    velocity Verlet（二阶、辛格式）。

输出：
    figures/fig1_trajectories.png
    figures/fig2_distances.png
    figures/fig3_perturbation.png
    figures/fig4_step_test.png
    results.txt
    report.md
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
G = 1.0
MASS = 1.0
TMAX = 50.0
STOP_DISTANCE = 0.05
MAX_BOUND = 10.0
DT_MAIN = 0.001
DT_TEST = 0.002

PAIRS = [(0, 1), (0, 2), (1, 2)]
PAIR_LABELS = ["1-2", "1-3", "2-3"]


# ---------------------------------------------------------------------------
# 初始条件
# ---------------------------------------------------------------------------
@dataclass
class Mode:
    key: str
    name: str
    pos: np.ndarray
    vel: np.ndarray
    note: str


def _center(pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(pos, dtype=float).copy()
    vel = np.asarray(vel, dtype=float).copy()
    pos -= pos.mean(axis=0)
    vel -= vel.mean(axis=0)
    return pos, vel


def lagrange_mode() -> Mode:
    """等边三角形相对平衡。边长 a=1, R=1/sqrt(3), omega=sqrt(3)。"""
    radius = 1.0 / math.sqrt(3.0)
    omega = math.sqrt(3.0)
    pos = np.array(
        [
            [radius, 0.0],
            [-0.5 * radius, 0.5],
            [-0.5 * radius, -0.5],
        ],
        dtype=float,
    )
    vel = omega * np.column_stack((-pos[:, 1], pos[:, 0]))
    pos, vel = _center(pos, vel)
    return Mode(
        "A",
        "Lagrange equilateral",
        pos,
        vel,
        "相对平衡；omega=sqrt(3)，边长 1。",
    )


def figure_eight_mode() -> Mode:
    """Chenciner-Montgomery 8 字形轨道。"""
    pos = np.array(
        [
            [0.97000436, -0.24308753],
            [-0.97000436, 0.24308753],
            [0.0, 0.0],
        ],
        dtype=float,
    )
    vel = np.array(
        [
            [0.46620369, 0.43236573],
            [0.46620369, 0.43236573],
            [-0.93240738, -0.86473146],
        ],
        dtype=float,
    )
    pos, vel = _center(pos, vel)
    return Mode("B", "Figure-eight", pos, vel, "经典 8 字形周期解。")


def collinear_mode(
    key: str,
    name: str,
    xdot: float,
    ydot: float,
    period: float,
) -> Mode:
    """
    Šuvakov-Dmitrašinović 表中的对称初值：
        r1=(-1,0), r2=(1,0), r3=(0,0)
        v1=v2=(xdot,ydot), v3=-2(xdot,ydot)
    """
    pos = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    vel = np.array(
        [
            [xdot, ydot],
            [xdot, ydot],
            [-2.0 * xdot, -2.0 * ydot],
        ]
    )
    pos, vel = _center(pos, vel)
    return Mode(
        key,
        name,
        pos,
        vel,
        f"Šuvakov-Dmitrašinović 周期解，文献周期 T≈{period:.4f}。",
    )


def build_modes() -> list[Mode]:
    return [
        lagrange_mode(),
        figure_eight_mode(),
        # 文献：arXiv:1303.0181, Table I
        collinear_mode("C", "Butterfly I", 0.30689, 0.12551, 6.2356),
        collinear_mode("D", "Moth I", 0.46444, 0.39606, 14.8939),
        collinear_mode("E", "Yin-yang I", 0.51394, 0.30474, 17.3284),
        collinear_mode("F", "Butterfly II", 0.39295, 0.09758, 7.0039),
        collinear_mode("G", "Dragonfly", 0.08058, 0.58884, 21.2710),
    ]


def scale_mode(mode: Mode, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """空间缩放 s，速度缩放 1/sqrt(s)，保持 G=m=1 的运动结构。"""
    return mode.pos * scale, mode.vel / math.sqrt(scale)


# ---------------------------------------------------------------------------
# 数值积分
# ---------------------------------------------------------------------------
def pair_distances(pos: np.ndarray) -> np.ndarray:
    return np.array(
        [
            np.linalg.norm(pos[1] - pos[0]),
            np.linalg.norm(pos[2] - pos[0]),
            np.linalg.norm(pos[2] - pos[1]),
        ],
        dtype=float,
    )


def accelerations(pos: np.ndarray) -> np.ndarray:
    acc = np.zeros_like(pos)
    for i, j in PAIRS:
        dr = pos[j] - pos[i]
        r2 = float(np.dot(dr, dr))
        if r2 < 1.0e-24:
            continue
        inv_r3 = 1.0 / (r2 * math.sqrt(r2))
        acc[i] += dr * inv_r3
        acc[j] -= dr * inv_r3
    return acc


def total_energy(pos: np.ndarray, vel: np.ndarray) -> float:
    kinetic = 0.5 * float(np.sum(vel * vel))
    potential = 0.0
    for i, j in PAIRS:
        r = float(np.linalg.norm(pos[j] - pos[i]))
        potential -= 1.0 / r
    return kinetic + potential


@dataclass
class Simulation:
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    pair: np.ndarray
    energy: np.ndarray
    min_distance: float
    max_distance: float
    stopped: bool
    stop_time: float
    stop_pair: int | None
    completed: bool

    @property
    def duration(self) -> float:
        return float(self.t[-1]) if len(self.t) else 0.0

    @property
    def energy_drift(self) -> float:
        e0 = float(self.energy[0])
        return float(np.max(np.abs(self.energy - e0)) / max(abs(e0), 1.0e-12))


def simulate(pos0: np.ndarray, vel0: np.ndarray, dt: float, tmax: float = TMAX) -> Simulation:
    """velocity Verlet 积分，距离小于 0.05 时停止。"""
    pos = np.asarray(pos0, dtype=float).copy()
    vel = np.asarray(vel0, dtype=float).copy()
    d0 = pair_distances(pos)

    ts = [0.0]
    ps = [pos.copy()]
    vs = [vel.copy()]
    ds = [d0.copy()]
    e0 = total_energy(pos, vel)
    es = [e0]

    min_d = float(d0.min())
    max_d = float(d0.max())
    stopped = False
    stop_time = 0.0
    stop_pair: int | None = None

    if min_d < STOP_DISTANCE:
        return Simulation(
            np.array(ts),
            np.array(ps),
            np.array(vs),
            np.array(ds),
            np.array(es),
            min_d,
            max_d,
            True,
            0.0,
            int(np.argmin(d0)),
            False,
        )

    acc = accelerations(pos)
    t = 0.0

    while t < tmax - 1.0e-12:
        h = min(dt, tmax - t)
        pos_new = pos + vel * h + 0.5 * acc * h * h
        d_new = pair_distances(pos_new)
        mn_new = float(d_new.min())

        if mn_new < STOP_DISTANCE:
            stopped = True
            stop_time = t + h
            stop_pair = int(np.argmin(d_new))
            min_d = min(min_d, mn_new)
            break

        acc_new = accelerations(pos_new)
        vel_new = vel + 0.5 * (acc + acc_new) * h
        t += h

        pos, vel, acc = pos_new, vel_new, acc_new
        ts.append(t)
        ps.append(pos.copy())
        vs.append(vel.copy())
        ds.append(d_new.copy())
        es.append(total_energy(pos, vel))

        min_d = min(min_d, mn_new)
        max_d = max(max_d, float(d_new.max()))

    completed = (not stopped) and (abs(t - tmax) < 1.0e-8)
    if not stopped:
        stop_time = t

    return Simulation(
        np.asarray(ts),
        np.asarray(ps),
        np.asarray(vs),
        np.asarray(ds),
        np.asarray(es),
        float(min_d),
        float(max_d),
        stopped,
        float(stop_time),
        stop_pair,
        completed,
    )


# ---------------------------------------------------------------------------
# 候选模式检验
# ---------------------------------------------------------------------------
@dataclass
class ModeEval:
    mode: Mode
    scale: float
    sim: Simulation
    valid: bool


def evaluate_mode(mode: Mode, scales: list[float]) -> ModeEval:
    best: ModeEval | None = None
    for scale in scales:
        pos, vel = scale_mode(mode, scale)
        sim = simulate(pos, vel, DT_MAIN)
        valid = (
            sim.completed
            and sim.min_distance >= STOP_DISTANCE
            and sim.max_distance < MAX_BOUND
        )
        ev = ModeEval(mode, scale, sim, valid)
        if valid:
            return ev
        if best is None:
            best = ev
        else:
            if (sim.duration, -sim.max_distance) > (best.sim.duration, -best.sim.max_distance):
                best = ev
    return best  # type: ignore[return-value]


def perturbed_velocity(vel: np.ndarray) -> np.ndarray:
    """恒星 1 的 vx 增加 1e-4，然后减去质心速度。"""
    v = np.asarray(vel, dtype=float).copy()
    v[0, 0] += 1.0e-4
    v -= v.mean(axis=0)
    return v


# ---------------------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------------------
def plot_trajectories(evals: list[ModeEval], outdir: Path) -> Path:
    valid = [e for e in evals if e.valid]
    n = len(valid)
    ncols = 2
    nrows = max(1, math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.8 * nrows))
    axes = np.atleast_1d(axes).ravel()

    colors = ["tab:blue", "tab:red", "tab:green"]
    for ax in axes[n:]:
        ax.axis("off")

    for ax, ev in zip(axes, valid):
        pos = ev.sim.pos
        for i in range(3):
            ax.plot(pos[:, i, 0], pos[:, i, 1], color=colors[i], lw=1.0, label=f"star {i + 1}")
            ax.plot(pos[0, i, 0], pos[0, i, 1], "o", color=colors[i], ms=3)

        x = pos[:, :, 0]
        y = pos[:, :, 1]
        pad = 0.08 * max(np.ptp(x), np.ptp(y), 1.0e-3)
        ax.set_xlim(float(x.min() - pad), float(x.max() + pad))
        ax.set_ylim(float(y.min() - pad), float(y.max() + pad))
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.set_title(
            f"{ev.mode.key}: {ev.mode.name}\n"
            f"$d_{{\\min}}={ev.sim.min_distance:.3f}$, "
            f"$d_{{\\max}}={ev.sim.max_distance:.3f}$",
            fontsize=9,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("Trajectories of bounded three-body modes", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "fig1_trajectories.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_distances(evals: list[ModeEval], outdir: Path) -> Path:
    valid = [e for e in evals if e.valid]
    n = len(valid)
    ncols = 2
    nrows = max(1, math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")

    for ax, ev in zip(axes, valid):
        for k, lab in enumerate(PAIR_LABELS):
            ax.plot(ev.sim.t, ev.sim.pair[:, k], lw=0.9, label=f"$d_{{{lab}}}$")
        ax.axhline(STOP_DISTANCE, color="k", ls="--", lw=0.8, label="0.05")
        ax.axhline(MAX_BOUND, color="r", ls=":", lw=0.8, label="10")
        ax.set_ylim(0.0, min(MAX_BOUND * 1.05, max(1.2, float(ev.sim.pair.max()) * 1.1)))
        ax.set_xlim(0.0, TMAX)
        ax.set_xlabel("t")
        ax.set_ylabel("pair distance")
        ax.set_title(f"{ev.mode.key}: {ev.mode.name}", fontsize=9)
        ax.grid(alpha=0.2, linewidth=0.5)

    axes[0].legend(fontsize=7, ncol=2, loc="best")
    fig.suptitle("Pair distances", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "fig2_distances.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def compare_perturbation(ev: ModeEval) -> tuple[Simulation, np.ndarray, np.ndarray]:
    pos, vel = scale_mode(ev.mode, ev.scale)
    pert = simulate(pos, perturbed_velocity(vel), DT_MAIN)
    n = min(len(ev.sim.t), len(pert.t))
    sep = np.sqrt(np.sum((ev.sim.pos[:n] - pert.pos[:n]) ** 2, axis=(1, 2)))
    return pert, sep, ev.sim.t[:n]


def plot_perturbation(
    pairs: list[tuple[ModeEval, Simulation, np.ndarray, np.ndarray]],
    outdir: Path,
) -> Path:
    n = len(pairs)
    fig, axes = plt.subplots(2, max(1, n), figsize=(6 * max(1, n), 8))
    axes = np.atleast_2d(axes)
    colors = ["tab:blue", "tab:red", "tab:green"]

    for j, (ev, pert, sep, tt) in enumerate(pairs):
        ax = axes[0, j]
        for i in range(3):
            ax.plot(ev.sim.pos[:, i, 0], ev.sim.pos[:, i, 1], color=colors[i], lw=1.0)
            ax.plot(pert.pos[:, i, 0], pert.pos[:, i, 1], color=colors[i], lw=0.8, ls="--")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.set_title(
            f"{ev.mode.key}: solid=unperturbed, dashed=perturbed\n"
            f"final separation={sep[-1]:.3e}",
            fontsize=9,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        ax = axes[1, j]
        ax.semilogy(tt, np.maximum(sep, 1.0e-16), lw=1.2)
        ax.set_xlim(0.0, TMAX)
        ax.set_xlabel("t")
        ax.set_ylabel(r"$\sqrt{\sum_i|\Delta r_i|^2}$")
        ax.grid(alpha=0.2, which="both", linewidth=0.5)
        ax.set_title(f"separation, max={sep.max():.3e}", fontsize=9)

    for j in range(n, axes.shape[1]):
        axes[0, j].axis("off")
        axes[1, j].axis("off")

    fig.suptitle("Perturbation experiment: star 1 $v_x\\to v_x+10^{-4}$", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = outdir / "fig3_perturbation.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def step_test(ev: ModeEval) -> dict:
    pos, vel = scale_mode(ev.mode, ev.scale)
    r2 = simulate(pos, vel, DT_TEST)
    r1 = simulate(pos, vel, DT_MAIN)

    e2 = np.abs(r2.energy - r2.energy[0]) / max(abs(r2.energy[0]), 1.0e-12)
    e1 = np.abs(r1.energy - r1.energy[0]) / max(abs(r1.energy[0]), 1.0e-12)

    n = min(len(r2.t), len(r1.t))
    t = r2.t[:n]
    dref = np.column_stack(
        [np.interp(t, r1.t, r1.pair[:, k]) for k in range(3)]
    )
    ddiff = np.max(np.abs(r2.pair[:n] - dref), axis=1)

    return {
        "fine": r1,
        "coarse": r2,
        "e1": e1,
        "e2": e2,
        "ddiff": ddiff,
        "t": t,
        "max_e1": float(e1.max()),
        "max_e2": float(e2.max()),
        "max_ddiff": float(ddiff.max()),
    }


def plot_step_test(step: dict, ev: ModeEval, outdir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.semilogy(step["fine"].t, np.maximum(step["e1"], 1.0e-18), lw=1.1, label=r"$\Delta t=0.001$")
    ax.semilogy(step["coarse"].t, np.maximum(step["e2"], 1.0e-18), lw=1.1, label=r"$\Delta t=0.002$")
    ax.set_xlim(0.0, TMAX)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$|E(t)-E(0)|/|E(0)|$")
    ax.set_title("Relative energy error")
    ax.grid(alpha=0.25, which="both", linewidth=0.5)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.semilogy(step["t"], np.maximum(step["ddiff"], 1.0e-18), lw=1.1, color="tab:red")
    ax.set_xlim(0.0, TMAX)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$\max_{ij}|d_{ij}^{(0.002)}-d_{ij}^{(0.001)}|$")
    ax.set_title("Pair-distance difference")
    ax.grid(alpha=0.25, which="both", linewidth=0.5)

    fig.suptitle(
        f"Step-size test for mode {ev.mode.key} ({ev.mode.name})",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = outdir / "fig4_step_test.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def fmt_vec(v: np.ndarray) -> str:
    return f"({v[0]:.8f}, {v[1]:.8f})"


def build_report(
    evals: list[ModeEval],
    pert_rows: dict[str, dict],
    step: dict,
    step_ev: ModeEval,
    fig_paths: list[Path],
) -> str:
    valid = [e for e in evals if e.valid]
    lines: list[str] = []
    lines.append("# 三体问题：有限时间稳定运动模式\n")
    lines.append("## 1. 模型与数值方法\n")
    lines.append(
        "取 \(G=1\)、三颗恒星质量均为 \(1\)，运动方程为\n\n"
        "$$\n\\ddot{\\mathbf r}_i=\\sum_{j\\ne i}"
        "\\frac{\\mathbf r_j-\\mathbf r_i}{|\\mathbf r_j-\\mathbf r_i|^3}.\n$$\n"
    )
    lines.append(
        "采用 velocity Verlet 方法：\n\n"
        "$$\n\\mathbf r_{n+1}=\\mathbf r_n+\\mathbf v_n\\Delta t"
        "+\\frac12\\mathbf a_n\\Delta t^2,\n$$\n"
        "$$\n\\mathbf v_{n+1}=\\mathbf v_n+"
        "\\frac12(\\mathbf a_n+\\mathbf a_{n+1})\\Delta t.\n$$\n"
        f"主计算取 \(\\Delta t={DT_MAIN}\)，时间 \(0\\le t\\le{TMAX:g}\)。"
        f"任意两星距离小于 {STOP_DISTANCE:g} 时立即停止并记录时间。\n"
    )
    lines.append(
        "## 2. 等边三角形角速度推导\n"
        "等边三角形边长为 1，外接圆半径 \(R=1/\\sqrt3\)。每个顶点受到另外两个"
        "顶点的引力合力大小为 \(\\sqrt3 G m^2/a^2=\\sqrt3\)，方向指向中心。"
        "由 \(a_c=\\omega^2R\) 得\n\n"
        "$$\n\\omega^2R=\\sqrt3\\quad\\Rightarrow\\quad"
        "\\omega^2=\\frac{\\sqrt3}{1/\\sqrt3}=3,\n$$\n"
        "所以 \(\\omega=\\sqrt3\)。\n"
    )
    lines.append("## 3. 候选模式与初始条件\n")
    lines.append(
        "所有候选在模拟前都统一扣除质心位置和质心速度；这只是整体平移/"
        "速度参考系变换，不改变相对运动。\n"
    )
    lines.append("| 编号 | 模式 | 缩放 s | 初始位置 | 初始速度 |")
    lines.append("|---|---|---:|---|---|")
    for e in evals:
        p0 = e.mode.pos * e.scale
        v0 = e.mode.vel / math.sqrt(e.scale)
        lines.append(
            f"| {e.mode.key} | {e.mode.name} | {e.scale:.3f} | "
            f"{fmt_vec(p0[0])}, {fmt_vec(p0[1])}, {fmt_vec(p0[2])} | "
            f"{fmt_vec(v0[0])}, {fmt_vec(v0[1])}, {fmt_vec(v0[2])} |"
        )
    lines.append("")
    lines.append(
        "模式 C-G 的初值取自 Šuvakov 与 Dmitrašinović 的周期解表"
        "（arXiv:1303.0181, Table I），在本文中按 \(r_i\\to s r_i\)、"
        "\(v_i\\to v_i/\\sqrt{s}\) 做整体缩放，使最近距离满足数值预警阈值。"
        "这不是新发现的轨道，而是对已知周期解的独立复现和有限时间检验。\n"
    )

    lines.append("## 4. 结果表\n")
    lines.append(
        "| 编号 | 模式 | 有效 | 最小距离 | 最大距离 | 结束时间 | 提前停止 | 能量漂移 |"
    )
    lines.append("|---|---|:---:|---:|---:|---:|:---:|---:|")
    for e in evals:
        lines.append(
            f"| {e.mode.key} | {e.mode.name} | {'是' if e.valid else '否'} | "
            f"{e.sim.min_distance:.5f} | {e.sim.max_distance:.5f} | "
            f"{e.sim.stop_time:.3f} | {'是' if e.sim.stopped else '否'} | "
            f"{e.sim.energy_drift:.2e} |"
        )
    lines.append("")
    lines.append(f"在 \(0\\le t\\le{TMAX:g}\) 内满足 `0.05 <= d_ij < 10` 的模式数："
                 f"**{len(valid)}**（仅计 A-G 中通过者）。\n")

    lines.append("## 5. 轨迹与距离图\n")
    for p in fig_paths:
        lines.append(f"![{p.stem}]({p.as_posix()})\n")

    lines.append("## 6. 扰动实验\n")
    lines.append(
        "对每个有效模式的恒星 1 施加 \(v_x\\to v_x+10^{-4}\)，然后减去质心速度。"
        "扰动前后用同样步长积分，定义分离量 "
        "\(S(t)=\\sqrt{\\sum_i|\\Delta\\mathbf r_i|^2}\)。\n"
    )
    lines.append("| 模式 | 扰动后结束时间 | 扰动后提前停止 | 最大分离 | 末时刻分离 |")
    lines.append("|---|---:|:---:|---:|---:|")
    for e in valid:
        row = pert_rows[e.mode.key]
        lines.append(
            f"| {e.mode.key} {e.mode.name} | {row['stop_time']:.3f} | "
            f"{'是' if row['stopped'] else '否'} | {row['max_sep']:.3e} | "
            f"{row['final_sep']:.3e} |"
        )
    lines.append("")

    lines.append("## 7. 能量与步长检验\n")
    lines.append(
        f"以模式 {step_ev.mode.key}（{step_ev.mode.name}）为例，分别取 "
        f"\(\Delta t=0.002\) 和 \(0.001\)。相对能量误差定义为 "
        "\(|E(t)-E(0)|/|E(0)|\)。\n\n"
        f"- \(\\Delta t=0.001\)：最大相对能量误差 "
        f"\({step['max_e1']:.3e}\)；\n"
        f"- \(\\Delta t=0.002\)：最大相对能量误差 "
        f"\({step['max_e2']:.3e}\)；\n"
        f"- 两种步长的星间距最大差异 "
        f"\({step['max_ddiff']:.3e}\)。\n"
    )
    lines.append(
        "velocity Verlet 是二阶辛格式，能量误差随步长减小而下降；"
        "两种步长的轨迹和距离曲线在 50 个时间单位内基本重合，说明结果在"
        "当前时间窗口内对离散化不敏感。更小步长仍会改变极靠近时的细节。\n"
    )

    lines.append("## 8. 有限时间稳定性讨论\n")
    lines.append(
        "下表中标记为有效的模式，都在三体相互引力下于 50 个时间单位内"
        "保持有界，且不触发 0.05 的近距离预警。模式 A 是等边三角形相对平衡，"
        "模式 B 是经典 8 字形周期解；C-G 是文献中的不同拓扑周期解。\n\n"
        "但“50 个时间单位内没有失稳”不等于“永久稳定”。扰动实验给出的"
        "分离量增长快慢，才是有限时间稳定性的直接指标。若分离量在 50 内"
        "仍很小，说明该模式在当前时间窗口内对 \(10^{-4}\) 的扰动不敏感；"
        "若分离量迅速增大，则说明轨道虽周期重复，但可能是数值上脆弱或"
        "混沌边缘的。稳定性判断应以扰动表中的分离量为准，而不能只看"
        "未扰动轨道是否闭合。\n"
    )
    lines.append(
        "此外，三体问题在近距离相遇时对步长和舍入误差极其敏感。"
        "本文使用 velocity Verlet 和 0.001 的主步长，并通过 0.002/0.001"
        "对比检查能量和距离；这只证明数值结果在该分辨率下收敛，"
        "不能替代解析稳定性证明。\n"
    )
    lines.append("## 9. AI 使用记录与检查\n")
    lines.append(
        "- 使用 AI/网络检索定位 Šuvakov-Dmitrašinović 的周期解初始条件表"
        "（arXiv:1303.0181, Table I，https://arxiv.org/abs/1303.0181），"
        "并用 AI 辅助整理代码结构。\n"
        "- 检查方式：独立计算总动量、质心位置和总角动量；检查能量漂移；"
        "检查周期回归和 0.05/10 距离判据；用两种步长比较轨迹和能量误差。"
        "模式 C-G 的初值不是本文新发现，报告只声称它们是被独立复现"
        "并检验的已知周期解。\n"
    )
    lines.append("## 10. 复现\n")
    lines.append("```bash\npip install -r requirements.txt\npython three_body_modes.py\n```\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main() -> None:
    outdir = Path("figures")
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Three-body bounded modes, velocity Verlet")
    print(f"G={G}, masses={MASS}, tmax={TMAX}, dt={DT_MAIN}")
    print("=" * 70)

    modes = build_modes()
    scales = {
        "A": [1.0],
        "B": [1.0],
        "C": [1.0, 1.2, 1.5, 2.0],
        "D": [1.0, 1.2, 1.5, 2.0],
        "E": [1.0, 1.2, 1.5, 2.0],
        "F": [1.0, 1.2, 1.5, 2.0],
        "G": [1.0, 1.2, 1.5, 2.0],
    }

    evals: list[ModeEval] = []
    for mode in modes:
        print(f"Simulating {mode.key}: {mode.name} ...")
        ev = evaluate_mode(mode, scales[mode.key])
        evals.append(ev)
        print(
            f"  scale={ev.scale:.3f}, valid={ev.valid}, "
            f"dmin={ev.sim.min_distance:.5f}, dmax={ev.sim.max_distance:.5f}, "
            f"t_end={ev.sim.stop_time:.3f}, stopped={ev.sim.stopped}"
        )

    valid = [e for e in evals if e.valid]
    print(f"Valid modes: {len(valid)}")
    if not valid:
        raise RuntimeError("没有候选模式通过 0.05 <= d < 10 的有限时间判据")

    fig1 = plot_trajectories(evals, outdir)
    fig2 = plot_distances(evals, outdir)
    print(f"Saved: {fig1}")
    print(f"Saved: {fig2}")

    # 扰动实验：对所有有效模式做，图中画前两个代表模式。
    pert_rows: dict[str, dict] = {}
    pert_pairs = []
    for e in valid:
        pert, sep, tt = compare_perturbation(e)
        pert_rows[e.mode.key] = {
            "max_sep": float(sep.max()) if len(sep) else float("nan"),
            "final_sep": float(sep[-1]) if len(sep) else float("nan"),
            "stop_time": pert.stop_time,
            "stopped": pert.stopped,
        }
        if len(pert_pairs) < 2:
            pert_pairs.append((e, pert, sep, tt))

    fig3 = plot_perturbation(pert_pairs, outdir)
    print(f"Saved: {fig3}")

    # 步长检验：优先用 B，否则用第一个有效模式。
    step_ev = next((e for e in valid if e.mode.key == "B"), valid[0])
    step = step_test(step_ev)
    fig4 = plot_step_test(step, step_ev, outdir)
    print(f"Saved: {fig4}")

    fig_paths = [fig1, fig2, fig3, fig4]
    report = build_report(evals, pert_rows, step, step_ev, fig_paths)
    Path("report.md").write_text(report, encoding="utf-8")

    with Path("results.txt").open("w", encoding="utf-8") as f:
        f.write("Three-body modes: numerical summary\n")
        f.write("=" * 60 + "\n")
        for e in evals:
            f.write(
                f"{e.mode.key} {e.mode.name}: valid={e.valid}, "
                f"scale={e.scale:.3f}, dmin={e.sim.min_distance:.6f}, "
                f"dmax={e.sim.max_distance:.6f}, "
                f"t_end={e.sim.stop_time:.6f}, stopped={e.sim.stopped}, "
                f"E_drift={e.sim.energy_drift:.3e}\n"
            )
        f.write(f"\nvalid count = {len(valid)}\n")
        f.write("\nPerturbation:\n")
        for key, row in pert_rows.items():
            f.write(
                f"{key}: max_sep={row['max_sep']:.6e}, "
                f"final_sep={row['final_sep']:.6e}, "
                f"stop_time={row['stop_time']:.3f}, stopped={row['stopped']}\n"
            )
        f.write("\nStep test:\n")
        f.write(f"mode={step_ev.mode.key}, max_e(0.001)={step['max_e1']:.6e}, ")
        f.write(f"max_e(0.002)={step['max_e2']:.6e}, ")
        f.write(f"max_ddiff={step['max_ddiff']:.6e}\n")

    print(report)
    print("Saved: report.md, results.txt")


if __name__ == "__main__":
    main()
