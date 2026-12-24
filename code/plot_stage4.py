"""Этап 4. Графики, таблицы и 3D-анимация."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from params import Params
from kinematics_dh import fk_dh, ik_dh, dh_from_2r, base_pose_2d
from planner import fk
import stage4 as st

COL = {"offset": "tab:blue", "diagonal": "tab:green", "wide": "tab:purple", "r3": "tab:red"}


def save_events(runs, folder):
    rows = []
    for name, R in runs.items():
        for k, e in enumerate(st.summarize(R)["events"], 1):
            rows.append([name, k, e["thrower"] + "->" + e["catcher"], round(float(e["t_rel"]), 3), round(float(e["T_fl"]), 3),
                         round(float(e["dv"]), 3), round(1e3 * float(e["dev_max"]), 1), round(1e3 * float(e["dp_catch"]), 1)])
    with open(folder / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "n", "transfer", "t_release_s", "T_flight_s", "dv_release_mps", "max_dev_mm", "catch_dist_mm"])
        w.writerows(rows)
    return rows


def fig_trajectories(R, folder, name="diagonal"):
    P = R["P"]
    ev = st.summarize(R)["events"]
    b = R["ball"]
    fig = plt.figure(figsize=(12, 4.6))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.plot(*b.T, color="k", lw=.9, label="мяч (MuJoCo)")
    ax.plot(*R["handA"].T, color="tab:blue", lw=.8, alpha=.7, label="схват A")
    ax.plot(*R["handB"].T, color="tab:orange", lw=.8, alpha=.7, label="схват B")
    ax.set(xlabel="x, м", ylabel="y, м", zlabel="z, м"); ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Трёхмерный вид")
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(b[:, 0], b[:, 1], "k", lw=.9, label="мяч")
    ax2.plot(R["handA"][:, 0], R["handA"][:, 1], color="tab:blue", lw=.8, alpha=.7, label="схват A")
    ax2.plot(R["handB"][:, 0], R["handB"][:, 1], color="tab:orange", lw=.8, alpha=.7, label="схват B")
    ax2.set(xlabel="x, м", ylabel="y, м", title="Вид сверху"); ax2.grid(alpha=.3); ax2.legend(fontsize=7)
    ax2.set_aspect("equal")
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(b[:, 0], b[:, 2], "k", lw=.9)
    ax3.plot(R["handA"][:, 0], R["handA"][:, 2], color="tab:blue", lw=.8, alpha=.7)
    ax3.plot(R["handB"][:, 0], R["handB"][:, 2], color="tab:orange", lw=.8, alpha=.7)
    ax3.set(xlabel="x, м", ylabel="z, м", title="Вид сбоку"); ax3.grid(alpha=.3); ax3.set_aspect("equal")
    fig.tight_layout(); fig.savefig(folder / f"trajectories_{name}.png", dpi=140); plt.close(fig)


def fig_height(runs, folder):
    names = list(runs)
    fig, axs = plt.subplots(len(names), 1, figsize=(10, 2.1 * len(names)), sharex=True)
    for ax, n in zip(np.atleast_1d(axs), names):
        R = runs[n]
        ax.plot(R["t"], R["ball"][:, 2], color=COL[n], lw=1.2, label=st.SCENARIOS[n][0])
        ax.plot(R["t"], R["ball"][:, 1], color="gray", lw=.8, label="y мяча")
        ax.set_ylabel("м"); ax.grid(alpha=.3); ax.legend(fontsize=7, loc="upper right")
    axs[-1].set_xlabel("t, с")
    fig.tight_layout(); fig.savefig(folder / "ball_height.png", dpi=140); plt.close(fig)


def fig_metrics(runs, folder):
    names = list(runs)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for k, (key, ylab, scale) in enumerate((("dv", "|Δv| при броске, м/с", 1), ("dev_max", "отклонение от параболы, мм", 1e3), ("dp_catch", "расстояние до чашки при ловле, мм", 1e3))):
        ax = axs[k]
        for j, n in enumerate(names):
            vals = [scale * float(e[key]) for e in st.summarize(runs[n])["events"]]
            ax.plot(np.arange(1, len(vals) + 1), vals, "o-", color=COL[n], label=n, ms=4)
        ax.set(xlabel="номер передачи", ylabel=ylab); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(folder / "transfer_metrics.png", dpi=140); plt.close(fig)


def fig_errors(runs, folder):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for n, R in runs.items():
        axs[0].plot(R["t"], np.degrees(np.abs(R["err"]).max(axis=1)), color=COL[n], lw=.8, label=n)
        axs[1].plot(R["t"], np.abs(R["tau"]).max(axis=1), color=COL[n], lw=.8, label=n)
    axs[0].set(xlabel="t, с", ylabel="max |e_q|, °", title="Ошибка слежения по суставам"); axs[0].set_yscale("log")
    axs[1].set(xlabel="t, с", ylabel="max |τ|, Н·м", title="Моменты приводов")
    for a in axs: a.grid(alpha=.3)
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(folder / "tracking_errors.png", dpi=140); plt.close(fig)


def fig_poses(R, folder, name="r3"):
    """Положения руки в трёх характерных моментах: бросок, полёт, ловля."""
    ev = st.summarize(R)["events"][0]
    idx = [max(ev["i_rel"] - 80, 0), ev["i_rel"], (ev["i_rel"] + ev["i_catch"]) // 2, ev["i_catch"]]
    titles = ["перед броском", "бросок", "полёт", "ловля"]
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, i, ttl in zip(axs, idx, titles):
        for arm, c in (("A", "tab:blue"), ("B", "tab:orange")):
            p = st.arm_points(R, arm, i)
            ax.plot(p[:, 0], p[:, 2], "-o", color=c, lw=3, ms=5)
        ax.plot(R["ball"][i, 0], R["ball"][i, 2], "ko", ms=7)
        ax.plot(R["ball"][:i + 1, 0], R["ball"][:i + 1, 2], "k", lw=.5)
        ax.set(title=f"{ttl}, t={R['t'][i]:.2f} с", xlabel="x, м"); ax.set_aspect("equal"); ax.grid(alpha=.3)
    axs[0].set_ylabel("z, м")
    fig.tight_layout(); fig.savefig(folder / f"poses_{name}.png", dpi=140); plt.close(fig)


def fig_dh_validation(folder, n=300, seed=1):
    rng = np.random.default_rng(seed)
    P = Params()
    l1, l2 = P.l1, P.l2
    dh = dh_from_2r(l1, l2); bp = base_pose_2d((0.0, 0.3))
    fk_err, ik_err = [], []
    for _ in range(n):
        q = np.array([rng.uniform(0.2, 1.4), rng.uniform(-2.2, -0.4)])
        T = fk_dh(q, dh, bp, use_2d=True)
        ref = fk(q, l1, l2, (0.0, 0.3))
        fk_err.append(np.linalg.norm(T[[0, 2], 3] - np.asarray(ref)[:2]))
        q0 = q + rng.normal(0, 0.15, 2)
        qs = ik_dh(T, dh, bp, q0, use_2d=True, check=False)
        ik_err.append(np.linalg.norm(fk_dh(qs, dh, bp, use_2d=True)[:3, 3] - T[:3, 3]))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].hist(np.log10(np.array(fk_err) + 1e-18), bins=25, color="tab:blue")
    axs[0].set(xlabel="lg(ошибка), м", ylabel="число поз", title="fk_dh против fk из planner.py")
    axs[1].hist(np.log10(np.array(ik_err) + 1e-18), bins=25, color="tab:green")
    axs[1].set(xlabel="lg(остаточная ошибка), м", title="ik_dh: fk(ik(x)) против x")
    for a in axs: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(folder / "dh_validation.png", dpi=140); plt.close(fig)
    return float(np.max(fk_err)), float(np.max(ik_err))


def fig_identification(ad, folder):
    c = ad["calibration"]
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    for h, lab, ls in ((c["histA"], "рука A", "-"), (c["histB"], "рука B", "--")):
        axs[0].plot(h[:, 0], ls, color="tab:blue", label=f"a₁, {lab}")
        axs[0].plot(h[:, 1], ls, color="tab:orange", label=f"a₂, {lab}")
    axs[0].axhline(0.66, color="tab:blue", lw=.5, ls=":"); axs[0].axhline(0.54, color="tab:orange", lw=.5, ls=":")
    axs[0].set(xlabel="шаг оценивания", ylabel="длина, м", title="Сходимость оценок длин звеньев"); axs[0].legend(fontsize=7)
    for key, col, lab in (("nominal", "tab:red", "план по 0,60/0,60"), ("adapted", "tab:green", "план по оценённым длинам"), ("known", "k", "план по истинным длинам")):
        R = ad[key]
        z = np.clip(R["ball"][:, 2], -0.5, None)
        axs[1].plot(R["t"], z, color=col, lw=1.0, label=lab)
    axs[1].set(xlabel="t, с", ylabel="z мяча, м", title="Высота мяча"); axs[1].legend(fontsize=7)
    for key, col in (("known", "k"), ("adapted", "tab:green")):
        vals = [1e3 * float(e["dev_max"]) for e in st.summarize(ad[key])["events"]]
        axs[2].plot(np.arange(1, len(vals) + 1), vals, "o-", color=col, label={"known": "истинные длины", "adapted": "оценённые длины"}[key])
    axs[2].set(xlabel="номер передачи", ylabel="отклонение от параболы, мм", title="Точность передач"); axs[2].legend(fontsize=7)
    for a in axs: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(folder / "identification.png", dpi=140); plt.close(fig)


def animate(R, folder, name="diagonal", step=25, fps=20):
    t = R["t"]; idx = np.arange(0, len(t), step)
    fig = plt.figure(figsize=(10, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d"); axs = fig.add_subplot(1, 2, 2)
    b = R["ball"]
    xs = np.r_[R["handA"][:, 0], R["handB"][:, 0]]
    zs = np.clip(b[:, 2], 0, None)
    def draw(k):
        i = idx[k]
        ax.cla(); axs.cla()
        for arm, c in (("A", "tab:blue"), ("B", "tab:orange")):
            p = st.arm_points(R, arm, i)
            ax.plot(*p.T, "-o", color=c, lw=3, ms=4)
            axs.plot(p[:, 0], p[:, 1], "-o", color=c, lw=3, ms=4)
        j = slice(max(0, i - 250), i + 1)
        ax.plot(*b[j].T, "k", lw=.8); ax.plot(*b[i], "ko", ms=6)
        axs.plot(b[j, 0], b[j, 1], "k", lw=.8); axs.plot(b[i, 0], b[i, 1], "ko", ms=6)
        ax.set(xlim=(xs.min() - .1, xs.max() + .1), ylim=(-.5, .5), zlim=(0, zs.max() + .2), xlabel="x", ylabel="y", zlabel="z")
        ax.set_title(f"t = {t[i]:.2f} с"); ax.view_init(22, -62)
        axs.set(xlim=(xs.min() - .1, xs.max() + .1), ylim=(-.5, .5), xlabel="x, м", ylabel="y, м", title="Вид сверху"); axs.grid(alpha=.3)
    fig.tight_layout()
    FuncAnimation(fig, draw, frames=len(idx)).save(folder / f"juggling_{name}.gif", writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
