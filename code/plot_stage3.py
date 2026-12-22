"""Этап 3. Траектории, силы контакта, ошибка слежения и анимация."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from planner import fk

BALL_COLORS = ("k", "tab:green", "tab:red")


def plot(R, stats, folder):
    P, S, t = R["P"], R["S"], R["t"]
    pa, pb = S["par_ab"], S["par_ba"]
    balls = R["balls"]

    # параболы и фактические траектории мячей
    fig, ax = plt.subplots(figsize=(9, max(4.2, 2.6*max(pa.H, pb.H))))
    for p, col, lab in ((pa, "tab:blue", "план A→B"), (pb, "tab:orange", "план B→A")):
        tt = np.linspace(0, p.T, 100)
        xy = p.pos(tt)
        ax.plot(xy[:, 0], xy[:, 1], "--", color=col, lw=2, label=f"{lab}: T={p.T:.2f} с, H={p.H:.2f} м")
    for i, ball in enumerate(balls):
        lab = "мяч в MuJoCo" if len(balls) == 1 else f"мяч {i+1} в MuJoCo"
        ax.plot(*ball["ball"].T, color=BALL_COLORS[i], lw=.8, alpha=.7, label=lab)
    if P.moving:
        ax.plot(*R["baseB"].T, color="tab:orange", label="ход опоры B")
    ax.plot([P.xA_base, P.xB_base], [P.z_sh, P.zB_base], "k^", ms=9, label="основания рук")
    ax.set(xlabel="x, м", ylabel="z, м", aspect="equal")
    ax.grid(alpha=.3)
    if len(balls) > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    else:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder/f"trajectories_{P.n_balls}.png", dpi=150)
    plt.close(fig)

    # z(t), силы контакта с каждым захватом, ошибка слежения
    fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    for i, ball in enumerate(balls):
        ax[0].plot(t, ball["ball"][:, 1], color=BALL_COLORS[i], label=f"мяч {i+1}")
    ax[0].set_ylabel("z мяча, м")
    if len(balls) > 1:
        ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=len(balls), fontsize=8)
    for name in "AB":
        ax[1].plot(t, sum(ball["f"+name] for ball in balls), label="захват "+name)
    ax[1].set_ylabel("сила контакта, Н")
    ax[1].legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, fontsize=8)
    ax[2].plot(t, np.degrees(R["err"]))
    ax[2].set(ylabel="ошибка слежения суставов, °", xlabel="t, с")
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(folder/f"contact_forces_{P.n_balls}.png", dpi=150)
    plt.close(fig)

    # силы по мячам и минимальный зазор
    fig, ax = plt.subplots(2 + int(len(balls) > 1), 1, figsize=(9, 7), sharex=True)
    for a, name in zip(ax, "AB"):
        for i, ball in enumerate(balls):
            a.plot(t, ball["f"+name], color=BALL_COLORS[i], label=f"мяч {i+1}")
        a.set_ylabel(f"сила в захвате {name}, Н")
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=len(balls), fontsize=8)
    if stats["gap"] is not None:
        gap = stats["gap"]*1000
        i = np.argmin(gap)
        ax[2].plot(t, gap, "k")
        ax[2].plot(t[i], gap[i], "ro", ms=5, label=f"минимум {gap[i]:.1f} мм")
        ax[2].set_ylabel("мин. зазор, мм")
        ax[2].legend(loc="lower left", bbox_to_anchor=(0, 1), fontsize=8)
    ax[-1].set_xlabel("t, с")
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(folder/f"results_{P.n_balls}.png", dpi=150)
    plt.close(fig)

def animate(R, folder):
    """Два звена каждой руки по углам из MuJoCo, след мяча за последние 0,3 с."""
    P, S, t = R["P"], R["S"], R["t"]
    pa, pb = S["par_ab"], S["par_ba"]
    bases = {"A": (P.xA_base, P.z_sh), "B": (P.xB_base, P.zB_base)}
    nj = 3 if P.wrist else 2
    qcols = {"A": R["q"][:, :nj], "B": R["q"][:, nj:2*nj]}

    H = max(pa.H, pb.H)
    height = max(4, 2.5*(H+.5))
    fig, ax = plt.subplots(figsize=(8, height))
    ax.set(xlim=(-.4, P.xB_base+.4), ylim=(-.35, H+.15), aspect="equal")
    ax.grid(alpha=.3)
    for p in (pa, pb):
        xy = p.pos(np.linspace(0, p.T, 100))
        ax.plot(xy[:, 0], xy[:, 1], ":", color="gray")
    lnA, = ax.plot([], [], "o-", color="tab:blue", lw=4)
    lnB, = ax.plot([], [], "o-", color="tab:orange", lw=4)
    balls, trails = [], []
    for i in range(P.n_balls):
        balls.append(ax.plot([], [], "o", color=BALL_COLORS[i], ms=300*P.r_ball, zorder=3)[0])
        trails.append(ax.plot([], [], color=BALL_COLORS[i], lw=.6)[0])
    ttl = ax.set_title("")
    idx = np.arange(0, len(t), 15)

    def fr(k):
        i = idx[k]
        bases["B"] = R["baseB"][i]
        for n, ln in (("A", lnA), ("B", lnB)):
            q = qcols[n][i]
            pts = np.array([bases[n],
                            [bases[n][0] + P.l1*np.cos(q[0]), bases[n][1] + P.l1*np.sin(q[0])],
                            fk(q, P.l1, P.l2, bases[n])])
            ln.set_data(pts[:, 0], pts[:, 1])
        j = max(0, i-300)
        for ball, trail, log in zip(balls, trails, R["balls"]):
            xy = log["ball"]
            ball.set_data([xy[i, 0]], [xy[i, 1]])
            trail.set_data(xy[j:i, 0], xy[j:i, 1])
        ttl.set_text(f"t = {t[i]:.2f} с")
        return lnA, lnB, *balls, *trails, ttl

    anim = FuncAnimation(fig, fr, frames=len(idx), blit=False)
    anim.save(folder/f"juggling_{P.n_balls}.gif", writer=PillowWriter(fps=30), dpi=70)
    plt.close(fig)
