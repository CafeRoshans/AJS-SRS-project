"""Жонглирование двумя 2-звенными манипуляторами (этап 1). Запуск:
   python run.py            — расчёт, таблица событий, графики и анимация в ../output
   python run.py --view     — дополнительно показать модель в окне MuJoCo (на macOS: mjpython run.py --view)
"""
import os, sys
_h = os.path.dirname(os.path.abspath(__file__)); os.chdir(_h); sys.path.insert(0, _h)
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from params import Params, G
from simulate import simulate, analyse
from planner import fk

OUT = os.path.abspath("../output"); os.makedirs(OUT, exist_ok=True)
P = Params()
if "--view" in sys.argv:
    import mujoco, mujoco.viewer, time
    from simulate import build_schedule
    from juggle import build_model, joint_traj, Controller, init_state
    from simulate import choose_alpha
    S = build_schedule(P); tabs = {n: joint_traj(P, S, n) for n in "AB"}
    m, d = build_model(P, choose_alpha(P, S, tabs)); c = Controller(m, tabs, wrist=P.wrist)
    init_state(m, d, c, P, -P.T_hold, v_ball=S["par_ba"].v1)
    with mujoco.viewer.launch_passive(m, d) as v:
        v.cam.azimuth, v.cam.elevation, v.cam.distance, v.cam.lookat[:] = 90, 0, 3.2, (P.D / 2, 0, 0.5)
        while v.is_running() and d.time < S["t_end"] + P.T_hold:
            t = -P.T_hold + d.time; d.ctrl[:] = c.torque(d, t)[0]; mujoco.mj_step(m, d); v.sync(); time.sleep(P.dt)
    sys.exit()

R = simulate(P); ev = analyse(R); S = R["S"]; t = R["t"]
good = [e for e in ev if e["thrower"] != e["catcher"] and e["T_fl"] > 0.2]
lines = ["thrower catcher t_release T_flight T_plan |dv_release| max_dev_parabola catch_dx"]
for e in good:
    lines.append(f"{e['thrower']}->{e['catcher']} {e['t_rel']:.3f} {e['T_fl']:.3f} {e['T_plan']:.3f} {e['dv']:.3f} {1e3*e['dev_max']:.1f}mm {1e3*e['dp_catch']:.1f}mm")
lines.append(f"ball z min/max: {R['ball'][:,1].min():.3f} {R['ball'][:,1].max():.3f}; max joint error deg: {np.degrees(np.abs(R['err']).max()):.3f}")
open(f"{OUT}/events.txt", "w").write("\n".join(lines)); print("\n".join(lines))

# --- график 1: параболы и фактическая траектория мяча
pa, pb = S["par_ab"], S["par_ba"]
fig, ax = plt.subplots(figsize=(9, 4.2))
for p, col, lab in ((pa, "tab:blue", "план A→B"), (pb, "tab:orange", "план B→A")):
    tt = np.linspace(0, p.T, 100); xy = p.pos(tt); ax.plot(xy[:, 0], xy[:, 1], "--", color=col, lw=2, label=f"{lab}: T={p.T:.2f} с, H={p.H:.2f} м")
ax.plot(R["ball"][:, 0], R["ball"][:, 1], "k", lw=.8, alpha=.7, label="мяч в MuJoCo")
ax.plot([P.xA_base, P.xB_base], [P.z_sh] * 2, "k^", ms=9, label="основания рук")
ax.set(xlabel="x, м", ylabel="z, м", aspect="equal"); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/trajectories.png", dpi=150); plt.close(fig)
# --- график 2: z(t), силы контакта, ошибка слежения
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
ax[0].plot(t, R["ball"][:, 1], "k"); ax[0].set_ylabel("z мяча, м")
ax[1].plot(t, R["fA"], label="чашка A"); ax[1].plot(t, R["fB"], label="чашка B"); ax[1].set_ylabel("сила контакта, Н"); ax[1].legend()
ax[2].plot(t, np.degrees(R["err"])); ax[2].set(ylabel="ошибка слежения суставов, °", xlabel="t, с")
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{OUT}/contact_forces.png", dpi=150); plt.close(fig)
# --- анимация
bases = {"A": (P.xA_base, P.z_sh), "B": (P.xB_base, P.z_sh)}
nj = 3 if P.wrist else 2
qcols = {"A": R["q"][:, 0:nj], "B": R["q"][:, nj:2 * nj]}
fig, ax = plt.subplots(figsize=(8, 4)); ax.set(xlim=(-0.4, P.D + 0.4), ylim=(-0.2, 1.1), aspect="equal"); ax.grid(alpha=.3)
for p in (pa, pb):
    tt = np.linspace(0, p.T, 100); xy = p.pos(tt); ax.plot(xy[:, 0], xy[:, 1], ":", color="gray")
lnA, = ax.plot([], [], "o-", color="tab:blue", lw=4); lnB, = ax.plot([], [], "o-", color="tab:orange", lw=4)
ball, = ax.plot([], [], "o", color="k", ms=9); trail, = ax.plot([], [], "k", lw=.6); ttl = ax.set_title("")
idx = np.arange(0, len(t), 15)
def fr(k):
    i = idx[k]
    for n, ln in (("A", lnA), ("B", lnB)):
        q = qcols[n][i]; pts = np.array([bases[n], fk(q[:1].tolist() + [0], P.l1, 0, bases[n]) if False else
                                         [bases[n][0] + P.l1 * np.cos(q[0]), bases[n][1] + P.l1 * np.sin(q[0])], fk(q, P.l1, P.l2, bases[n])])
        ln.set_data(pts[:, 0], pts[:, 1])
    ball.set_data([R["ball"][i, 0]], [R["ball"][i, 1]]); j = max(0, i - 300); trail.set_data(R["ball"][j:i, 0], R["ball"][j:i, 1]); ttl.set_text(f"t = {t[i]:.2f} с")
    return lnA, lnB, ball, trail, ttl
FuncAnimation(fig, fr, frames=len(idx), blit=False).save(f"{OUT}/juggling.gif", writer=PillowWriter(fps=30), dpi=70)
print("готово:", OUT)
