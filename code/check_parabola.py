"""Проверка парабол: время полёта и траектория против свободного полёта мяча в MuJoCo; рисунок images/p1.png."""
import os, sys
_h = os.path.dirname(os.path.abspath(__file__)); os.chdir(_h); sys.path.insert(0, _h)
import numpy as np, mujoco
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from parabola import two_parabolas, Parabola, G
from params import Params

XML = """<mujoco><option gravity="0 0 -9.81" integrator="RK4" timestep="1e-4"/>
<worldbody><body name="ball" pos="0 0 0"><freejoint/><geom type="sphere" size="0.03" mass="0.05" contype="0" conaffinity="0"/></body></worldbody></mujoco>"""

def mj_flight(p: Parabola):
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
    d.qpos[:3] = [p.p0[0], 0, p.p0[1]]; d.qvel[:3] = [p.vx, 0, p.vz0]
    mujoco.mj_forward(m, d)
    traj, prev = [], None
    while True:
        t0, z0 = d.time, d.qpos[2]; x0 = d.qpos[0]
        mujoco.mj_step(m, d)
        traj.append((d.time, d.qpos[0], d.qpos[2]))
        if d.time > 0.5 * p.T and d.qpos[2] <= p.p1[1]:       # пересечение высоты ловли на спуске
            z_a, z_b = traj[-2][2], traj[-1][2]; f = (z_a - p.p1[1]) / (z_a - z_b)
            t_c = traj[-2][0] + f * (traj[-1][0] - traj[-2][0])
            x_c = traj[-2][1] + f * (traj[-1][1] - traj[-2][1]); break
    return t_c, x_c, np.array([(0.0, p.p0[0], p.p0[1])] + traj)

P = Params(); D = P.D
p1, p2 = two_parabolas(P)
rows = []
for n, p in (("A→B", p1), ("B→A", p2)):
    t_c, x_c, tr = mj_flight(p)
    zmax = tr[:, 2].max()
    tt = np.linspace(0, p.T, 400); dev = np.abs(p.pos(tt)[:, 1][:len(tt)] - np.interp(tt, tr[:, 0], tr[:, 2])).max()
    print(f"{n}: T_аналит={p.T:.5f} с, T_MuJoCo={t_c:.5f} с (Δ={abs(t_c-p.T):.1e}); x при ловле: {x_c:.5f} (цель {p.p1[0]:.3f}); "
          f"вершина {zmax:.4f} (H={p.H:.4f}); max|Δz| по траектории {dev:.1e} м")
    assert abs(t_c - p.T) < 1e-3 and abs(x_c - p.p1[0]) < 1e-3

fig, ax = plt.subplots(figsize=(8, 3.8))
for p, col, lab in ((p1, "tab:blue", "A→B"), (p2, "tab:orange", "B→A")):
    tt = np.linspace(0, p.T, 200); xy = p.pos(tt)
    ax.plot(xy[:, 0], xy[:, 1], col, label=f"{lab}: $T$={p.T:.3f} с, вершина {p.H:.2f} м"); ax.plot(*xy[0], "o", color=col); ax.plot(*xy[-1], "s", color=col, mfc="none")
ax.plot([0, D], [0, 0], "k^", ms=10, label="основания манипуляторов")
ax.set(xlabel="$x$, м", ylabel="$z$, м", aspect="equal"); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower center")
fig.tight_layout(); fig.savefig("../images/p1.png", dpi=150)
