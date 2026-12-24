"""Жонглирование двумя 2-звенными манипуляторами (этапы 1–3). Запуск:
   python run.py            — расчёт, таблица событий, графики и анимация в ../output
   python run.py --stage3   — от одного до трёх мячей
   python run.py --view     — дополнительно показать модель в окне MuJoCo (на macOS: mjpython run.py --view)
"""
import os, sys, argparse
_h = os.path.dirname(os.path.abspath(__file__)); os.chdir(_h); sys.path.insert(0, _h)
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from params import Params, G
from simulate import simulate, analyse
from planner import fk

from stage2 import setup, launch

parser = argparse.ArgumentParser()
parser.add_argument("--view", action="store_true")
stages = parser.add_mutually_exclusive_group()
stages.add_argument("--stage2", action="store_true")
stages.add_argument("--stage3", action="store_true", help="регулируемые дуги и число мячей")
stages.add_argument("--stage4", action="store_true", help="трёхмерное жонглирование, схемы 3R и адаптация длин звеньев")
parser.add_argument("--balls", type=int, choices=(1, 2, 3), help="этап 3, число мячей (по умолчанию 2)")
parser.add_argument("--high_flight", "--high-flight", "--high-period", type=float, help="этап 3, время высокой дуги A→B в секундах")
parser.add_argument("--no_gif", "--no-gif", action="store_true", help="этап 3, пропустить создание GIF")
parser.add_argument("--switch_interval", "--switch-interval", type=float, help="этап 3, интервал между тактами, с")
for key in ("dx", "dy", "radius", "mass", "flight", "cycles", "motion_x", "motion_y", "period", "delay", "noise", "velocity_noise", "seed"):
    parser.add_argument("--"+key, type=int if key in ("cycles", "seed") else float)
args = parser.parse_args()
options = {k: v for k, v in vars(args).items() if k not in ("view", "stage2", "stage3", "stage4", "no_gif") and v is not None}

# --- этап 4
if args.stage4:
    from pathlib import Path
    import stage4, plot_stage4 as ps
    if args.view:
        simulate(stage4.make("diagonal"), interactive=True)
        sys.exit()
    OUT = Path("../output/stage4").resolve(); OUT.mkdir(parents=True, exist_ok=True)
    runs = {n: simulate(stage4.make(n)) for n in stage4.SCENARIOS}
    ad = stage4.adaptation_experiment()
    rows = stage4.report(runs, ad, OUT)
    ps.save_events(runs, OUT)
    ps.fig_trajectories(runs["diagonal"], OUT); ps.fig_height(runs, OUT); ps.fig_metrics(runs, OUT)
    ps.fig_errors(runs, OUT); ps.fig_poses(runs["r3"], OUT); ps.fig_identification(ad, OUT)
    print("DH: макс. ошибка fk / ik:", ps.fig_dh_validation(OUT))
    if not args.no_gif:
        ps.animate(runs["diagonal"], OUT, "diagonal"); ps.animate(runs["r3"], OUT, "r3")
    print("готово:", OUT)
    sys.exit(0 if all(r[2] >= r[3] for r in rows if r[0] != "nominal") else 1)

# --- этап 3
if args.stage3:
    from pathlib import Path
    import stage3
    from plot_stage3 import plot, animate

    try:
        P = stage3.setup(**options)
        R = simulate(P, interactive=args.view)
    except ValueError as exc:
        parser.error(str(exc))
    if args.view:
        sys.exit()
    OUT = Path("../output/stage3").resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = stage3.report(R, OUT)
    plot(R, stats, OUT)
    if not args.no_gif:
        animate(R, OUT)
    print("готово:", OUT)
    sys.exit(0 if stats["complete"] else 1)

if args.no_gif or any(key in options for key in ("balls", "high_flight", "switch_interval")):
    parser.error("--balls, --high_flight, --switch_interval и --no_gif используются с --stage3")

# --- этапы 1 и 2
stage2 = args.stage2 or bool(options)
P = setup(**options) if stage2 else Params()
OUT = os.path.abspath("../output/stage2_v2/demo" if stage2 else "../output")
os.makedirs(OUT, exist_ok=True)
if args.view:
    simulate(P, interactive=True)
    sys.exit()

R = simulate(P); ev = analyse(R); S = R["S"]; t = R["t"]
good = [e for e in ev if e["thrower"] != e["catcher"] and e["T_fl"] > 0.2]
lines = ["thrower catcher t_release T_flight T_plan |dv_release| max_dev_parabola catch_distance"]
for key in ("ab", "ba"):
    speed, angle = launch(S["par_"+key])
    print(f"{key.upper()}  {speed:.3f} м/с  {angle:.2f}°")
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
if P.moving:
    ax.plot(*R["baseB"].T, color="tab:orange", label="ход опоры B")
ax.plot([P.xA_base, P.xB_base], [P.z_sh, P.zB_base], "k^", ms=9, label="основания рук")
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
bases = {"A": (P.xA_base, P.z_sh), "B": (P.xB_base, P.zB_base)}
nj = 3 if P.wrist else 2
qcols = {"A": R["q"][:, 0:nj], "B": R["q"][:, nj:2 * nj]}
fig, ax = plt.subplots(figsize=(8, 4)); ax.set(xlim=(-0.4, P.xB_base + 0.4), ylim=(-0.35, max(pa.H, pb.H)+.15), aspect="equal"); ax.grid(alpha=.3)
for p in (pa, pb):
    tt = np.linspace(0, p.T, 100); xy = p.pos(tt); ax.plot(xy[:, 0], xy[:, 1], ":", color="gray")
lnA, = ax.plot([], [], "o-", color="tab:blue", lw=4); lnB, = ax.plot([], [], "o-", color="tab:orange", lw=4)
ball, = ax.plot([], [], "o", color="k", ms=300*P.r_ball); trail, = ax.plot([], [], "k", lw=.6); ttl = ax.set_title("")
idx = np.arange(0, len(t), 15)
def fr(k):
    i = idx[k]
    bases["B"] = R["baseB"][i]
    for n, ln in (("A", lnA), ("B", lnB)):
        q = qcols[n][i]; pts = np.array([bases[n],
                                         [bases[n][0] + P.l1 * np.cos(q[0]), bases[n][1] + P.l1 * np.sin(q[0])], fk(q, P.l1, P.l2, bases[n])])
        ln.set_data(pts[:, 0], pts[:, 1])
    ball.set_data([R["ball"][i, 0]], [R["ball"][i, 1]]); j = max(0, i - 300); trail.set_data(R["ball"][j:i, 0], R["ball"][j:i, 1]); ttl.set_text(f"t = {t[i]:.2f} с")
    return lnA, lnB, ball, trail, ttl
FuncAnimation(fig, fr, frames=len(idx), blit=False).save(f"{OUT}/juggling.gif", writer=PillowWriter(fps=30), dpi=70)
print("готово:", OUT)
