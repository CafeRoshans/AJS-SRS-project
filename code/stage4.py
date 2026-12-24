"""Этап 4: трёхмерное жонглирование, схемы с числом звеньев больше двух и адаптация к неточной кинематике."""
import numpy as np
from params import Params
from simulate import simulate, analyse
from adaptive_controller import OnlineKinematicsEstimator

TRUE_2R = [(0.66, 0.0, 0.0, 0.0), (0.54, 0.0, 0.0, 0.0)]      # фактические длины звеньев (адаптация)
NOMINAL_2R = [(0.60, 0.0, 0.0, 0.0), (0.60, 0.0, 0.0, 0.0)]   # длины, заложенные в планировщик
ARM_3R = [(0.40, 0.0, 0.0, 0.0), (0.40, 0.0, 0.0, 0.0), (0.30, 0.0, 0.0, 0.0)]

BASE = dict(use_3d=True, wrist_roll=True, n_cycles=4)

SCENARIOS = {
    "offset": ("Смещение траектории по y на 0,10 м", dict(y_throw=0.10, y_catch=0.10)),
    "diagonal": ("Диагональный перенос: y от +0,06 до −0,06 м", dict(y_throw=0.06, y_catch=-0.06)),
    "wide": ("Смещение по y на 0,15 м, удержание 0,85 с", dict(y_throw=0.15, y_catch=0.15, T_hold=0.85)),
    "r3": ("Три звена 0,40 + 0,40 + 0,30 м, диагональный перенос",
           dict(y_throw=0.06, y_catch=-0.06, dh_A=ARM_3R, dh_B=ARM_3R)),
}


def make(name, **extra):
    return Params(**{**BASE, **SCENARIOS[name][1], **extra})


def arm_points(R, arm, i):
    """Точки шарниров руки в мировых координатах (шаг записи i) по углам суставов и схеме DH."""
    P = R["P"]
    dh = P.dh_A if arm == "A" and P.dh_A else P.dh_B if arm == "B" and P.dh_B else None
    lens = [d[0] for d in dh] if dh else [P.l1, P.l2]
    n = 1 + len(lens) + 2
    cols = R["q"][i, : n] if arm == "A" else R["q"][i, n: 2 * n]
    yaw, pitch = cols[0], cols[1: 1 + len(lens)]
    base = np.array([P.xA_base, 0.0, P.z_sh]) if arm == "A" else R["baseB"][i]
    u = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    pts, ang, r, z = [base.copy()], 0.0, 0.0, 0.0
    for a_i, q in zip(lens, pitch):
        ang += q
        r += a_i * np.cos(ang); z += a_i * np.sin(ang)
        pts.append(base + r * u + np.array([0.0, 0.0, z]))
    return np.array(pts)


def summarize(R):
    ev = analyse(R)
    good = [e for e in ev if e["thrower"] != e["catcher"] and e["T_fl"] > 0.15]
    P = R["P"]
    return dict(
        transfers=len(good), planned=2 * P.n_cycles,
        complete=len(good) >= 2 * P.n_cycles and R["ball"][:, 2].min() > 0.1,
        max_dv=max((e["dv"] for e in good), default=np.nan),
        max_dev_mm=1e3 * max((e["dev_max"] for e in good), default=np.nan),
        z_min=float(R["ball"][:, 2].min()),
        err_deg=float(np.degrees(np.abs(R["err"]).max())),
        events=good)


def identify(R, arm, nominal, gain=0.5, stride=20, passes=3):
    """Оценка длин звеньев по журналу движения: углы суставов и измеренное положение схвата."""
    P = R["P"]
    est = OnlineKinematicsEstimator(nominal, gain=gain, use_2d=True)
    n = 1 + len(nominal) + 2
    qs = R["q"][:, : n] if arm == "A" else R["q"][:, n: 2 * n]
    hand = R["handA"] if arm == "A" else R["handB"]
    base = np.array([P.xA_base, 0.0, P.z_sh]) if arm == "A" else R["baseB"]
    lengths = []
    for _ in range(passes):
        for i in range(0, len(qs), stride):
            yaw = qs[i, 0]
            b = base if arm == "A" else base[i]
            d = hand[i] - b
            r = d[0] * np.cos(yaw) + d[1] * np.sin(yaw)
            est.update(qs[i, 1: 1 + len(nominal)], np.array([r, d[2]]), (0.0, 0.0))
            lengths.append(est.lengths.copy())
    return est, np.array(lengths)


def adaptation_experiment():
    kw = dict(y_throw=0.06, y_catch=-0.06, dh_A=TRUE_2R, dh_B=TRUE_2R)
    out = {}
    out["known"] = simulate(make("diagonal", **kw))
    out["nominal"] = simulate(make("diagonal", plan_dh_A=NOMINAL_2R, plan_dh_B=NOMINAL_2R, **kw))
    # калибровка: руки отрабатывают траекторию по неточной схеме, а положение схвата измеряется
    cal = Params(**{**BASE, **kw, "plan_dh_A": NOMINAL_2R, "plan_dh_B": NOMINAL_2R, "n_cycles": 1, "replan": False})
    Rc = simulate(cal)
    estA, histA = identify(Rc, "A", NOMINAL_2R)
    estB, histB = identify(Rc, "B", NOMINAL_2R)
    out["calibration"] = dict(histA=histA, histB=histB, lengthsA=estA.lengths, lengthsB=estB.lengths)
    est_dh = lambda est: [(float(a), 0.0, 0.0, 0.0) for a in est.lengths]
    out["adapted"] = simulate(make("diagonal", plan_dh_A=est_dh(estA), plan_dh_B=est_dh(estB), **kw))
    return out


def report(runs, ad, folder):
    """Таблица сводных показателей (CSV) и текст для консоли."""
    import csv
    rows = []
    for name, R in runs.items():
        s = summarize(R)
        rows.append([name, SCENARIOS[name][0], s["transfers"], s["planned"], round(s["max_dv"], 3), round(s["max_dev_mm"], 1), round(s["z_min"], 3)])
    for key, lab in (("known", "Длины 0,66/0,54, план по истинным"), ("nominal", "Длины 0,66/0,54, план по 0,60/0,60"), ("adapted", "Длины 0,66/0,54, план по оценённым")):
        s = summarize(ad[key])
        rows.append([key, lab, s["transfers"], s["planned"], round(s["max_dv"], 3), round(s["max_dev_mm"], 1), round(s["z_min"], 3)])
    with open(folder / "summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "description", "transfers", "planned", "max_dv_mps", "max_dev_mm", "z_min_m"]); w.writerows(rows)
    for r in rows: print(*r)
    return rows
