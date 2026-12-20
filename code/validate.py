"""Сравнение версий на исходной и промежуточной сетках и при движении B."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from stage2 import setup, score
from simulate import simulate

OUT = Path(__file__).resolve().parents[1]/"output"/"stage2_v2"


def cases():
    original = product((-.1, 0., .1), (-.1, 0., .1), (.02, .03, .04), (.03, .05, .08))
    for x, y, r, m in original:
        yield "grid", dict(dx=x, dy=y, radius=r, mass=m)
        if r == .02 and setup(x, y, r, m).T_ab != .40:
            yield "failure_v1", dict(dx=x, dy=y, radius=r, mass=m, flight=.4)
    for x, y, r, m in product((-.075, .075), (-.075, .075), (.02, .025, .035), (.035, .06, .07)):
        args = dict(dx=x, dy=y, radius=r, mass=m)
        yield "new", args
        if r == .02 and setup(**args).T_ab != .40:
            yield "new_v1", dict(**args, flight=.40)
    for r in (.02, .03, .04):
        motion = dict(radius=r, motion_x=.05, motion_y=.03, period=3.)
        yield "moving", motion
        yield "late_delayed", dict(**motion, delay=.02, t_replan=.08)
        yield "delayed", dict(**motion, delay=.02)
        for seed in range(10):
            if seed < 5:
                yield "late_noisy", dict(**motion, delay=.02, noise=.001, velocity_noise=.01,
                                         seed=seed, t_replan=.08)
            yield "noisy", dict(**motion, delay=.02, noise=.001, velocity_noise=.01, seed=seed)


def transfers(R):
    """Окна привязаны к расписанию, в том числе если мяч не попал в чашку."""
    p, t = R["P"], R["t"]
    dt = t[1]-t[0]
    for i in range(2*p.n_cycles):
        src, dst = ("A", "B") if i%2 == 0 else ("B", "A")
        par = R["S"]["par_"+src.lower()+dst.lower()]
        tr = (i//2)*R["S"]["Tcyc"] + (i%2)*(p.T_ab+p.T_hold)
        tc = tr+par.T
        force = R["f"+dst]
        src_contact = R["f"+src] > 1e-3
        exits = np.flatnonzero(src_contact[:-1] & ~src_contact[1:] &
                               (abs(t[1:]-tr) <= .15))+1
        release = exits[-1] if exits.size else None
        # Сохраняем и ранние удары, даже когда они нарушают критерий зачёта.
        near = (t >= tr) & (t <= tc+.12)
        hits = np.flatnonzero(near & (force > 1e-3))
        j = hits[0] if hits.size else np.argmin(abs(t-tc))
        delta = R["ball"][j]-R["hand"+dst][j]
        normal = R["n"+dst][j]
        hold = (t >= t[j]) & (t < tc+p.T_hold)
        contacts = np.flatnonzero(hold & (force > 1e-3))
        gaps = (np.diff(contacts)-1)*dt
        yield dict(transfer=i+1, receiver=dst, hit=int(bool(hits.size)),
                   arrival_error_ms=(t[j]-tc)*1000 if hits.size else None,
                   planned_m_s=np.linalg.norm(par.v0),
                   release_m_s=np.linalg.norm(R["vball"][release]) if release is not None else None,
                   dv_m_s=np.linalg.norm(R["vball"][release]-par.v0) if release is not None else None,
                   lateral_mm=1000*(delta[0]*normal[1]-delta[1]*normal[0]),
                   gap_mm=1000*(delta@normal-p.r_ball),
                   peak_N=force[abs(t-t[j]) <= .05].max(), contact_ms=1000*dt*contacts.size,
                   bounces=int(np.count_nonzero(gaps >= .009999)))


def evaluate(case):
    group, args = case
    p = setup(**args)
    result = simulate(p)
    row = dict(group=group, **score(result))
    for key in ("t_replan", "motion_x", "motion_y", "period", "delay", "noise", "velocity_noise", "seed"):
        row[key] = getattr(p, key)
    row["corrections"] = sum(not a.get("skipped") for a in result["replans"])
    details = list(transfers(result))[:row["caught"]+1]
    return row, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool, (OUT/"runs.csv").open("w", newline="") as f, \
            (OUT/"transfers.csv").open("w", newline="") as g:
        for n, (row, details) in enumerate(pool.map(evaluate, cases()), 1):
            if n == 1:
                runs = csv.DictWriter(f, ["id", *row], lineterminator="\n")
                events = csv.DictWriter(g, ["id", *details[0]], lineterminator="\n")
                runs.writeheader()
                events.writeheader()
            runs.writerow(dict(id=n, **row))
            events.writerows(dict(id=n, **event) for event in details)
            f.flush()
            g.flush()
            print(n, row["group"], row["caught"], flush=True)


if __name__ == "__main__":
    main()
