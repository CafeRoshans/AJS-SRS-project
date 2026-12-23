"""Этап 3. Один, два или три мяча и две руки с управляемыми запястьями."""
import csv
from dataclasses import replace
from itertools import combinations
import numpy as np
import stage2
from simulate import analyse


def setup(switch_interval=None, balls=2, high_flight=None, **settings):
    """Время высокой дуги задаётся независимо от низкой и от шага бросков."""
    settings.setdefault("t_replan", .15)
    settings.setdefault("dz_below", .16 if balls == 3 else .135)
    if switch_interval is None:
        switch_interval = .74 if balls == 3 else 1.10
    if balls == 3:
        settings.setdefault("flight", .38)
        settings.setdefault("dz_after", .04)
        settings.setdefault("T_ret2", .08)
        settings.setdefault("T_hold", .36)
    P = stage2.setup(**settings)
    if high_flight is None:
        high_flight = P.T_ba + (switch_interval if balls == 3 else .15)
    return replace(P, n_balls=balls, T_switch=switch_interval, T_ab=high_flight)


def score(R):
    """Сверяем каждую плановую передачу с отдельным журналом контактов её мяча."""
    P, S, t = R["P"], R["S"], R["t"]
    dt = t[1]-t[0]
    events = [analyse(R, ball_index=i) for i in range(P.n_balls)]
    rows = []
    for tc, dst, target in S["catches"]:
        src = "B" if dst == "A" else "A"
        tr = tc - (P.T_ab if src == "A" else P.T_ba)
        k = P.catch_step(tc, dst)
        event = next((e for e in events[target]
                      if e["thrower"] == src and e["catcher"] == dst
                      and abs(e["t_rel"]-tr) <= .12), None)
        # Проверяем удержание в конце фазы, чтобы исключить отскок от края.
        until = (k+1)*P.T_switch - .08
        late = (t >= until - .10) & (t < until)
        force = R["balls"][target]["f"+dst]
        held = np.count_nonzero(force[late] > 1e-3)*dt
        if tr < t[0]:
            # Мяч 3 уже в полёте при запуске. Время отрыва неизвестно.
            hits = np.flatnonzero((force > 1e-3) & (t < until))
            arrival = t[hits[0]] if hits.size else None
            flight_ok = arrival is not None and arrival-t[0] >= .2
        else:
            arrival = event["t_catch"] if event else None
            flight_ok = event is not None and event["T_fl"] >= .2
        ok = flight_ok and abs(arrival-tc) <= .12 and held >= .05
        rows.append(dict(exchange=k+1, ball=target+1,
                         thrower=src, catcher=dst, planned_s=round(tc, 5),
                         release_s=round(event["t_rel"], 5) if event else None,
                         catch_s=round(arrival, 5) if arrival is not None else None,
                         held_ms=round(held*1000, 2), caught=int(ok)))
    gaps = [np.linalg.norm(a["ball"]-b["ball"], axis=1) - 2*P.r_ball
            for a, b in combinations(R["balls"], 2)]
    gap = np.minimum.reduce(gaps) if gaps else None
    caught = sum(row["caught"] for row in rows)
    return dict(events=rows, gap=gap, caught=caught, planned=len(rows),
                complete=caught == len(rows) and R["collision_time"] is None)


def report(R, folder):
    stats = score(R)
    rows = stats["events"]
    P = R["P"]
    with (folder/f"events_{P.n_balls}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Мячей {P.n_balls}   A→B {P.T_ab:g} с   B→A {P.T_ba:g} с   Интервал {P.T_switch:g} с")
    for i in range(1, P.n_balls+1):
        count = sum(row["caught"] for row in rows if row["ball"] == i)
        print(f'Мяч {i}  {count}/{len(rows)//P.n_balls} ловель')
    if stats["gap"] is not None:
        print(f'Минимальный зазор между мячами {stats["gap"].min()*1000:.1f} мм')
    if R["collision_time"] is not None:
        print(f'Столкновение мячей при t = {R["collision_time"]:.4f} с')
    print("Серия пройдена" if stats["complete"] else "Серия не пройдена")
    return stats
