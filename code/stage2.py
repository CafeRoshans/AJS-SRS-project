"""Адаптация к положению B и параметрам мяча. Все входы в СИ."""
import math
import numpy as np
from params import Params
from simulate import simulate, analyse


def calibrated_time(dx, dy, radius, mass):
    """Ближайший узел сетки настройки. При равенстве выбираем базовый режим."""
    if radius > .02:
        return .45
    if abs(dx) > .05 and abs(dy) > .05:
        if (dx < 0 and mass > (.04 if dy < 0 else .065)) or (dx > 0 and dy < 0 and mass < .04):
            return .43
    return .40


def setup(dx=0., dy=0., radius=.03, mass=.05, cycles=4, flight=None, **settings):
    # Эмпирическая настройка для малого мяча. flight задаёт контрольный режим.
    if flight is None:
        flight = calibrated_time(dx, dy, radius, mass)
    if not math.isfinite(flight) or flight <= .2 or abs(dy)+.05 >= 9.81*flight**2/2:
        raise ValueError("Для ловли на нисходящей ветви увеличьте время полёта")
    if settings.get("motion_x") or settings.get("motion_y"):
        # До контакта со стенкой чашки наблюдение лучше описывает свободный полёт.
        settings.setdefault("t_replan", min(.14, flight/2))
    return Params(dx=dx, dy=dy, r_ball=radius, m_ball=mass, n_cycles=cycles,
                  T_ab=flight, T_ba=flight, refine_hold=False, **settings)


def launch(par):
    """Скорость и угол возвышения над горизонталью в сторону партнёра."""
    return math.hypot(*par.v0), math.degrees(math.atan2(par.vz0, abs(par.vx)))


def measure(args):
    P = setup(*args)
    R = simulate(P)
    return score(R)


def score(R):
    P = R["P"]
    S, t = R["S"], R["t"]
    row = dict(flight_s=P.T_ab, dx_m=P.dx, dy_m=P.dy, radius_mm=round(P.r_ball*1000, 5),
               mass_g=round(P.m_ball*1000, 5), planned=2*P.n_cycles)
    for direction in ("ab", "ba"):
        row[direction+"_m_s"], row[direction+"_deg"] = launch(S["par_"+direction])
    events = iter(e for e in analyse(R) if e["thrower"] != e["catcher"])
    errors, deviations = [], []
    for i in range(2*P.n_cycles):
        receiver = "BA"[i % 2]
        tc = (i//2)*S["Tcyc"] + P.T_ab + (i % 2)*(P.T_hold+P.T_ba)
        e = next(events, None)
        if (not e or e["catcher"] != receiver or abs(e["t_catch"]-tc) > .12
                or e["T_fl"] < .2):
            break
        # Повторный контакт в конце удержания исключает одиночный удар.
        window = (t >= tc+P.T_hold-.15) & (t <= tc+P.T_hold-.02)
        if not np.any(R["f"+receiver][window] > 1e-3):
            break
        errors.append(e["dv"])
        deviations.append(e["dp_catch"]*1000)
    row.update(caught=len(errors), complete=int(len(errors)==row["planned"]),
               mean_dv_m_s=np.mean(errors) if errors else None,
               mean_catch_error_mm=np.mean(deviations) if errors else None,
               peak_contact_N=max(R["fA"].max(), R["fB"].max()))
    return row
