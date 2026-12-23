"""Планирование движения рук: кинематика двухзвенника, траектории схвата (кинематика + расписание цикла)."""
import numpy as np
from params import Params, G
from parabola import two_parabolas


# ------------------------------------------------------------------ кинематика двухзвенника (плоскость x-z)
# угол θ отсчитывается от оси +x против часовой стрелки (к +z)
def fk(q, l1, l2, base):
    q = np.asarray(q, float)
    a1, a12 = q[..., 0], q[..., 0] + q[..., 1]
    return np.stack([base[0] + l1 * np.cos(a1) + l2 * np.cos(a12), base[1] + l1 * np.sin(a1) + l2 * np.sin(a12)], axis=-1)


def ik(p, l1, l2, base, elbow_up=True):
    """Обратная задача: положение схвата p -> (θ1, θ2). elbow_up — локоть выше прямой плечо–схват."""
    x, z = p[..., 0] - base[0], p[..., 1] - base[1]
    c2 = (x**2 + z**2 - l1**2 - l2**2) / (2 * l1 * l2)
    if np.any(np.abs(c2) > 1):
        raise ValueError("точка вне рабочей зоны: |cosθ2|=%.3f" % np.max(np.abs(c2)))
    s2 = np.sqrt(1 - c2**2)
    # для локтя вверх: если схват правее плеча, θ2 < 0; если левее — θ2 > 0
    sign = np.where(x >= 0, -1.0, 1.0) if elbow_up else np.where(x >= 0, 1.0, -1.0)
    th2 = np.arctan2(sign * s2, c2)
    th1 = np.arctan2(z, x) - np.arctan2(l2 * np.sin(th2), l1 + l2 * np.cos(th2))
    return np.stack([th1, th2], axis=-1)


# ------------------------------------------------------------------ квинтический сплайн по узлам (t, p, v, a)
def quintic(t0, t1, s0, s1):
    """Полином 5-й степени между (p0,v0,a0) и (p1,v1,a1); s=(p,v,a) — векторы."""
    T = t1 - t0
    p0, v0, a0 = [np.asarray(x, float) for x in s0]; p1, v1, a1 = [np.asarray(x, float) for x in s1]
    c0, c1, c2 = p0, v0, a0 / 2
    A = np.array([[T**3, T**4, T**5], [3 * T**2, 4 * T**3, 5 * T**4], [6 * T, 12 * T**2, 20 * T**3]])
    rhs = np.stack([p1 - (c0 + c1 * T + c2 * T**2), v1 - (c1 + 2 * c2 * T), a1 - 2 * c2])
    c3, c4, c5 = np.linalg.solve(A, rhs)
    return (c0, c1, c2, c3, c4, c5)


def eval_poly(c, tau):
    tau = np.asarray(tau, float)[..., None]
    p = sum(ci * tau**i for i, ci in enumerate(c))
    v = sum(i * ci * tau**(i - 1) for i, ci in enumerate(c) if i >= 1)
    a = sum(i * (i - 1) * ci * tau**(i - 2) for i, ci in enumerate(c) if i >= 2)
    return p, v, a


def support_path(k0, k1):
    """Путь удержания для перехода между сильно различающимися скоростями.

    Представляем ускорение сверх g как сумму двух импульсов с профилями
    42u(1-u)^5 и 42u^5(1-u), u в [0, 1]. Оба равны нулю на концах.
    Их центры во времени равны 1/4 и 3/4. Из условий на конечную скорость
    и координаты находим веса, затем дважды интегрируем ускорение.
    """
    from math import comb
    t0, p0, v0, g = k0
    t1, p1, v1, _ = k1
    T = t1 - t0
    dv = v1 - v0 - g * T
    dp = (p1 - p0 - v0 * T - g * T**2 / 2) / T
    n = 6
    mu = 2 / (n + 2)
    early = (dp - mu * dv) / (1 - 2 * mu)
    late = dv - early
    coeff = np.zeros((n + 3, 2))
    coeff[:3] = p0, v0, g / 2
    for weight, m in [(early, 1), (late, n - 1)]:
        for j in range(n - m + 1):
            power = m + j
            coeff[power + 2] += (weight * n * (n + 1) * comb(n - m, j) * (-1)**j
                                 / (T**(power + 1) * (power + 2) * (power + 1)))
    return coeff


class Path:
    """Кусочно-полиномиальная траектория по узлам (t, p, v, a)."""
    def __init__(self, knots, shape_hold=False):
        self.knots = knots
        self.segs = []
        for a, b in zip(knots, knots[1:]):
            if shape_hold and _is_free(a) and _is_free(b):
                coeff = support_path(a, b)
            else:
                coeff = quintic(a[0], b[0], a[1:], b[1:])
            self.segs.append((a[0], b[0], coeff))

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, float)); P = np.zeros((len(t), 2)); V = np.zeros_like(P); A = np.zeros_like(P)
        P[t <= self.knots[0][0]] = self.knots[0][1]
        P[t >= self.knots[-1][0]] = self.knots[-1][1]
        for t0, t1, c in self.segs:
            mask = (t > t0) & (t <= t1) & (t < self.knots[-1][0])
            if mask.any():
                P[mask], V[mask], A[mask] = eval_poly(c, t[mask] - t0)
        return P, V, A


# ------------------------------------------------------------------ уточнение фазы удержания
def _is_free(k):
    return abs(k[3][0]) < 1e-9 and abs(k[3][1] + G) < 1e-9 and np.linalg.norm(k[2]) > 1e-9


def refine_holds(knots, margin=0.25):
    """Между узлом ловли и узлом броска (оба: a=(0,-g)) вставляет промежуточный узел, подобранный так, чтобы вертикальное
    ускорение схвата не опускалось ниже -g (сила на мяч f_z=a_z+g остаётся ≥ 0, мяч не отрывается от чашки)."""
    from scipy.optimize import minimize
    out = [knots[0]]
    for k0, k1 in zip(knots[:-1], knots[1:]):
        if _is_free(k0) and _is_free(k1) and k1[0] - k0[0] > 0.05:
            T = k1[0] - k0[0]; tm = 0.5 * (k0[0] + k1[0])
            c = quintic(k0[0], k1[0], k0[1:], k1[1:]); p0, v0, a0 = [u[0] for u in eval_poly(c, np.array([T / 2]))]
            ts = np.linspace(0, T, 60); sh = np.sin(np.pi * ts / T) ** 2

            def build(x):
                m = (tm, np.array([p0[0], x[0]]), np.array([v0[0], x[1]]), np.array([a0[0], x[2]]))
                return [k0, m, k1]

            def cost(x):
                kn = build(x); Pth = Path(kn); _, _, A = Pth(k0[0] + ts)
                viol = np.maximum(0, margin * G * sh - (A[:, 1] + G))
                return 1e3 * np.sum(viol**2) + 1e-3 * np.mean(A[:, 1]**2) + 1e-3 * np.sum(np.abs(np.diff(A[:, 1])))
            r = minimize(cost, [p0[1], v0[1], a0[1]], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=1500))
            out.append(build(r.x)[1])
        out.append(k1)
    return out


# ------------------------------------------------------------------ расписание цикла
def exchange_schedule(P, par_ab, par_ba, rdyA, rdyB):
    """Два встречных броска за обмен. Через P.n_balls тактов повторяется порядок мячей."""
    T = P.T_switch
    n_steps = P.n_balls * P.n_cycles
    g, zero = np.array([0.0, -G]), np.zeros(2)
    off = np.array([0.0, -P.cup_d])
    catches = []
    S = dict(par_ab=par_ab, par_ba=par_ba, Tcyc=P.n_balls * T,
             t_end=n_steps * T - 0.08, catches=catches)
    for name, par_in, par_out, ready, sign in (
            ("A", par_ba, par_ab, rdyA, 1), ("B", par_ab, par_ba, rdyB, -1)):
        catch, throw = par_in.p1 + off, par_out.p0 + off
        after = throw + [sign * P.dx_after, P.dz_after]
        knots = [(-P.T_hold, catch, par_in.v1, g)]
        for k in range(n_steps):
            t = k * T
            tc = t + (P.t_catch_ab if name == "B" else P.T_ba)
            # A принимает из B, B принимает из A или с предыдущей высокой дуги.
            target = (k + (1 if name == "A" else 2)) % P.n_balls
            catches.append((tc, name, target))
            knots.extend([(t, throw, par_out.v0, g),
                          (t + P.T_ret1, after, zero, zero),
                          (tc - P.T_ret2, catch + ready, zero, zero),
                          (tc, catch, par_in.v1, g)])
        knots.append((n_steps * T, throw, par_out.v0, g))
        S[name + "_knots"] = knots
        S[name] = Path(knots, shape_hold=P.n_balls == 3)
    catches.sort()
    return S


def build_schedule(P: Params):
    """Возвращает словарь с траекториями схвата (опорной точки чашки) рук A и B, моментами событий и параболами.

    Ссылочное время: A бросает при t=0. Рука в узлах броска/ловли повторяет кинематику мяча в свободном полёте
    (скорость как у мяча, ускорение (0, -g)), поэтому сила контакта в эти моменты равна нулю: мяч «сходит» с чашки и
    «ложится» в неё без удара. Между броском и ловлей рука тормозится в «готовой» точке, ждёт и подходит к ловле.
    """
    par_ab, par_ba = two_parabolas(P)
    g = np.array([0.0, -G]); zero = np.zeros(2); off = np.array([0.0, -P.cup_d])   # центр мяча -> опорная точка чашки
    tA, cA, tB, cB = P.tA + off, P.cA + off, P.tB + off, P.cB + off
    def ready(par):
        if not P.ready_along_path: return np.array([0.0, P.dz_ready])   # точка ожидания: на продолжении назад по траектории мяча (за T_ret2 до ловли), чуть ниже неё
        tr = P.T_ret2
        return -par.v1 * tr + np.array([0.0, -0.5 * G * tr**2 - P.dz_below])
    rdyA, rdyB = ready(par_ba), ready(par_ab)
    if P.n_balls >= 2:
        return exchange_schedule(P, par_ab, par_ba, rdyA, rdyB)
    Tcyc = (2 * P.T_switch if P.T_switch is not None
            else P.T_ab + P.T_ba + 2 * P.T_hold)
    # события: A бросает в t = k*Tcyc; B ловит в k*Tcyc + T_ab; B бросает +T_hold; A ловит +T_ba; A бросает +T_hold
    A_knots, B_knots, catches = [], [], []
    # ---- рука A: фаза удержания перед первым броском (мяч уже в чашке)
    tw = P.T_hold
    A_knots += [(-tw, cA, par_ba.v1, g), (0.0, tA, par_ab.v0, g)]   # старт: «уже пойманный» мяч, как в установившемся режиме
    B_knots += [(0.0, cB + rdyB, zero, zero)]
    for k in range(P.n_cycles):
        t0 = k * Tcyc
        tcB = t0 + P.T_ab
        ttB = t0 + P.T_switch if P.T_switch is not None else tcB + P.T_hold
        tcA = ttB + P.T_ba
        ttA2 = t0 + Tcyc if P.T_switch is not None else tcA + P.T_hold
        catches.extend([(tcB, "B", 0), (tcA, "A", 0)])
        # B: подход к ловле → удержание → бросок → торможение → готовая точка
        B_knots += [(tcB - P.T_ret2, cB + rdyB, zero, zero), (tcB, cB, par_ab.v1, g), (ttB, tB, par_ba.v0, g),
                    (ttB + P.T_ret1, tB + np.array([-P.dx_after, P.dz_after]), zero, zero)]
        # A: после броска → торможение → ожидание → подход → ловля → удержание → бросок
        A_knots += [(t0 + P.T_ret1, tA + np.array([P.dx_after, P.dz_after]), zero, zero),
                    (tcA - P.T_ret2, cA + rdyA, zero, zero), (tcA, cA, par_ba.v1, g), (ttA2, tA, par_ab.v0, g)]
        if k < P.n_cycles - 1:
            B_knots += [(tcB + Tcyc - P.T_ret2, cB + rdyB, zero, zero)]
    A_knots += [(A_knots[-1][0] + P.T_ret1, tA + np.array([P.dx_after, P.dz_after]), zero, zero)]   # торможение после последнего броска
    # удаляем возможные узлы с неупорядоченным временем и дублями
    def clean(kn):
        out = [kn[0]]
        for k in kn[1:]:
            if k[0] > out[-1][0] + 1e-9: out.append(k)
        return out
    A_knots, B_knots = clean(A_knots), clean(B_knots)
    if P.refine_hold: A_knots, B_knots = refine_holds(A_knots), refine_holds(B_knots)
    return dict(A=Path(A_knots), B=Path(B_knots), par_ab=par_ab, par_ba=par_ba, Tcyc=Tcyc, catches=catches,
                t_end=(P.n_cycles * Tcyc - 0.08 if P.T_switch is not None
                       else max(A_knots[-1][0], B_knots[-1][0]) + 0.1),
                A_knots=A_knots, B_knots=B_knots)


if __name__ == "__main__":
    P = Params(); S = build_schedule(P)
    t = np.arange(-P.T_hold, S["t_end"], 1e-3)
    for n, base in (("A", (P.xA_base, P.z_sh)), ("B", (P.xB_base, P.zB_base))):
        p, v, a = S[n](t)
        q = np.unwrap(ik(p, P.l1, P.l2, base, P.elbow_up), axis=0)
        psi=np.degrees(q[:,0]+q[:,1]); print('  θ1+θ2 range',psi.min().round(1),psi.max().round(1))
        r = np.hypot(p[:, 0] - base[0], p[:, 1] - base[1])
        print(n, "r: %.3f..%.3f (рабочая зона %.2f)" % (r.min(), r.max(), P.l1 + P.l2), "max|a|=%.1f м/с² (%.1f g)" % (np.abs(a).max(), np.abs(a).max() / G),
              "max|v|=%.2f" % np.abs(v).max(), "θ2 [%.0f..%.0f]°" % tuple(np.degrees([q[:, 1].min(), q[:, 1].max()])),
              "θ1 [%.0f..%.0f]°" % tuple(np.degrees([q[:, 0].min(), q[:, 0].max()])), "z_min схвата=%.3f" % p[:, 1].min())
