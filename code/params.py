"""Параметры проекта «Адаптивная система жонглирования», этапы 1–4."""
from dataclasses import dataclass
import numpy as np

G = 9.81

@dataclass
class Params:
    # геометрия
    D: float = 1.7
    z_sh: float = 0.3
    l1: float = 0.6
    l2: float = 0.6
    elbow_up: bool = False
    # мяч
    r_ball: float = 0.03
    m_ball: float = 0.05
    # точки броска/ловли
    x_hand: float = 0.65
    z_throw: float = 0.8
    z_catch: float = 0.85
    # времена
    T_ab: float = 0.3
    T_ba: float = 0.7
    T_hold: float = 0.65
    T_ret1: float = 0.12
    T_ret2: float = 0.12
    dz_ready: float = 0.20
    dz_wind: float = 0.20
    # чашка
    cup_d: float | None = None
    # моделирование
    dt: float = 5e-4
    n_cycles: int = 4
    t_replan: float = 0.08
    replan: bool = True
    refine_hold: bool = True
    wrist: bool = True
    wrist_eps: float = 0.3
    wrist_max: float = 0.7
    wrist_smooth: float = 0.02
    wrist_roll: bool = False   # 3D: второй сустав запястья (крен), наклон чашки поперёк плоскости руки
    ready_along_path: bool = True
    dz_below: float = 0.08
    dx_after: float = 0.0
    dz_after: float = -0.10

    dx: float = 0.0
    dy: float = 0.0

    motion_x: float = 0.0
    motion_y: float = 0.0
    period: float = 3.0
    delay: float = 0.0
    noise: float = 0.0
    velocity_noise: float = 0.0
    seed: int = 42

    # --- 3D и обобщённая кинематика
    y_throw: float = 0.0
    y_catch: float = 0.0
    motion_z: float = 0.0
    use_3d: bool = False
    dh_A: list | None = None
    dh_B: list | None = None
    posture: float = 0.5            # изгиб лишних суставов (рад) для схем с числом звеньев больше двух
    plan_dh_A: list | None = None   # длины звеньев, которыми планировщик считает обратную кинематику (по умолчанию истинные)
    plan_dh_B: list | None = None

    # --- адаптация
    adaptive: bool = False
    adapt_gain: float = 0.5

    # этап 3
    T_switch: float | None = None
    n_balls: int = 1

    @property
    def balls(self): return self.n_balls

    @property
    def switch_interval(self): return self.T_switch

    @property
    def high_arrival(self): return self.t_catch_ab

    @property
    def t_catch_ab(self):
        return self.T_ab - self.T_switch if self.n_balls == 3 else self.T_ab

    def catch_step(self, tc, hand):
        offset = self.t_catch_ab if hand == "B" else self.T_ba
        return round((tc - offset) / self.T_switch)

    @property
    def moving(self):
        return bool(self.motion_x or self.motion_y or self.motion_z)

    def offset(self, t):
        w = 2 * np.pi / self.period
        phase = w * (np.asarray(t) + self.T_hold)
        if self.use_3d:
            amplitude = np.array([self.motion_x, self.motion_z, self.motion_y])
        else:
            amplitude = np.array([self.motion_x, self.motion_y])
        return (np.sin(phase)[..., None] * amplitude,
                w * np.cos(phase)[..., None] * amplitude)

    def __post_init__(self):
        if (not np.isfinite([self.motion_x, self.motion_y, self.motion_z, self.period,
                             self.delay, self.noise, self.velocity_noise]).all()
                or self.period <= 0 or min(self.delay, self.noise, self.velocity_noise, self.seed) < 0):
            raise ValueError("Проверьте период, задержку, шум и seed")
        if type(self.n_balls) is not int or self.n_balls not in (1, 2, 3):
            raise ValueError("Число мячей должно быть 1, 2 или 3")
        if self.n_balls > 1 and self.T_switch is None:
            raise ValueError("Для нескольких мячей нужен интервал переключения")
        if self.T_switch is not None:
            if not np.isfinite([self.T_switch, self.T_ab, self.T_ba]).all():
                raise ValueError("Нужны конечные времена бросков")
            if self.T_ab <= self.T_ba:
                raise ValueError("Время высокой дуги должно быть больше времени низкой")
            if self.n_balls == 3 and self.t_catch_ab <= self.T_ret1 + self.T_ret2 + 1e-9:
                raise ValueError("Для трёх мячей увеличьте high_flight")
            if min(self.T_ab, self.T_ba) <= self.T_ret1 + self.T_ret2:
                raise ValueError("Руке нужно время для возврата и подхода к ловле")
            if self.T_switch - max(self.t_catch_ab, self.T_ba) < .3 - 1e-9:
                raise ValueError("Увеличьте интервал переключения")
        if self.cup_d is None:
            self.cup_d = self.r_ball + 0.002
        if not np.isfinite([self.dx, self.dy, self.r_ball, self.m_ball]).all():
            raise ValueError("Нужны конечные параметры")
        if min(self.m_ball, self.r_ball, self.n_cycles) <= 0 or self.xB_base <= 2 * self.x_hand:
            raise ValueError("Проверьте массу, радиус, число циклов и расстояние")

    @property
    def zB_base(self): return self.z_sh + self.dy

    @property
    def xA_base(self): return 0.0

    @property
    def xB_base(self): return self.D + self.dx

    @property
    def tA(self):
        if self.use_3d:
            return np.array([self.xA_base + self.x_hand, self.y_throw, self.z_throw])
        return np.array([self.xA_base + self.x_hand, self.z_throw])

    @property
    def cA(self):
        if self.use_3d:
            return np.array([self.xA_base + self.x_hand, self.y_catch, self.z_catch])
        return np.array([self.xA_base + self.x_hand, self.z_catch])

    @property
    def tB(self):
        if self.use_3d:
            return np.array([self.xB_base - self.x_hand, self.y_throw, self.z_throw + self.dy])
        return np.array([self.xB_base - self.x_hand, self.z_throw + self.dy])

    @property
    def cB(self):
        if self.use_3d:
            return np.array([self.xB_base - self.x_hand, self.y_catch, self.z_catch + self.dy])
        return np.array([self.xB_base - self.x_hand, self.z_catch + self.dy])