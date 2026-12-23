"""Параметры проекта «Адаптивная система жонглирования», этапы 1–3 (плоскость x-z)."""
from dataclasses import dataclass
import numpy as np

G = 9.81

@dataclass
class Params:
    # геометрия
    D: float = 1.7            # расстояние между основаниями манипуляторов, м
    z_sh: float = 0.3        # высота плеч (оснований), м
    l1: float = 0.6          # длины звеньев, м
    l2: float = 0.6
    elbow_up: bool = False    # конфигурация: локоть ниже линии плечо–схват (даёт почти постоянный наклон чашки при удержании)
    # мяч
    r_ball: float = 0.03
    m_ball: float = 0.05
    # точки броска/ловли (центр мяча), заданные относительно основания «своего» манипулятора
    x_hand: float = 0.65      # на сколько точка броска/ловли смещена от основания в сторону партнёра, м
    z_throw: float = 0.8     # высота центра мяча при броске, м
    z_catch: float = 0.85     # высота центра мяча при ловле, м
    # времена
    T_ab: float = 0.3        # время полёта A→B, с
    T_ba: float = 0.7        # время полёта B→A, с
    T_hold: float = 0.65      # время удержания мяча в чашке между ловлей и броском, с
    T_ret1: float = 0.12      # время торможения руки после броска до «готовой» точки
    T_ret2: float = 0.12      # время подхода из «готовой» точки к ловле
    dz_ready: float = 0.20    # «готовая» точка выше точки ловли на, м
    dz_wind: float = 0.20     # старт разгона перед первым броском: ниже точки броска на, м
    # чашка (захват)
    cup_d: float | None = None      # расстояние от центра мяча до опорной точки руки вдоль нормали чашки, м
    # моделирование
    dt: float = 5e-4
    n_cycles: int = 4
    t_replan: float = 0.08   # за сколько секунд до ловли пересчитывается траектория ловящей руки по наблюдаемому мячу
    replan: bool = True
    refine_hold: bool = True   # подбор промежуточного узла фазы удержания, чтобы мяч не отрывался от чашки
    wrist: bool = True      # третий сустав (запястье), удерживающий чашку нормалью вдоль силы на мяч
    wrist_eps: float = 0.3   # регуляризация (в долях g) направления нормали в фазах свободного падения
    wrist_max: float = 0.7   # максимальный наклон чашки, рад
    wrist_smooth: float = 0.02  # сглаживание заданного угла запястья, с
    ready_along_path: bool = True   # True: рука ждёт ловли на продолжении траектории мяча (для настильных бросков)
    dz_below: float = 0.08   # на сколько ниже траектории мяча ждёт рука перед ловлей, м
    dx_after: float = 0.0    # смещение схвата после броска (по ходу полёта), м
    dz_after: float = -0.10   # смещение схвата после броска вверх (+)/вниз (−), м

    dx: float = 0.0  # смещение B вправо, м
    dy: float = 0.0  # смещение B вверх, м (ось z в MuJoCo)

    motion_x: float = 0.0
    motion_y: float = 0.0
    period: float = 3.0
    delay: float = 0.0
    noise: float = 0.0
    velocity_noise: float = 0.0
    seed: int = 42

    # --- 3D и обобщённая кинематика (итерация 1)
    y_throw: float = 0.0
    y_catch: float = 0.0
    motion_z: float = 0.0
    use_3d: bool = False
    dh_A: list | None = None
    dh_B: list | None = None
    adaptive: bool = False      # включить онлайн-оценку кинематики
    adapt_gain: float = 0.5     # скорость адаптации

    # этап 3
    T_switch: float | None = None  # интервал между тактами, с
    n_balls: int = 1               # количество мячей

    # --- совместимость с предыдущими запусками этапа 3
    @property
    def balls(self): return self.n_balls

    @property
    def switch_interval(self): return self.T_switch

    @property
    def high_arrival(self): return self.t_catch_ab

    # --- расписание этапа 3
    @property
    def t_catch_ab(self):
        """Время ловли A→B от начала текущего обмена."""
        return self.T_ab - self.T_switch if self.n_balls == 3 else self.T_ab

    def catch_step(self, tc, hand):
        """Номер такта ловли с нуля в расписании этапа 3."""
        offset = self.t_catch_ab if hand == "B" else self.T_ba
        return round((tc - offset)/self.T_switch)

    @property
    def moving(self):
        return bool(self.motion_x or self.motion_y)

    def offset(self, t):
        """Заданное движение B от стартового положения и скорость в плоскости XZ."""
        w = 2*np.pi/self.period
        phase = w*(np.asarray(t)+self.T_hold)
        if self.use_3d:
            amplitude = np.array([self.motion_x, self.motion_z, self.motion_y])
        else:
            amplitude = np.array([self.motion_x, self.motion_y])
        return (np.sin(phase)[..., None]*amplitude,
                w*np.cos(phase)[..., None]*amplitude)

    def __post_init__(self):
        if (not np.isfinite([self.motion_x, self.motion_y, self.period, self.delay,
                             self.noise, self.velocity_noise]).all()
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
                raise ValueError("Для трёх мячей увеличьте --high_flight до значения больше "
                                 f"{self.T_switch+self.T_ret1+self.T_ret2:g} с")
            if min(self.T_ab, self.T_ba) <= self.T_ret1 + self.T_ret2:
                raise ValueError("Руке нужно время для возврата и подхода к ловле")
            if self.T_switch - max(self.t_catch_ab, self.T_ba) < .3 - 1e-9:
                raise ValueError("Увеличьте интервал переключения, на удержание нужно хотя бы 0.3 с")
        if self.cup_d is None:
            self.cup_d = self.r_ball + 0.002
        if not np.isfinite([self.dx, self.dy, self.r_ball, self.m_ball]).all():
            raise ValueError("Нужны конечные параметры")
        if min(self.m_ball, self.r_ball, self.n_cycles) <= 0 or self.xB_base <= 2*self.x_hand:
            raise ValueError("Проверьте массу, радиус, число циклов и расстояние между руками")

    @property
    def zB_base(self): return self.z_sh + self.dy

    # --- производные точки (центры мяча), x вдоль линии A→B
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

