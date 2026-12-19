"""Баллистические траектории мяча (плоскость x-z, g вдоль -z), заданные временем полёта.

Мяч — материальная точка без сопротивления воздуха. Парабола определяется точкой броска p0, точкой ловли p1 и
временем полёта T:   v_x = Δx / T,   v_z0 = (Δz + g T²/2) / T.
"""
from dataclasses import dataclass
import numpy as np

G = 9.81


@dataclass(frozen=True)
class Parabola:
    p0: tuple; p1: tuple; T: float; g: float = G

    @staticmethod
    def make(p0, p1, T, g=G):
        return Parabola(tuple(map(float, p0)), tuple(map(float, p1)), float(T), g)

    @property
    def vx(self):  return (self.p1[0] - self.p0[0]) / self.T
    @property
    def vz0(self): return ((self.p1[1] - self.p0[1]) + 0.5 * self.g * self.T**2) / self.T
    @property
    def v0(self):  return np.array([self.vx, self.vz0])                       # скорость броска
    @property
    def v1(self):  return np.array([self.vx, self.vz0 - self.g * self.T])     # скорость при ловле
    @property
    def t_apex(self): return self.vz0 / self.g                                   # от броска до вершины (может быть <0)
    @property
    def H(self):   return self.p0[1] + self.vz0**2 / (2 * self.g)                # высота вершины (если t_apex>0)

    def pos(self, t):
        t = np.asarray(t, float)
        return np.stack([self.p0[0] + self.vx * t, self.p0[1] + self.vz0 * t - 0.5 * self.g * t**2], axis=-1)

    def vel(self, t):
        t = np.asarray(t, float)
        return np.stack([self.vx + 0 * t, self.vz0 - self.g * t], axis=-1)

    def coeffs(self):
        """z(x) = a x² + b x + c."""
        a = -self.g / (2 * self.vx**2)
        b = (self.vz0 + self.g * self.p0[0] / self.vx) / self.vx
        c = self.p0[1] - a * self.p0[0]**2 - b * self.p0[0]
        return a, b, c


def two_parabolas(P):
    """Параболы A→B и B→A по параметрам Params (бросок из tA, ловля в cB; бросок из tB, ловля в cA)."""
    return Parabola.make(P.tA, P.cB, P.T_ab), Parabola.make(P.tB, P.cA, P.T_ba)


if __name__ == "__main__":
    from params import Params
    P = Params(); p1, p2 = two_parabolas(P)
    for n, p in (("A→B", p1), ("B→A", p2)):
        a, b, c = p.coeffs()
        print(f"{n}: T={p.T:.4f} c  v0={np.round(p.v0,3)}  v1={np.round(p.v1,3)}  вершина H={p.H:.3f} м  z(x)={a:.4f}x²+{b:.4f}x+{c:.4f}")
