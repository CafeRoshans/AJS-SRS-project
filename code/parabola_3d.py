"""Баллистические траектории мяча в 3D, заданные временем полёта."""
from dataclasses import dataclass
import numpy as np

G = 9.81


@dataclass(frozen=True)
class Parabola3D:
    p0: tuple  # (x, y, z)
    p1: tuple
    T: float
    g_vec: tuple = (0.0, 0.0, -G)

    @staticmethod
    def make(p0, p1, T, g_vec=(0.0, 0.0, -G)):
        return Parabola3D(
            tuple(map(float, p0)),
            tuple(map(float, p1)),
            float(T),
            tuple(map(float, g_vec)),
        )

    @property
    def v0(self):
        p0 = np.array(self.p0)
        p1 = np.array(self.p1)
        g_vec = np.array(self.g_vec)
        return (p1 - p0) / self.T - 0.5 * g_vec * self.T

    @property
    def v1(self):
        return self.v0 + np.array(self.g_vec) * self.T

    @property
    def t_apex(self):
        g = -self.g_vec[2]
        return self.v0[2] / g if g > 0 else 0.0

    @property
    def apex_pos(self):
        return self.pos(self.t_apex)

    def pos(self, t):
        t = np.asarray(t, float)
        p0 = np.array(self.p0)
        v0 = self.v0
        g_vec = np.array(self.g_vec)
        return p0 + v0[None, :] * t[..., None] + 0.5 * g_vec[None, :] * (t[..., None] ** 2)

    def vel(self, t):
        t = np.asarray(t, float)
        v0 = self.v0
        g_vec = np.array(self.g_vec)
        return v0[None, :] + g_vec[None, :] * t[..., None]


def two_parabolas_3d(P):
    """Параболы A→B и B→A в 3D (использует P.tA, P.cB, P.tB, P.cA)."""
    return (
        Parabola3D.make(P.tA, P.cB, P.T_ab),
        Parabola3D.make(P.tB, P.cA, P.T_ba),
    )