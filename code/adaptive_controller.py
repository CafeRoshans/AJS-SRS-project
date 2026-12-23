"""Онлайн-адаптация параметров кинематики (длин звеньев DH) по наблюдаемому положению схвата."""
import numpy as np
from kinematics_dh import fk_dh, base_pose_2d, base_pose_3d


class OnlineKinematicsEstimator:
    """Рекурсивная оценка длин звеньев a_i в DH-параметрах по ошибке в рабочем пространстве."""
    def __init__(self, dh_nominal, gain=0.5, use_2d=False):
        self.dh_hat = [list(p) for p in dh_nominal]
        self.gain = float(gain)
        self.use_2d = use_2d
        self.history = []

    def update(self, q, x_meas, base):
        bp = base_pose_2d(base) if self.use_2d else base_pose_3d(base)
        T = fk_dh(q, self.dh_hat, bp, use_2d=self.use_2d)
        x_pred = T[[0, 2], 3] if self.use_2d else T[:3, 3]
        x_meas = np.asarray(x_meas, float)
        if self.use_2d and x_meas.size == 3:
            x_meas = x_meas[[0, 2]]
        err = x_meas - x_pred
        err_norm = float(np.linalg.norm(err))
        for i in range(len(self.dh_hat)):
            a_old = self.dh_hat[i][0]
            eps = 1e-5
            self.dh_hat[i][0] = a_old + eps
            Tp = fk_dh(q, self.dh_hat, bp, use_2d=self.use_2d)
            xp = Tp[[0, 2], 3] if self.use_2d else Tp[:3, 3]
            dx_da = (xp - x_pred) / eps
            self.dh_hat[i][0] = a_old
            denom = float(dx_da @ dx_da) + 1e-6
            step = self.gain * float(err @ dx_da) / denom
            self.dh_hat[i][0] = float(np.clip(a_old + step, 0.05, 2.0))
        self.history.append(err_norm)
        return self.dh_hat, err_norm

    @property
    def lengths(self):
        return np.array([p[0] for p in self.dh_hat])