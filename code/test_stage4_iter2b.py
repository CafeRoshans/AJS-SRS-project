"""Тесты итерации 2b: произвольная DH-схема (3R) и онлайн-адаптация кинематики."""
import unittest
import numpy as np
from params import Params
from kinematics_dh import fk_dh, base_pose_2d, base_pose_3d
from adaptive_controller import OnlineKinematicsEstimator


class TestIter2b(unittest.TestCase):
    def test_estimator_convergence_lengths(self):
        dh_true = [(0.65, 0.0, 0.0, 0.0), (0.55, 0.0, 0.0, 0.0)]
        dh_nom = [(0.50, 0.0, 0.0, 0.0), (0.50, 0.0, 0.0, 0.0)]
        est = OnlineKinematicsEstimator(dh_nom, gain=0.8, use_2d=True)
        q = np.array([0.3, -0.5])
        base = (0.0, 0.3)
        bp = base_pose_2d(base)
        x_meas = fk_dh(q, dh_true, bp, use_2d=True)[:3, 3][[0, 2]]
        for _ in range(200):
            est.update(q, x_meas, base)
        err = np.linalg.norm(est.lengths - np.array([0.65, 0.55]))
        self.assertLess(err, 0.05, f"Оценка должна сходиться: err={err}")

    def test_3d_parabola_nonzero_y(self):
        P = Params(use_3d=True, y_throw=0.1, y_catch=-0.1)
        from parabola_3d import two_parabolas_3d
        p_ab, p_ba = two_parabolas_3d(P)
        self.assertAlmostEqual(p_ab.p0[1], 0.1, places=6)
        self.assertAlmostEqual(p_ab.p1[1], -0.1, places=6)


if __name__ == "__main__":
    unittest.main()