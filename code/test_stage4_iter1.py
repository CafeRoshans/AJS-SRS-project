"""Тесты итерации 1: DH-кинематика и 3D-парабола совместимы с 2D, плюс 3D-тесты."""
import unittest
import numpy as np
from params import Params, G
from planner import fk, ik, build_schedule
from parabola import two_parabolas
from kinematics_dh import fk_dh, ik_dh, dh_from_2r, base_pose_2d, dh_from_3r_3d, base_pose_3d, dh_transform
from parabola_3d import Parabola3D, two_parabolas_3d


class TestDHCompat2D(unittest.TestCase):
    def test_fk_dh_matches_fk_2r(self):
        P = Params()
        dh = dh_from_2r(P.l1, P.l2)
        base_pose = base_pose_2d((P.xA_base, P.z_sh))
        q = np.array([0.3, -0.7])
        T = fk_dh(q, dh, base_pose, use_2d=True)
        p_dh = T[:3, 3]
        p_ref = fk(q, P.l1, P.l2, (P.xA_base, P.z_sh))
        np.testing.assert_allclose(p_dh[[0, 2]], p_ref, atol=1e-10)

    def test_ik_dh_roundtrip_2r(self):
        P = Params()
        dh = dh_from_2r(P.l1, P.l2)
        base_pose = base_pose_2d((P.xA_base, P.z_sh))
        q_true = np.array([0.4, -0.9])
        T_true = fk_dh(q_true, dh, base_pose, use_2d=True)
        q_sol = ik_dh(T_true, dh, base_pose, q0=np.zeros(2), use_2d=True)
        T_sol = fk_dh(q_sol, dh, base_pose, use_2d=True)
        np.testing.assert_allclose(T_sol[:3, 3], T_true[:3, 3], atol=1e-5)

    def test_dh_3r_ik(self):
        dh = dh_from_3r_3d(0.6, 0.6, 0.3)
        base_pose = base_pose_3d((0.0, 0.0, 0.3))
        q_true = np.array([0.2, -0.6, 0.4])
        T_true = fk_dh(q_true, dh, base_pose)
        q_sol = ik_dh(T_true, dh, base_pose, q0=np.zeros(3), max_iter=200)
        T_sol = fk_dh(q_sol, dh, base_pose)
        np.testing.assert_allclose(T_sol[:3, 3], T_true[:3, 3], atol=1e-4)


class TestDH3D(unittest.TestCase):
    def test_fk_dh_3d_y_nonzero(self):
        dh = dh_from_3r_3d(0.6, 0.6, 0.3)
        bp = base_pose_3d((0.0, 0.0, 0.3))
        q = np.array([0.2, -0.6, 0.4])
        T = fk_dh(q, dh, bp)
        p = T[:3, 3]
        self.assertGreater(abs(p[1]), 1e-3, "y должен быть ненулевым для 3D-схемы")

    def test_dh_transform_uses_d_alpha(self):
        T1 = dh_transform(0.5, 0.0, 0.0, 0.3)
        T2 = dh_transform(0.5, 0.2, 0.0, 0.3)
        self.assertFalse(np.allclose(T1, T2), "d должен влиять на результат")
        T3 = dh_transform(0.5, 0.0, np.pi/2, 0.3)
        self.assertFalse(np.allclose(T1, T3), "alpha должен влиять на результат")

    def test_ik_dh_raises_on_no_convergence(self):
        dh = dh_from_3r_3d(0.6, 0.6, 0.3)
        bp = base_pose_3d((0.0, 0.0, 0.3))
        # заведомо недостижимая цель
        T_bad = np.eye(4)
        T_bad[:3, 3] = [100.0, 100.0, 100.0]
        with self.assertRaises(RuntimeError):
            ik_dh(T_bad, dh, bp, q0=np.zeros(3), max_iter=10, check=True)


class TestParabola3DCompat(unittest.TestCase):
    def test_3d_reduces_to_2d_when_y_zero(self):
        P2 = Params()
        par_ab_2d, par_ba_2d = two_parabolas(P2)
        P3 = Params(use_3d=True)
        par_ab_3d, par_ba_3d = two_parabolas_3d(P3)
        np.testing.assert_allclose(par_ab_3d.v0[[0, 2]], par_ab_2d.v0, atol=1e-10)
        np.testing.assert_allclose(par_ab_3d.v1[[0, 2]], par_ab_2d.v1, atol=1e-10)
        t = np.linspace(0, par_ab_2d.T, 5)
        p3 = par_ab_3d.pos(t)
        p2 = par_ab_2d.pos(t)
        np.testing.assert_allclose(p3[:, [0, 2]], p2, atol=1e-10)
        np.testing.assert_allclose(p3[:, 1], 0.0, atol=1e-12)


class TestScheduleCompat(unittest.TestCase):
    def test_schedule_2d_unchanged(self):
        P = Params()
        S = build_schedule(P)
        p, v, a = S["A"](np.array([0.0, 0.1]))
        self.assertEqual(p.shape[1], 2)


if __name__ == "__main__":
    unittest.main()