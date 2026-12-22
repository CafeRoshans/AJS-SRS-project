import unittest
import mujoco
import numpy as np
from juggle import build_model
from planner import build_schedule, eval_poly, support_path
from simulate import contact_forces, simulate
from stage3 import setup, score


class Stage3(unittest.TestCase):
    def test_switch_interval(self):
        p = setup(switch_interval=1.15, cycles=2)
        s = build_schedule(p)
        self.assertAlmostEqual(s["Tcyc"], 2.30)
        for name, flight, expected in (("A", p.T_ba, [1, 0, 1, 0]),
                                       ("B", p.T_ab, [0, 1, 0, 1])):
            catches = [(t, i) for t, hand, i in s["catches"] if hand == name]
            self.assertEqual([i for _, i in catches], expected)
            np.testing.assert_allclose([t for t, _ in catches], flight+1.15*np.arange(4))
        for value in (0, .65, float("nan")):
            with self.assertRaises(ValueError):
                setup(switch_interval=value)

    def test_collision_is_not_a_catch(self):
        p = setup()
        model, data = build_model(p, {})
        for suffix in ("", "2"):
            data.joint("bz"+suffix).qpos[0] = 1.5
        data.joint("bx2").qpos[0] = 1.9*p.r_ball
        mujoco.mj_forward(model, data)
        balls = {model.geom("ballgeom").id: 0, model.geom("ballgeom2").id: 1}
        forces, collision = contact_forces(model, data, balls, {})
        self.assertTrue(collision)
        self.assertFalse(forces.any())

    def test_exchange(self):
        r = simulate(setup())
        stats = score(r)
        self.assertTrue(stats["complete"])
        self.assertEqual(stats["caught"], 16)
        self.assertGreater(stats["gap"].min(), 0)
        self.assertIsNone(r["collision_time"])
        for name, targets in (("A", [2, 1]), ("B", [1, 2])):
            corrections = [e["ball"] for e in r["replans"]
                           if e["name"] == name and not e.get("skipped")]
            self.assertEqual(corrections, targets*4)
        self.assertFalse(score(dict(r, collision_time=.25))["complete"])
        # Последняя ловля без удержания не должна засчитываться.
        r["balls"][0]["fA"][-100:] = 0
        self.assertEqual(score(r)["caught"], 15)

    def test_moving_base(self):
        p = setup(cycles=1, motion_x=.05, motion_y=-.03, delay=.02)
        r = simulate(p)
        self.assertTrue(score(r)["complete"])
        expected = p.offset(r["t"])[0]+[p.xB_base, p.zB_base]
        np.testing.assert_allclose(r["baseB"], expected, atol=.0001)

    def test_flight_times(self):
        p = setup(high_flight=.65, flight=.42)
        s = build_schedule(p)
        self.assertEqual(s["par_ab"].T, .65)
        self.assertEqual(s["par_ba"].T, .42)
        self.assertAlmostEqual(p.T_switch, 1.1)
        self.assertEqual(p.n_balls, 2)
        self.assertEqual(p.n_balls, p.balls)
        self.assertEqual(p.T_switch, p.switch_interval)
        for args in (dict(balls=0), dict(balls=4), dict(balls=1.5),
                     dict(high_flight=.45), dict(high_flight=float("nan")),
                     dict(high_flight=.9), dict(balls=3, high_flight=.8)):
            with self.assertRaises(ValueError):
                setup(**args)

    def test_single_ball(self):
        r = simulate(setup(balls=1, high_flight=.65, cycles=2))
        stats = score(r)
        self.assertEqual(len(r["balls"]), 1)
        self.assertIsNone(stats["gap"])
        self.assertEqual(stats["caught"], 4)
        self.assertEqual([e["name"] for e in r["replans"]], ["B", "A"]*2)

    def test_three_balls(self):
        p = setup(balls=3, cycles=1)
        r = simulate(p)
        stats = score(r)
        self.assertTrue(stats["complete"])
        self.assertEqual(stats["caught"], 6)
        self.assertGreater(stats["gap"].min(), 0)
        for hand, expected in (("A", [2, 3, 1]), ("B", [3, 1, 2])):
            corrections = [e["ball"] for e in r["replans"]
                           if e["name"] == hand and not e.get("skipped")]
            self.assertEqual(corrections, expected)
        first = next(e for e in stats["events"] if e["ball"] == 3)
        self.assertIsNone(first["release_s"])
        self.assertIsNotNone(first["catch_s"])

    def test_hold_boundary_conditions(self):
        s = build_schedule(setup(balls=3))
        for arm in "AB":
            start, end = s[arm+"_knots"][:2]
            coeff = support_path(start, end)
            for knot in (start, end):
                state = eval_poly(coeff, knot[0]-start[0])
                np.testing.assert_allclose(state, knot[1:], atol=1e-9)
