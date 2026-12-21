import unittest
import numpy as np
from stage2 import setup, measure
from parabola import two_parabolas
from juggle import build_model


class Stage2(unittest.TestCase):
    def test_targets(self):
        for dx in (-.1, 0, .1):
            for dy in (-.1, 0, .1):
                p = setup(dx, dy)
                ab, ba = two_parabolas(p)
                np.testing.assert_allclose(ab.pos(ab.T), [1.05+dx, .85+dy])
                np.testing.assert_allclose(ba.p0, [1.05+dx, .8+dy])
                np.testing.assert_allclose(ba.pos(ba.T), [.65, .85])
                self.assertLess(ab.v1[1], 0)
                self.assertLess(ba.v1[1], 0)

    def test_geometry(self):
        p = setup(.1, -.1, .04, .08)
        m, _ = build_model(p, {})
        np.testing.assert_allclose(m.body("link1B").pos, [1.8, 0, .2])
        self.assertAlmostEqual(p.cup_d, .042)
        self.assertAlmostEqual(m.body("ball").mass.item(), .08)
        self.assertAlmostEqual(m.geom("ballgeom").size[0], .04)

    def test_exchange(self):
        self.assertEqual(measure((.1, .1, .03, .05, 2))["caught"], 4)

    def test_calibration(self):
        self.assertEqual(setup(-.1, -.1, .02, .05).T_ab, .43)
        self.assertEqual(setup(-.1, -.1, .02, .03).T_ab, .40)
        self.assertEqual(setup(-.1, -.1, .02, .05, flight=.4).T_ab, .4)
        self.assertEqual(measure((-.1, -.1, .02, .05, 4))["caught"], 8)

    def test_sensor(self):
        from simulate import predict, G
        s = (0., 1., 2., 3.)
        rng = np.random.default_rng(5)
        np.testing.assert_allclose(predict(s, .02, setup(), rng),
                                   [.04, 1.06-.5*G*.02**2, 2., 3.-G*.02])
        noisy = setup(noise=.001, velocity_noise=.01)
        a = predict(s, 0., noisy, rng)
        np.testing.assert_allclose(a, predict(s, 0., noisy, np.random.default_rng(5)))
        self.assertFalse(np.allclose(s, a))

    def test_motion(self):
        from simulate import simulate
        from validate import transfers
        p = setup(cycles=2, motion_x=.05, motion_y=-.03, delay=.02)
        r = simulate(p)
        expected = p.offset(r["t"])[0]+[p.xB_base, p.zB_base]
        np.testing.assert_allclose(r["baseB"], expected, atol=.0001)
        events = list(transfers(r))
        self.assertEqual(len(events), 4)
        self.assertTrue(all(e["contact_ms"] > 0 for e in events))
        self.assertEqual(len(r["replans"]), 4)
