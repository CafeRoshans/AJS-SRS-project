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
