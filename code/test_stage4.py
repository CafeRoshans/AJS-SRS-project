"""Проверки этапа 4: трёхмерные передачи, схема из трёх звеньев, идентификация длин звеньев."""
import unittest
import numpy as np
from simulate import simulate
import stage4 as st


class TestStage4(unittest.TestCase):
    def test_diagonal_transfer(self):
        s = st.summarize(simulate(st.make("diagonal", n_cycles=2)))
        self.assertTrue(s["complete"], s["transfers"])
        self.assertLess(s["max_dv"], 0.3)

    def test_three_links(self):
        s = st.summarize(simulate(st.make("r3", n_cycles=2)))
        self.assertTrue(s["complete"], s["transfers"])

    def test_wrong_lengths_fail_and_identification_recovers(self):
        kw = dict(y_throw=0.06, y_catch=-0.06, dh_A=st.TRUE_2R, dh_B=st.TRUE_2R, n_cycles=1)
        bad = st.summarize(simulate(st.make("diagonal", plan_dh_A=st.NOMINAL_2R, plan_dh_B=st.NOMINAL_2R, **kw)))
        self.assertFalse(bad["complete"])
        cal = simulate(st.make("diagonal", plan_dh_A=st.NOMINAL_2R, plan_dh_B=st.NOMINAL_2R, replan=False, **kw))
        est, _ = st.identify(cal, "A", st.NOMINAL_2R)
        np.testing.assert_allclose(est.lengths, [0.66, 0.54], atol=5e-3)

    def test_arm_points_match_hand(self):
        R = simulate(st.make("diagonal", n_cycles=1))
        for i in (500, 1500):
            np.testing.assert_allclose(st.arm_points(R, "A", i)[-1], R["handA"][i], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
