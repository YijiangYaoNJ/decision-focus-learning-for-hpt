"""Small regression cases for causal policy updates and tightened AC constraints."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hpt.control.baselines import OnlineFeedback, IncrementalGain, ChanceOPF


class AffineFeeder:
    m = SimpleNamespace(original_n=1)

    def evaluate(self, action, pv):
        x = action[0]
        return np.array([[x * x, 0.05 + x, 0.05 - x]])

    def jac(self, action, pv, start):
        out = np.zeros((3, 54))
        out[:, 0] = [2 * action[0], 1, -1]
        return out


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.old = np.zeros(54)
        self.past = np.zeros((11, 6))
        self.path = np.zeros((5, 6))
        self.frame = AffineFeeder()

    def test_opf_returns_tightened_lower_margin_and_signals_infeasibility(self):
        action = ChanceOPF({"band": np.array([0.07, 0.0])}).propose(
            self.frame, self.old, self.past, self.path
        )
        self.assertGreaterEqual(action[0], 0.02 - 1e-9)
        self.assertLess(action[0], 0.021)
        with self.assertRaises(ArithmeticError):
            ChanceOPF({"band": np.array([0.2, 0.2])}).propose(
                self.frame, self.old, self.past, self.path
            )

    def test_feedback_dual_carries_over_same_issued_command(self):
        ctrl = OnlineFeedback({})
        self.old[0] = 0.08
        first = ctrl.propose(self.frame, self.old, self.past, self.path)
        initial = ctrl.dual.copy()
        ctrl.propose(self.frame, self.old, self.past, self.path)
        self.assertLess(first[0], self.old[0])
        self.assertGreater(ctrl.dual[1], initial[1])

    def test_gain_uses_local_phase_and_all_three_controls(self):
        gains = np.tile([1.0, -2.0, 3.0], (18, 1))
        error = np.zeros(18)
        error[3] = 0.1
        with patch("hpt.control.baselines.local_error", return_value=error):
            a = IncrementalGain({"gain": gains}).propose(
                self.frame, self.old, self.past, self.path
            )
        np.testing.assert_allclose(a[9:12], [0.1, -0.2, 0.3])
        self.assertEqual(np.count_nonzero(a), 3)
