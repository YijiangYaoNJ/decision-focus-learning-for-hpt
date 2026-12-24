"""Compare released decisions to pre-refactor anchors under the recorded lag."""

import json
import sys
import unittest
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hpt.evaluation.coordination import Window, bundle, context, replay_cycles, settings


class TestPublishedDispatch(unittest.TestCase):
    @torch.no_grad()
    def test_actions_and_physics(self):
        plant, fore = context()
        cases = json.loads(Path(__file__).with_name("cases.json").read_text())
        for name, c in cases.items():
            with self.subTest(name=name):
                method = name.split("_")[0]
                w = Window(c["key"], plant, "validation")
                prev = w.initial if c["old"] is None else np.array(c["old"])
                from unittest.mock import patch

                t = perf_counter()
                with patch(
                    "hpt.evaluation.coordination.perf_counter", side_effect=[t, t + 0.5]
                ):
                    val, u, _ = replay_cycles(
                        w,
                        fore,
                        bundle(method, 11),
                        method,
                        settings(),
                        prev,
                        [c["step"]],
                    )
                self.assertEqual(val[0][6], c["lag"])
                np.testing.assert_allclose(u[0], c["u"], rtol=0, atol=1e-7)
                np.testing.assert_allclose(val[0][:5], c["scores"], rtol=0, atol=1e-7)
