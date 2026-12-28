"""Checks for utilities/. Run from this folder: python -m unittest discover -s tests -v"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import weights  # noqa: E402
from textinput import InputError, Param, read_parameters, read_table, write_table  # noqa: E402


class Weights(unittest.TestCase):
    def test_matches_brute_force_grid(self):
        names, m, sd, Sigma, lams = weights.read_inputs(HERE / "weights_input.txt")
        g = np.linspace(0, 1, 201)
        W = np.array([(a, b, 1 - a - b) for a in g for b in g if a + b <= 1 + 1e-12])
        for lam in lams:
            w = weights.mean_variance_weights(m, Sigma, lam)
            obj = W @ m - lam * np.einsum("ij,jk,ik->i", W, Sigma, W)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertGreaterEqual(w @ m - lam * w @ Sigma @ w, obj.max() - 1e-9)

    def test_rejects_impossible_correlations(self):
        d = Path(tempfile.mkdtemp())
        (d / "p.txt").write_text("project mean sd\nA 1 1\nB 1 1\nC 1 1\n")
        (d / "c.txt").write_text("project A B C\nA 1 0.9 -0.9\nB 0.9 1 0.9\nC -0.9 0.9 1\n")
        (d / "in.txt").write_text("projects = p.txt\ncorrelations = c.txt\n")
        with self.assertRaises(InputError):
            weights.read_inputs(d / "in.txt")


class TextInput(unittest.TestCase):
    def test_parameters_and_messages(self):
        d = Path(tempfile.mkdtemp())
        spec = {"a": Param("a value", min=0), "b": Param("optional", 2.0), "s": Param("text", "x", kind=str)}
        (d / "ok.txt").write_text("a = 1.5   # comment\nb =\n")
        self.assertEqual(read_parameters(d / "ok.txt", spec), {"a": 1.5, "b": 2.0, "s": "x"})
        (d / "typo.txt").write_text("A = 1\n")
        with self.assertRaisesRegex(InputError, "Did you mean 'a'"):
            read_parameters(d / "typo.txt", spec)
        (d / "neg.txt").write_text("a = -1\n")
        with self.assertRaisesRegex(InputError, "below the minimum"):
            read_parameters(d / "neg.txt", spec)

    def test_table_round_trip(self):
        d = Path(tempfile.mkdtemp())
        write_table(d / "t.txt", {"t_hr": [0.5, 1.0], "p_psia": [3000.0, 2950.5]})
        t = read_table(d / "t.txt", ["t_hr", "p_psia"])
        np.testing.assert_allclose(t["p_psia"], [3000.0, 2950.5])


if __name__ == "__main__":
    unittest.main()
