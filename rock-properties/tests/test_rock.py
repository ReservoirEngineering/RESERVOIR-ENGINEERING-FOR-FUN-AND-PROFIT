"""Checks for the rock-properties codes. Run from the rock-properties folder:

    python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'utilities'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')

import klink  # noqa: E402
import newmanhall  # noqa: E402
from textinput import read_table_all  # noqa: E402


class Compressibility(unittest.TestCase):
    def cf(self, name, phi):
        return newmanhall.calculate_compressibility(phi, newmanhall.correlations[name])

    def test_values_used_in_the_course(self):
        # Part 1, module 5 check: Hall 3.65e-6 and Newman sandstone 2.74e-6 at phi = 0.20
        self.assertAlmostEqual(self.cf('Hall (1953)', 0.2) * 1e6, 3.65, places=2)
        self.assertAlmostEqual(self.cf('Newman Sandstone', 0.2) * 1e6, 2.74, places=2)

    def test_newman_limestone_matches_published_explicit_form(self):
        # 0.8535 / (1 + 2.4766e6 phi)^0.92990
        for phi in (0.05, 0.15, 0.30):
            self.assertAlmostEqual(self.cf('Newman Limestone', phi) / (0.853531 / (1 + 2.47664e6 * phi) ** 0.92990), 1, places=3)


class Klinkenberg(unittest.TestCase):
    def test_example_data(self):
        names, cols = read_table_all(HERE / 'data' / 'klink.dat')
        self.assertEqual(names, ['X', 'A', 'B', 'C'])
        kL, bK, r2 = klink.klinkenberg_fit(cols['X'], cols['A'])
        self.assertAlmostEqual(kL, 1.6290e-20, delta=1e-24)
        self.assertGreater(r2, 0.999)

    def test_exact_line_is_recovered(self):
        x = np.linspace(1e-6, 9e-6, 6)
        kL, bK = 2.0e-19, 3.0e5
        fit = klink.klinkenberg_fit(x, kL * (1 + bK * x))
        self.assertAlmostEqual(fit[0] / kL, 1, places=10)
        self.assertAlmostEqual(fit[1] / bK, 1, places=8)


if __name__ == '__main__':
    unittest.main()
