"""Checks for the waterflooding codes. Run from the waterflooding folder:

    python -m unittest discover -s tests -v
"""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'utilities'))

import dykstra  # noqa: E402
from textinput import read_table  # noqa: E402


def exact_welge(Swi, Sor, no, nw, muo, muw):
    def fw(S):
        se = (S - Swi) / (1 - Swi - Sor)
        lw, lo = se ** nw / muw, (1 - se) ** no / muo
        return lw / (lw + lo)
    dfw = lambda S, d=1e-7: (fw(S + d) - fw(S - d)) / (2 * d)
    swf = brentq(lambda S: fw(S) / (S - Swi) - dfw(S), Swi + 1e-4, 1 - Sor - 1e-4)
    return swf, (swf - Swi) / fw(swf)


def run_waterflood(text):
    d = Path(tempfile.mkdtemp())
    (d / 'case.in').write_text(text)
    subprocess.run([sys.executable, str(HERE / 'waterflood.py'), str(d / 'case.in')], cwd=d,
                   check=True, capture_output=True)
    out = (d / 'waterflood.out').read_text()
    num = lambda label: float(re.search(re.escape(label) + r'\s*=\s*([-\d.]+)', out).group(1))
    return num('Saturation at tangent point, S_w,f:'), num('Dimensionless PV injected at BT:'), out


class Waterflood(unittest.TestCase):
    def test_book_case_matches_exact_tangent(self):
        swf, pv, _ = run_waterflood((HERE / 'waterflood.in').read_text())
        ex_swf, ex_pv = exact_welge(0.2, 0.2, 1.5, 1.5, 2.01, 1.0)
        self.assertAlmostEqual(swf, ex_swf, places=3)
        self.assertAlmostEqual(pv, ex_pv, places=3)

    def test_other_mobility_ratio(self):
        text = (HERE / 'waterflood.in').read_text().replace('mu_o = 2.01', 'mu_o = 10.0').replace('nw   = 1.5', 'nw   = 2.5')
        swf, pv, _ = run_waterflood(text)
        ex_swf, ex_pv = exact_welge(0.2, 0.2, 1.5, 2.5, 10.0, 1.0)
        self.assertAlmostEqual(swf, ex_swf, places=3)
        self.assertAlmostEqual(pv, ex_pv, places=3)


class DykstraParsons(unittest.TestCase):
    def test_core_data(self):
        d = dykstra.dykstra_parsons(read_table(HERE / 'PERMS.txt', ['k_md'])['k_md'])
        self.assertEqual(len(d['k']), 284)
        self.assertAlmostEqual(d['V'], 0.407, places=3)          # same as course Part 5B, Lab 6
        self.assertAlmostEqual(d['V_fit'], 0.502, places=3)
        self.assertAlmostEqual(d['lorenz'], 0.330, places=3)

    def test_uniform_layers_have_no_variation(self):
        d = dykstra.dykstra_parsons(np.full(50, 7.0))
        self.assertAlmostEqual(d['V'], 0.0)
        self.assertAlmostEqual(d['lorenz'], 0.0, places=12)


if __name__ == '__main__':
    unittest.main()
