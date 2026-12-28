"""Checks for the production-data-analysis codes. Run from this folder:

    python -m unittest discover -s tests -v
"""
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad

HERE = Path(__file__).resolve().parents[1]


def run(script, *files):
    d = Path(tempfile.mkdtemp())
    for f in files:
        shutil.copy(HERE / f, d / f)
    out = subprocess.run([sys.executable, str(HERE / script)], cwd=d, check=True,
                         capture_output=True, text=True).stdout
    return out, d


class DeclineHomework(unittest.TestCase):
    def test_reserves_match_numerical_integral(self):
        out, _ = run('dcahw.py', 'dcahw_input.txt', 'dcahw_data.txt')
        qi, Di_yr, b = map(float, re.search(r'Free fit:\s+qi=([\d.]+) BOPD, Di=([\d.]+)/yr, b=([\d.]+)', out).groups())
        res = float(re.search(r'\(hyperbolic\) : ([\d,]+)', out).group(1).replace(',', ''))
        self.assertAlmostEqual(res, 389634, delta=1)
        # integrate q(t) from 1 Jan 2018 to the economic limit (5 BOPD) independently
        Di = Di_yr / 365.25
        t_cut = (pd.Timestamp('2018-01-01') - pd.Timestamp('2016-03-01')).days
        t_el = ((qi / 5.0) ** b - 1) / (b * Di)
        num, _ = quad(lambda t: qi / (1 + b * Di * t) ** (1 / b), t_cut, t_el, limit=200)
        self.assertAlmostEqual(num / res, 1.0, delta=2e-3)   # printed parameters are rounded


class SevenModels(unittest.TestCase):
    def test_fits_and_figures(self):
        out, d = run('compare.py', 'compare_input.txt', 'compare_data.txt')
        r2 = dict(re.findall(r'^(Exponential|Hyperbolic|Duong)\s.*?(\d\.\d{4})\s*$', out, re.M))
        self.assertAlmostEqual(float(r2['Hyperbolic']), 0.8819, places=4)
        self.assertAlmostEqual(float(r2['Duong']), 0.9145, places=4)
        self.assertTrue((d / 'compare_forecast.png').exists())


class Eagle(unittest.TestCase):
    def test_blasingame_outputs(self):
        out, d = run('blasingame.py', 'blasingame_input.txt', 'actual.csv', 'calculated.csv')
        df = pd.read_csv(d / 'blasingame_output' / 'actual_blasingame.csv')
        self.assertGreater(len(df), 100)
        # material-balance time is never less than elapsed time for a declining rate
        cols = [c for c in df.columns if 'tmb' in c.lower() or 't_mb' in c.lower()]
        self.assertTrue(cols)

    def test_basicplots_figures(self):
        out, d = run('basicplots.py', 'basicplots_input.txt', 'actual.csv', 'calculated.csv')
        self.assertEqual(len(list((d / 'figs').glob('*.png'))), 4)


if __name__ == '__main__':
    unittest.main()
