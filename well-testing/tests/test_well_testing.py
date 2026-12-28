"""Checks for the well-testing codes. Run from the well-testing folder:

    python -m unittest discover -s tests -v
"""
import importlib.util
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'utilities'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')

import STEHFEST  # noqa: E402
from textinput import read_table  # noqa: E402

spec = importlib.util.spec_from_file_location('bourdet_example', HERE / 'bourdet-example.py')
bourdet_example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bourdet_example)


class Stehfest(unittest.TestCase):
    def test_chapter_13_checks(self):
        self.assertTrue(STEHFEST.validate(verbose=False))


class Bourdet(unittest.TestCase):
    def test_semilog_line_has_constant_derivative(self):
        t = np.logspace(-3, 2, 200)
        der = bourdet_example.bourdet_derivative(t, 20.0 * np.log(t) + 5.0, 0.2)
        np.testing.assert_allclose(der[1:], 20.0, rtol=1e-10)

    def test_example_data_reaches_radial_flow(self):
        tab = read_table(HERE / 'TP1.txt', ['Time_hr', 'Pwf_psi'])
        t, p = tab['Time_hr'], tab['Pwf_psi']
        m = t > 0
        der = bourdet_example.bourdet_derivative(t[m], 4500.0 - p[m], 0.2)
        late = der[np.isfinite(der)][-10:]
        self.assertLess(late.max() - late.min(), 0.5)            # flat: radial flow
        self.assertAlmostEqual(float(late.mean()), 45.4, delta=0.2)


class SyntheticTest(unittest.TestCase):
    def test_horner_recovers_k_and_skin(self):
        d = Path(tempfile.mkdtemp())
        (d / 'case.txt').write_text((HERE / 'ddbu_input.txt').read_text())
        out = subprocess.run([sys.executable, str(HERE / 'ddbu_generate.py'), str(d / 'case.txt')], cwd=d,
                             check=True, capture_output=True, text=True).stdout
        k = float(re.search(r'k=([\d.]+) md', out).group(1))
        s = float(re.search(r'S=([-\d.]+)', out).group(1))
        self.assertAlmostEqual(k / 74.2, 1.0, delta=0.01)
        self.assertAlmostEqual(s, 2.4, delta=0.1)


if __name__ == '__main__':
    unittest.main()
