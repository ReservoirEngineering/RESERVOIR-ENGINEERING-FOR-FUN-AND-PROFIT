"""Checks for the PVT codes. Run from the pvt-and-fluid-properties folder:

    python -m unittest discover -s tests -v
"""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
for p in (HERE, ROOT / 'utilities', ROOT / 'material-balance'):
    sys.path.insert(0, str(p))

import matplotlib  # noqa: E402
matplotlib.use('Agg')

import OGPVT  # noqa: E402
import bors  # noqa: E402
import hermite  # noqa: E402
import valko  # noqa: E402
import blackoil  # noqa: E402  (material-balance/blackoil.py)
from textinput import InputError, Param, read_parameters  # noqa: E402

spec = importlib.util.spec_from_file_location('zfactor', HERE / 'z-factor.py')
zfactor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zfactor)


class ZFactor(unittest.TestCase):
    def test_benchmarks(self):
        Tpc, Ppc = zfactor.mixture_pseudocriticals(0.65, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(zfactor.z_at(2000.0, 200.0, Tpc, Ppc), 0.8974, places=4)
        _, _, eps = zfactor.wichert_aziz_correction(400.0, 670.0, 0.20, 0.10)
        self.assertAlmostEqual(eps, 29.8, places=1)

    def test_same_z_as_material_balance(self):
        for gg, T, p in ((0.65, 200.0, 3000.0), (0.66, 155.0, 1500.0), (0.8, 250.0, 5000.0)):
            Tpc, Ppc = zfactor.sutton_pseudocriticals(gg)
            self.assertAlmostEqual(zfactor.z_at(p, T, Tpc, Ppc), blackoil.z_dak(p, T + 459.67, gg), places=6)


class OGPVTvsBlackOil(unittest.TestCase):
    """OGPVT.py (Chapter 12) and material-balance/blackoil.py must agree."""

    def test_table_12_1_properties(self):
        inp = OGPVT.read_input(HERE / 'OGPVT.inp')
        t, res = OGPVT.build_pvt_table(inp)
        fl = blackoil.BlackOil(inp['API'], inp['gamma_g'], inp['T'], res['Pb'], rsi=inp['Rsi'])
        for p in (500.0, 1500.0, res['Pb'], 2600.0, inp['Pi']):
            i = int(np.argmin(np.abs(t['P'] - p)))
            p = t['P'][i]
            self.assertAlmostEqual(t['Rs'][i], fl.rs(p), delta=1e-6 * fl.rsi)
            self.assertAlmostEqual(t['Bo'][i], fl.bo(p), places=6)
            self.assertAlmostEqual(t['z'][i], fl.z(p), places=6)
            self.assertAlmostEqual(t['Bg'][i] / fl.bg(p), 1.0, delta=1e-3)   # 14.7 psia, 60 F vs 0.00504
            self.assertAlmostEqual(t['mu_o'][i], fl.mu_o(p), places=4)
            self.assertAlmostEqual(t['mu_g'][i], fl.mu_g(p), places=6)

    def test_bubble_point_matches_bors(self):
        inp = OGPVT.read_input(HERE / 'OGPVT.inp')
        x = 0.0125 * inp['API'] - 0.00091 * inp['T']
        pb = OGPVT.standing_pb(inp['Rsi'], inp['gamma_g'], inp['API'], inp['T'])
        self.assertAlmostEqual(bors.rs_standing(pb, inp['gamma_g'], x), inp['Rsi'], places=6)


class Others(unittest.TestCase):
    def test_valko_example(self):
        self.assertAlmostEqual(valko.bubblepoint_pressure(38, 180, 0.7, 465), 2155.3, delta=0.1)

    def test_hermite_fit_is_close(self):
        P, M = hermite.load_mofp(HERE / 'mofp.dat')
        knots, pieces = hermite.build_three_piece_hermite(P, M)
        fit = hermite.eval_pieces(pieces, P)
        self.assertLess(np.nanmax(np.abs(fit - M)) / M.max(), 0.02)

    def test_blank_optional_value(self):
        f = tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False)
        f.write("a = 1\nb =        # left blank\n")
        f.close()
        d = read_parameters(f.name, {'a': Param('a'), 'b': Param('b', None)})
        self.assertEqual(d, {'a': 1.0, 'b': None})
        with self.assertRaisesRegex(InputError, "needs a value"):
            read_parameters(f.name, {'a': Param('a'), 'b': Param('b')})


if __name__ == '__main__':
    unittest.main()
