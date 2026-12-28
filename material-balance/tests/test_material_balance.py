"""Checks for the material-balance codes. Run from the material-balance folder:

    python -m unittest discover -s tests -v
"""
import contextlib
import io
import math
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

import blackoil  # noqa: E402
import forc  # noqa: E402
import gaspz  # noqa: E402
import matbal  # noqa: E402
import pot  # noqa: E402
from textinput import InputError, Param, read_parameters, read_table  # noqa: E402


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


class TextInput(unittest.TestCase):
    def write(self, text):
        f = tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False)
        f.write(text)
        f.close()
        return f.name

    def test_reads_values_comments_and_defaults(self):
        spec = {'a': Param('a'), 'b': Param('b', 2.0), 'name': Param('file', 'x.txt', kind=str)}
        d = read_parameters(self.write("# c\na = 1.5e3   # comment\n\nname = y.txt\n"), spec)
        self.assertEqual(d, {'a': 1500.0, 'b': 2.0, 'name': 'y.txt'})

    def test_misspelled_name_suggests_the_right_one(self):
        with self.assertRaisesRegex(InputError, "Did you mean 'phi'"):
            read_parameters(self.write("phii = 0.2\n"), {'phi': Param('porosity')})

    def test_missing_required_and_bad_number(self):
        with self.assertRaisesRegex(InputError, "missing 'phi'"):
            read_parameters(self.write("# nothing\n"), {'phi': Param('porosity')})
        with self.assertRaisesRegex(InputError, "must be a number"):
            read_parameters(self.write("phi = abc\n"), {'phi': Param('porosity')})
        with self.assertRaisesRegex(InputError, "above the maximum"):
            read_parameters(self.write("phi = 1.2\n"), {'phi': Param('porosity', max=1)})

    def test_table_with_commas_or_spaces(self):
        t = read_table(self.write("# x\nT_days, P_psia\n0, 3000\n10, 2990\n"), ['t_days', 'p_psia'])
        np.testing.assert_allclose(t['p_psia'], [3000, 2990])
        with self.assertRaisesRegex(InputError, "missing column 'qo_stbd'"):
            read_table(self.write("t_days q\n0 1\n"), ['qo_stbd'])


class BlackOil(unittest.TestCase):
    def test_dak_benchmarks(self):
        # same values as the earlier package's validated DAK implementation
        self.assertAlmostEqual(blackoil.z_dak(3000.0, 659.67, 0.65), 0.904807, places=6)
        self.assertAlmostEqual(blackoil.z_dak(3000.0, 614.67, 0.66), 0.861902, places=6)

    def test_bubble_point_consistency(self):
        pb = blackoil.standing_pb(561.0, 35.5, 0.66, 155.0)
        self.assertAlmostEqual(blackoil.standing_rs(pb, 35.5, 0.66, 155.0), 561.0, places=6)
        f = blackoil.BlackOil(35.5, 0.66, 155.0, 2422.394, rsi=561.0, co=1.5e-5)
        self.assertAlmostEqual(f.bo(2422.394), f.bob, places=10)
        self.assertLess(f.bo(3000.0), f.bob)          # oil shrinks as pressure rises above Pb
        self.assertAlmostEqual(f.bg(3000.0), 0.00504 * f.z(3000.0) * 614.67 / 3000.0, places=12)


class Forecast(unittest.TestCase):
    def setUp(self):
        self.res = forc.read_resdat(HERE / 'RESDAT.txt')
        self.pvt = forc.read_pvt(HERE / 'PVT.txt')

    def test_book_case(self):
        df, info = forc.forecast(self.res, self.pvt)
        self.assertAlmostEqual(info['N_STB'] / 1e6, 32.068, places=3)
        self.assertLess(info['max_resid_RB'], 1e-3)
        self.assertAlmostEqual(df['Np_STB'].iloc[-1] / 1e6, 9.593, places=2)
        self.assertTrue(np.all(np.diff(df['Np_STB']) >= 0))

    def test_rock_compressibility_adds_recovery_above_pb(self):
        base, _ = forc.forecast(self.res, self.pvt)
        res = dict(self.res, c_f=4e-6, c_w=3e-6)
        comp, info = forc.forecast(res, self.pvt)
        at_pb = lambda df: df.loc[np.isclose(df['P_psia'], res['P_b']), 'Np_STB'].iloc[0]
        self.assertGreater(at_pb(comp), 1.4 * at_pb(base))   # (co + ce)/co is about 1.49 here
        self.assertLess(info['max_resid_RB'], 1e-3)


class MatbalAnalysis(unittest.TestCase):
    """matbal.py must recover the N (and m) that matbal_synthetic.py used."""

    def generate(self, input_file, folder, noise_free):
        text = Path(input_file).read_text()
        if noise_free:
            text += "\nsigma_p = 0\nsigma_qo = 0\nsigma_qg = 0\nsigma_qw = 0\n"
            text = '\n'.join(l for l in text.splitlines()
                             if not l.split('=')[0].strip() in ('sigma_p', 'sigma_qo', 'sigma_qg', 'sigma_qw')
                             or l.strip().endswith('= 0'))
        inp = Path(folder) / 'in.txt'
        inp.write_text(text)
        subprocess.run([sys.executable, str(HERE / 'matbal_synthetic.py'), str(inp), str(folder)],
                       check=True, capture_output=True, cwd=HERE)

    def test_undersaturated_noise_free_is_exact(self):
        with tempfile.TemporaryDirectory() as d:
            self.generate(HERE / 'matbal_synthetic_input.txt', d, noise_free=True)
            res = quiet(matbal.main, d)
            self.assertAlmostEqual(res['N'] / 90e6, 1.0, delta=0.002)
            self.assertGreater(res['r2'], 0.9999)

    def test_undersaturated_example_with_noise(self):
        with tempfile.TemporaryDirectory() as d:
            for f in ('matbal_pvt.txt', 'matbal_pressure.txt', 'matbal_production.txt'):
                (Path(d) / f).write_text((HERE / f).read_text())
            res = quiet(matbal.main, d)
            self.assertAlmostEqual(res['N'] / 90e6, 1.0, delta=0.05)

    def test_gas_cap_with_known_m(self):
        with tempfile.TemporaryDirectory() as d:
            self.generate(HERE / 'examples/matbal_gascap/matbal_synthetic_input.txt', d, noise_free=True)
            pvt = Path(d) / 'matbal_pvt.txt'
            pvt.write_text(pvt.read_text().replace('m       = -999', 'm       = 0.5'))
            res = quiet(matbal.main, d)
            self.assertAlmostEqual(res['N'] / 90e6, 1.0, delta=0.005)

    def test_gas_cap_with_unknown_m_and_noise_is_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            for f in ('matbal_pvt.txt', 'matbal_pressure.txt', 'matbal_production.txt'):
                (Path(d) / f).write_text((HERE / 'examples/matbal_gascap' / f).read_text())
            res = quiet(matbal.main, d)
            self.assertTrue(math.isnan(res['N']))
            n_at = {mt: n for mt, n, _ in res['m_table']}
            self.assertAlmostEqual(n_at[0.5] / 90e6, 1.0, delta=0.03)


class GasPZ(unittest.TestCase):
    def test_example_recovers_g(self):
        h = read_table(HERE / 'gaspz_history.txt', ['p_psia', 'Gp_MMscf'])
        z = np.array([blackoil.z_dak(p, 659.67, 0.65) for p in h['p_psia']])
        a, b, r2 = gaspz.fit_pz(h['Gp_MMscf'], h['p_psia'] / z)
        self.assertAlmostEqual(-a / b / 60000.0, 1.0, delta=0.01)
        self.assertGreater(r2, 0.999)


class PotAquifer(unittest.TestCase):
    def test_influx_matches_hand_calculation(self):
        d = read_parameters(HERE / 'pot_input.txt', pot.SPEC)
        W = math.pi * (18000.0 ** 2 - 3600.0 ** 2) * 35.0 * 0.192 / 5.615
        self.assertAlmostEqual(pot.aquifer_pore_volume(d) / W, 1.0, places=12)
        self.assertAlmostEqual(pot.pot_influx(d, 2792.0), 7.4e-6 * W * 400.0, delta=1e-3)


if __name__ == '__main__':
    unittest.main()
