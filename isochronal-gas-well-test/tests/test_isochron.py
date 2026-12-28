"""Checks for isochron.py. Run from the isochronal-gas-well-test folder:

    python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'utilities'))

import isochron  # noqa: E402
from textinput import InputError  # noqa: E402


def run(case_text, folder=None):
    folder = Path(folder or tempfile.mkdtemp())
    (folder / 'in.txt').write_text(case_text)
    (folder / 'isochron_rates.txt').write_text((HERE / 'isochron_rates.txt').read_text())
    case = isochron.read_case(folder / 'in.txt')
    if case['gas']['mode'] == 'measured_pvt':
        pvt = isochron.PVT.from_file(case['gas']['path'])
    else:
        pvt = isochron.PVT.constant_properties(case['reservoir'].initial_pressure_psia, **case['gas']['properties'])
    if case['test'] == 'true':
        case['stages'] = isochron.true_isochronal_stages(case['reservoir'], pvt, case['settings'], case['rates'],
                                                         case['flow_hr'], case['extended_rate'], case['extended_hr'],
                                                         case['stabilization'])
    sim = isochron.run_simulation(case['reservoir'], case['stages'], pvt, case['settings'])
    return sim, isochron.analyze_deliverability(sim)


def text_of(name):
    return (HERE / name).read_text().replace('../pvt-and-fluid-properties/muz.dat',
                                             str(HERE.parent / 'pvt-and-fluid-properties' / 'muz.dat'))


class Isochronal(unittest.TestCase):
    def test_modified_example_unchanged(self):
        sim, a = run(text_of('isochron_input.txt'))
        self.assertAlmostEqual(a['n'], 1.0175515, places=6)
        self.assertAlmostEqual(a['aof_mscfd'], 8123.264, places=2)

    def test_true_example_schedule(self):
        sim, a = run(text_of('trueisochron_input.txt'))
        flows = [ep['end_hr'] for ep in sim.endpoints if ep['role'] in ('isochronal', 'extended')]
        self.assertEqual([round(t, 6) for t in flows], [2.0, 10.4, 21.4, 33.4, 57.4])   # as the former trueisochronal.py
        self.assertAlmostEqual(a['n'], 0.99646, places=5)

    def test_constant_properties_give_n_of_one(self):
        """With constant z and viscosity, p^2 is proportional to pseudopressure, so for
        fully recovered shut-ins the deliverability exponent is exactly 1."""
        text = text_of('trueisochron_input.txt').replace('pvt_file = ' + str(HERE.parent / 'pvt-and-fluid-properties' / 'muz.dat'),
                                                         'assumed_z = 0.9\nassumed_mu = 0.015')
        text = text.replace('stabilization = 0.02', 'stabilization = 0.0005')
        sim, a = run(text)
        self.assertAlmostEqual(a['n'], 1.0, delta=2e-3)

    def test_missing_value_is_reported(self):
        text = text_of('isochron_input.txt').replace('shutin_hr     = 2', '')
        with self.assertRaisesRegex(InputError, 'needs shutin_hr'):
            run(text)


if __name__ == '__main__':
    unittest.main()
