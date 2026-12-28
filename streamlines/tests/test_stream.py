"""Checks for stream.py. Run from the streamlines folder:

    python -m unittest discover -s tests -v
"""
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'utilities'))

import stream  # noqa: E402
from textinput import InputError  # noqa: E402


def book():
    return stream.read_case(HERE / 'stream_input.txt')


class Physics(unittest.TestCase):
    def test_flux_around_a_well_equals_its_rate(self):
        """Integral of phi*h*v.n around a small circle = the well rate in ft3/day."""
        s = book()
        for w in s['wells']:
            th = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
            r = 0.5
            pts = np.c_[w['x'] + r * np.cos(th), w['y'] + r * np.sin(th)]
            v = stream.velocity(pts, s)
            flux = np.sum(v[:, 0] * np.cos(th) + v[:, 1] * np.sin(th)) * r * (2 * np.pi / len(th))
            flux *= s['thickness_ft'] * s['porosity']
            sign = 1 if w['type'] == 'I' else -1
            self.assertAlmostEqual(flux / (sign * w['rate'] * 5.615), 1.0, places=4)

    def test_no_flow_across_walls(self):
        s = book()
        pts = np.c_[np.linspace(10, 900, 50), np.zeros(50)]          # on the wall y = 0
        self.assertLess(np.max(np.abs(stream.velocity(pts, s)[:, 1])), 1e-9)
        pts = np.c_[np.zeros(50), np.linspace(10, 900, 50)]          # on the wall x = 0
        self.assertLess(np.max(np.abs(stream.velocity(pts, s)[:, 0])), 1e-9)

    def test_unbounded_breakthrough_matches_exact_doublet(self):
        """Equal-rate pair, no walls: t_bt = pi*phi*h*d^2/(3*q)."""
        s = dict(book(), boundary='none', particles_per_injector=72, target_percent=1.0)
        sim = stream.simulate(s)
        d = math.hypot(467 - 125, 467 - 125)
        exact = math.pi * 0.2 * 25 * d * d / (3 * 1000 * 5.615)
        self.assertAlmostEqual(sim['breakthrough_time'] / exact, 1.0, delta=5e-4)


class BookCase(unittest.TestCase):
    def test_example_13_0(self):
        sim = stream.simulate(book())
        self.assertEqual(sim['status'], 'capture_target_reached')
        self.assertAlmostEqual(sim['breakthrough_time'], 180.9106, places=3)
        self.assertAlmostEqual(float(sim['times'][-1]), 1589.3048, places=3)
        self.assertEqual(int((~sim['active']).sum()), 30)


class MultiWell(unittest.TestCase):
    def test_symmetric_pattern_splits_evenly(self):
        s = dict(book(), boundary='none', stop_mode='time', duration_days=1500.0, wells=[
            dict(name='I1', type='I', x=0.0, y=0.0, rate=1000.0),
            dict(name='P1', type='P', x=1000.0, y=0.0, rate=500.0),
            dict(name='P2', type='P', x=0.0, y=1000.0, rate=500.0)])
        sim = stream.simulate(s)
        by = sim['captured_by'][sim['captured_by'] >= 0]
        self.assertGreater(len(by), 4)
        self.assertEqual(int(np.sum(by == 0)), int(np.sum(by == 1)))


class Inputs(unittest.TestCase):
    def test_bad_well_type_is_reported(self):
        d = Path(tempfile.mkdtemp())
        (d / 'w.txt').write_text("name type x_ft y_ft rate_bpd\nI1 X 0 0 100\nP1 P 500 0 100\n")
        (d / 'in.txt').write_text("wells_file = w.txt\nthickness_ft = 10\nporosity = 0.2\n")
        with self.assertRaisesRegex(InputError, "type must be I"):
            stream.read_case(d / 'in.txt')


if __name__ == '__main__':
    unittest.main()
