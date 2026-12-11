"""Basic regression and physical-assumption tests. Run with unittest discover."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from reservoir_toolkit.mbe.analysis import analyze, CaseError

R=Path(__file__).resolve().parents[1]

def load(name):return json.loads((R/'examples'/'mbe'/name).read_text())

class TestGas(unittest.TestCase):
    def test_gas_ogip(self):
        result=analyze(load('gas_volumetric.json'))
        self.assertAlmostEqual(result['summary']['ogip_bscf'],12,places=9)
        self.assertAlmostEqual(result['summary']['r_squared'],1,places=9)
        self.assertAlmostEqual(result['summary']['last_recovery_factor'],.25,places=9)
    def test_bad_z(self):
        case=load('gas_volumetric.json');case['observations'][1]['z_factor']=0
        with self.assertRaises(CaseError):analyze(case)
    def test_nonmonotonic_gp(self):
        case=load('gas_volumetric.json');case['observations'][2]['gp_mmscf']=100
        with self.assertRaises(CaseError):analyze(case)

class TestOil(unittest.TestCase):
    def test_oil_ooip(self):
        result=analyze(load('oil_simple.json'))
        self.assertAlmostEqual(result['summary']['ooip_mmstb'],10,places=6)
        self.assertAlmostEqual(result['summary']['max_abs_balance_residual_rb'],0,delta=1e-5)
    def test_wrong_bg_sign(self):
        case=load('oil_simple.json');case['observations'][1]['bg_rb_per_scf']=-.005
        with self.assertRaises(CaseError):analyze(case)
    def test_wrong_schema(self):
        case=load('oil_simple.json');case['schema_version']=99
        with self.assertRaises(CaseError):analyze(case)

if __name__=='__main__':unittest.main()
