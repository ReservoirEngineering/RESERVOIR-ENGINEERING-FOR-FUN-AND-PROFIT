"""Regression and physical diagnostics for the generalized forward MBE."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reservoir_toolkit.mbe.analysis import CaseError, analyze
from reservoir_toolkit.mbe.pvt import bg_from_z, z_dak

ROOT = Path(__file__).resolve().parents[1]


def load_case():
    return json.loads((ROOT / "examples" / "mbe" / "oil_forward.json").read_text())


class TestPvt(unittest.TestCase):
    def test_bg_is_rb_per_scf(self):
        # The legacy coefficient gives ft3/scf; the validated coefficient is
        # its RB conversion and therefore 5.615 times smaller.
        z, t, p = 0.9, 615.0, 2000.0
        self.assertAlmostEqual(bg_from_z(z, p, t), 0.00504 * z * t / p, places=12)
        self.assertAlmostEqual((0.0282793 * z * t / p) / bg_from_z(z, p, t), 5.611,
                               delta=0.02)

    def test_dak_benchmark_is_positive_and_repeatable(self):
        self.assertAlmostEqual(z_dak(3000.0, 659.67, 0.65), 0.904807, places=6)
        self.assertAlmostEqual(z_dak(3000.0, 614.67, 0.66), 0.861902, places=6)
        self.assertEqual(z_dak(3000.0, 659.67, 0.65), z_dak(3000.0, 659.67, 0.65))


class TestForward(unittest.TestCase):
    def test_reference_forecast_conserves(self):
        result = analyze(load_case())
        self.assertAlmostEqual(result["summary"]["computed_bubble_point_psia"], 2422.613493464011, places=8)
        self.assertAlmostEqual(result["summary"]["ooip_mmstb"], 32.0680628498, places=8)
        self.assertAlmostEqual(result["rows"][-1]["np_stb"], 9069799.6803, delta=0.1)
        self.assertAlmostEqual(result["rows"][-1]["gp_scf"], 14247758723.0, delta=1.0)
        self.assertLess(result["summary"]["max_abs_conservation_residual_rb"], 1.0e-5)
        self.assertTrue(all(r["free_gas_inventory_scf"] >= -1.0e-7 for r in result["rows"]))
        self.assertTrue(all(result["rows"][i + 1]["np_stb"] >= result["rows"][i]["np_stb"] for i in range(len(result["rows"]) - 1)))

    def test_step_size_convergence(self):
        results = []
        for step in (100.0, 50.0, 25.0):
            case = load_case()
            case["forecast"]["pressure_step_psi"] = step
            results.append(analyze(case)["rows"][-1]["np_stb"])
        self.assertLess(abs(results[1] - results[2]) / results[2], 0.01)
        self.assertLess(abs(results[0] - results[1]) / results[1], 0.02)

    def test_second_case_needs_no_source_edit(self):
        case = load_case()
        case["case_name"] = "Second oil case"
        case["initial"].update({"initial_pressure_psia": 4000.0, "rsi_scf_per_stb": 650.0,
                                 "api": 28.0, "gas_specific_gravity": 0.75})
        case["initial"].pop("bubble_point_psia")
        case["forecast"].update({"minimum_pressure_psia": 500.0, "pressure_step_psi": 100.0})
        result = analyze(case)
        self.assertGreater(result["summary"]["ooip_stb"], 0.0)
        self.assertGreater(result["rows"][-1]["gp_scf"], 0.0)

    def test_inconsistent_bubble_point_is_rejected(self):
        case = load_case()
        case["initial"]["bubble_point_psia"] = 1800.0
        with self.assertRaises(CaseError):
            analyze(case)

    def test_unphysical_pressure_range_is_rejected(self):
        case = load_case()
        case["forecast"]["minimum_pressure_psia"] = 2500.0
        with self.assertRaises(CaseError):
            analyze(case)


if __name__ == "__main__":
    unittest.main()
