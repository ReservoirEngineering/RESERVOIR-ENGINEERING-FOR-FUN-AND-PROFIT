"""Checks for the economics codes and their input files. Run from this folder:

    python -m unittest discover -s tests -v
"""
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


def run(script, *files, args=()):
    d = Path(tempfile.mkdtemp())
    for f in files:
        shutil.copy(HERE / f, d / f)
    out = subprocess.run([sys.executable, str(HERE / script), *args], cwd=d, check=True,
                         capture_output=True, text=True).stdout
    return out, d


def with_seed(src, seed, d):
    text = (HERE / src).read_text().splitlines()
    text = [f"seed = {seed}" if ln.split("=")[0].strip() == "seed" else ln for ln in text]
    p = d / src
    p.write_text("\n".join(text) + "\n")
    return p


class DecisionTrees(unittest.TestCase):
    def test_emv_and_certainty_equivalent(self):
        import EMV
        c = EMV.main(HERE / "EMV_input.txt")
        emv = EMV.evaluate_tree(c, 0.0)
        self.assertAlmostEqual(emv["Appraise_EMV"], 0.45 * 280 + 0.55 * 20)
        self.assertAlmostEqual(emv["NoAppraisal_EMV"], 0.5 * 220 - 0.5 * 30)
        a = c["risk_aversion"]
        ce = EMV.evaluate_tree(c, a)
        # independent CE: -ln(E[exp(-a x)])/a
        expect = -math.log(0.45 * math.exp(-a * 280e6) + 0.55 * math.exp(-a * 20e6)) / a / 1e6
        self.assertAlmostEqual(ce["Appraise_CE"], expect, places=9)
        self.assertLess(ce["Appraise_CE"], emv["Appraise_EMV"])   # risk aversion lowers value

    def test_bayes_reads_both_files(self):
        import BAYES
        r = BAYES.run_example(HERE / "BAYES_input.txt")            # prior 0.35
        self.assertAlmostEqual(r.value_without_test, 58.5)
        self.assertAlmostEqual(r.gross_value_with_test, 64.675)
        self.assertLess(r.net_value_of_testing, 0)
        r = BAYES.run_example(HERE / "BAYES_input_030.txt")        # prior 0.30, Part 7B module 6
        self.assertAlmostEqual(r.gross_evsi, 10.65)
        self.assertAlmostEqual(r.net_value_of_testing, 2.65)
        self.assertAlmostEqual(r.evpi, 35.0)


class MonteCarlo(unittest.TestCase):
    def test_emvlog_seeded_and_mean_check(self):
        import emvlog
        from textinput import read_parameters
        c = read_parameters(HERE / "emvlog_input.txt", emvlog.SPEC)
        npvs, r = emvlog.simulate_project(c)
        self.assertAlmostEqual(r["EMV"], 422.6, delta=0.05)     # value before the input-file change
        self.assertTrue(r["P90"] < r["P50"] < r["P10"])
        # analytic mean when price never falls below lifting cost (true here to <0.1%):
        # E[NPV] = -capex + 0.8/5 * E[price - lift] * E[reserves] * annuity
        sig_r = math.log(2.0) / 2.563
        e_res = 20 * math.exp(sig_r**2 / 2)
        e_price = 70 * math.exp(0.3**2 / 2)
        annuity = sum(1.1**-t for t in range(1, 6))
        mean = -350 + 0.16 * (e_price - 12) * e_res * annuity
        self.assertAlmostEqual(r["EMV"] / mean, 1.0, delta=0.01)

    def test_dice_converge(self):
        import DICE_CODE
        rng = np.random.default_rng(1)
        s = DICE_CODE.roll(200000, rng)
        freq = np.array([(s == k).mean() for k in DICE_CODE.SUMS])
        self.assertLess(np.abs(freq - DICE_CODE.EXACT).max(), 0.004)
        out, d = run("DICE_CODE.py", "DICE_CODE_input.txt")
        self.assertTrue((d / "DICE_CODE.png").exists())

    def test_correlated_rank_correlation(self):
        d = Path(tempfile.mkdtemp())
        import correlated
        for name in ("correlated_input.txt", "correlated_realistic_input.txt"):
            p = with_seed(name, 7, d)
            text = p.read_text().replace("plot_file", "#plot_file") + f"plot_file = {d / 'x.png'}\n"
            p.write_text(text)
            phi, so = correlated.main(p)
            from scipy.stats import spearmanr
            expect = 6 / math.pi * math.asin(0.6 / 2)       # Gaussian-copula Spearman
            self.assertAlmostEqual(spearmanr(phi, so)[0], expect, delta=0.02)
        self.assertAlmostEqual(phi.mean(), 0.21, delta=0.002)   # realistic marginals kept
        self.assertAlmostEqual(so.std(), 0.05, delta=0.002)

    def test_correlated_rejects_two_forms(self):
        import correlated
        from textinput import InputError
        d = Path(tempfile.mkdtemp())
        p = d / "bad.txt"
        p.write_text("rho = 0.5\nphi_s = 0.2\nphi_scale = 1\nphi_mean = 0.2\nphi_sd = 0.02\nSo_a = 2\nSo_b = 5\n")
        with self.assertRaises(InputError):
            correlated.main(p)

    def test_correlated_with_oip_unchanged(self):
        out, _ = run("correlated_with_oip.py", "correlated_with_oip_input.txt")
        self.assertIn("rho=0.6: Spearman(phi,So)=0.573  OIP P90=11.39 P50=16.47 P10=23.65", out)


class OptionAndEconomics(unittest.TestCase):
    def test_option_one_period_closed_form(self):
        import real_option_deferral as r
        res = r.real_option_defer(320.0, 300.0, 0.35, 0.05, T=2, dt=1.0)
        self.assertAlmostEqual(res["OptionValue"], 82.38892301730878, places=9)
        # one period: value = max(V0 - I, disc * (p*Cu + (1-p)*Cd))
        u = math.exp(0.35); d = 1 / u; p = (math.exp(0.05) - d) / (u - d)
        hold = math.exp(-0.05) * (p * max(320 * u - 300, 0) + (1 - p) * max(320 * d - 300, 0))
        self.assertAlmostEqual(r.real_option_defer(320.0, 300.0, 0.35, 0.05, T=1)["OptionValue"],
                               max(20.0, hold), places=9)

    def test_econexample_npv(self):
        out, d = run("econexample.py", "econexample_input.txt")
        self.assertIn("IRR:", out)
        npv10 = float(re.search(r"NPV at 10% discount rate: \$([-\d,]+)", out).group(1).replace(",", ""))
        npv0 = float(re.search(r"NPV at 0% discount rate: \$([-\d,]+)", out).group(1).replace(",", ""))
        total = float(re.search(r"Total Cumulative Cash Flow: \$([-\d,]+)", out).group(1).replace(",", ""))
        self.assertAlmostEqual(npv0, total, delta=1.0)        # undiscounted NPV = cumulative cash flow
        self.assertLess(npv10, npv0)
        for f in ("cashflow", "summary", "inputs"):
            self.assertTrue((d / f"economic_forecast_{f}.csv").exists())
        self.assertTrue((d / "economic_forecast_rate.png").exists())


class OilInPlace(unittest.TestCase):
    def test_text_input_matches_defaults(self):
        import OIPCALC
        c = OIPCALC.load_text_config(HERE / "OIPCALC_input.txt")
        ref = OIPCALC.default_config()
        for k in ("n_sim", "seed", "sampling", "unit_system", "thickness_basis", "correlations"):
            self.assertEqual(c[k], ref[k], k)
        for name, spec in ref["inputs"].items():
            self.assertEqual(tuple(c["inputs"][name]), tuple(float(x) if not isinstance(x, str) else x for x in spec))

    def test_mean_matches_independent_product(self):
        # independent inputs: E[OIP] = 7758 E[A] E[h] E[phi] E[So] E[1/Bo]
        e_h = (10 + 15 + 25) / 3
        a, m, b = 1.1, 1.2, 1.3
        e_inv_bo = 2 / (b - a) * ((b * math.log(b / m)) / (b - m) - (a * math.log(m / a)) / (m - a))
        mean = 7758 * 1000 * e_h * 0.21 * 0.75 * e_inv_bo / 1e6
        txt = subprocess.run([sys.executable, str(HERE / "OIPCALC.py"), "--n-sim", "4096", "--no-diagnostics",
                              "--no-plots", "--output-dir", tempfile.mkdtemp() + "/o"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
        got = float(re.search(r"Mean\s+([\d.]+)", txt).group(1))
        self.assertAlmostEqual(got / mean, 1.0, delta=0.005)

    def test_unknown_distribution_name(self):
        import OIPCALC
        from textinput import InputError
        d = Path(tempfile.mkdtemp())
        (d / "t.txt").write_text("name kind parameters\nArea uniform 1 2\n")
        with self.assertRaises(InputError):
            OIPCALC.read_distribution_table(d / "t.txt")


class PortfolioWeights(unittest.TestCase):
    def test_matches_brute_force_grid(self):
        import weights
        names, m, sd, Sigma, lams = weights.read_inputs(HERE / "weights_input.txt")
        g = np.linspace(0, 1, 201)
        W = np.array([(a, b, 1 - a - b) for a in g for b in g if a + b <= 1 + 1e-12])
        for lam in lams:
            w = weights.mean_variance_weights(m, Sigma, lam)
            obj = W @ m - lam * np.einsum("ij,jk,ik->i", W, Sigma, W)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertGreaterEqual(w @ m - lam * w @ Sigma @ w, obj.max() - 1e-9)

    def test_rejects_impossible_correlations(self):
        import weights
        from textinput import InputError
        d = Path(tempfile.mkdtemp())
        (d / "p.txt").write_text("project mean sd\nA 1 1\nB 1 1\nC 1 1\n")
        (d / "c.txt").write_text("project A B C\nA 1 0.9 -0.9\nB 0.9 1 0.9\nC -0.9 0.9 1\n")
        (d / "in.txt").write_text("projects = p.txt\ncorrelations = c.txt\n")
        with self.assertRaises(InputError):
            weights.read_inputs(d / "in.txt")


if __name__ == "__main__":
    unittest.main()
