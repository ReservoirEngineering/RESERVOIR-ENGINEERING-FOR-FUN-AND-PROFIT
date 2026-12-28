"""Appraise-or-not decision tree: expected monetary value (EMV) and certainty equivalent (CE).

Run: python EMV.py [input file]      (default EMV_input.txt)

Two choices:
  Appraise     - pay for an appraisal, then develop; the outcome is good (p_good) or poor.
  No appraisal - develop now; the outcome is up (p_up) or down.
Risk neutral (risk_aversion = 0): EMV = sum of probability x payoff.
Risk averse: exponential utility U(x) = 1 - exp(-a x), with x in dollars, and
CE = -ln(1 - E[U]) / a, the sure amount worth the same as the gamble.
All money values are in millions of dollars.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    "p_good": Param("probability of a good appraisal result", min=0, max=1),
    "value_good": Param("development value after a good result, $MM (before appraisal cost)"),
    "value_poor": Param("development value after a poor result, $MM (before appraisal cost)"),
    "appraisal_cost": Param("appraisal cost, $MM", 0.0, min=0),
    "p_up": Param("probability of the up case without appraisal", min=0, max=1),
    "value_up": Param("value of the up case without appraisal, $MM"),
    "value_down": Param("value of the down case without appraisal, $MM"),
    "risk_aversion": Param("risk-aversion coefficient a, 1/$ (0 = risk neutral only)", 0.0, min=0),
}


def exp_utility(x, a):
    return 1.0 - math.exp(-a * x)


def certainty_equivalent(EU, a):
    if a == 0.0:
        return EU  # interpreted as EMV
    return -math.log(1.0 - EU) / a


def evaluate_tree(c, a=0.0):
    """EMV (a = 0) or CE (a > 0), $MM, of each choice for the inputs c."""
    payoff_high = c["value_good"] - c["appraisal_cost"]
    payoff_low = c["value_poor"] - c["appraisal_cost"]
    p_high, p_up = c["p_good"], c["p_up"]
    payoff_up, payoff_down = c["value_up"], c["value_down"]

    if a == 0.0:
        emv_appraise = p_high * payoff_high + (1.0 - p_high) * payoff_low
        emv_noapp = p_up * payoff_up + (1.0 - p_up) * payoff_down
        return {"Appraise_EMV": emv_appraise, "NoAppraisal_EMV": emv_noapp}

    EU_appraise = p_high * exp_utility(payoff_high * 1e6, a) \
        + (1.0 - p_high) * exp_utility(payoff_low * 1e6, a)
    CE_appraise = certainty_equivalent(EU_appraise, a) / 1e6

    EU_noapp = p_up * exp_utility(payoff_up * 1e6, a) \
        + (1.0 - p_up) * exp_utility(payoff_down * 1e6, a)
    CE_noapp = certainty_equivalent(EU_noapp, a) / 1e6

    return {"Appraise_CE": CE_appraise, "NoAppraisal_CE": CE_noapp}


def main(path="EMV_input.txt"):
    c = read_parameters(path, SPEC)
    emv = evaluate_tree(c, 0.0)
    print(f"Risk neutral EMV ($MM): appraise {emv['Appraise_EMV']:.2f}, "
          f"no appraisal {emv['NoAppraisal_EMV']:.2f}")
    best = max(emv, key=emv.get).split("_")[0]
    if c["risk_aversion"] > 0:
        ce = evaluate_tree(c, c["risk_aversion"])
        print(f"Risk averse CE ($MM, a = {c['risk_aversion']:g}/$): appraise {ce['Appraise_CE']:.2f}, "
              f"no appraisal {ce['NoAppraisal_CE']:.2f}")
        best = max(ce, key=ce.get).split("_")[0]
    print("Preferred choice:", "Appraise" if best == "Appraise" else "No appraisal")
    return c


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "EMV_input.txt")
    except InputError as exc:
        sys.exit(f"Input error: {exc}")
