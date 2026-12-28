"""Bayesian economics for a two-state reservoir development decision.

Run: python BAYES.py [input file]      (default BAYES_input.txt)

The reservoir is either "high" (probability_high) or not. A test (seismic, a well
test, an appraisal well) reads positive with probability sensitivity when the
reservoir is high and false_positive_rate when it is not. Bayes' rule updates
P(high) after each test result; the script compares developing without the test,
with the test (gross and net of its cost) and with perfect information.
Money values are in $MM.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utilities"))
from textinput import InputError, Param, read_parameters  # noqa: E402

SPEC = {
    "probability_high": Param("prior probability the reservoir is high", min=0, max=1),
    "sensitivity": Param("P(positive test | high)", min=0, max=1),
    "false_positive_rate": Param("P(positive test | not high)", min=0, max=1),
    "value_high": Param("value of developing a high reservoir, $MM"),
    "value_other": Param("value of developing otherwise, $MM"),
    "test_cost": Param("cost of the test, $MM", 0.0, min=0),
}


@dataclass(frozen=True)
class BayesianUpdate:
    probability_positive: float
    probability_high_given_positive: Optional[float]
    probability_high_given_negative: Optional[float]


@dataclass(frozen=True)
class OutcomeDecision:
    outcome: str
    probability: float
    probability_high: Optional[float]
    expected_value_if_developed: Optional[float]
    decision: str
    contribution_to_gross_value: float


@dataclass(frozen=True)
class DecisionAnalysis:
    expected_value_if_developed_without_test: float
    value_without_test: float
    decision_without_test: str
    positive_outcome: OutcomeDecision
    negative_outcome: OutcomeDecision
    gross_value_with_test: float
    test_cost: float
    net_value_with_test: float
    gross_evsi: float
    net_value_of_testing: float
    value_with_perfect_information: float
    evpi: float
    recommended_strategy: str


def _probability(name: str, value: float) -> float:
    value = float(value)
    if not isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _finite_value(name: str, value: float) -> float:
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _development_decision(expected_value: float) -> str:
    if expected_value > 1e-12:
        return "develop"
    if expected_value < -1e-12:
        return "do not develop"
    return "indifferent"


def bayes_update(
    probability_high: float,
    sensitivity: float,
    false_positive_rate: float,
) -> BayesianUpdate:
    """Return test-outcome probabilities and Bayesian posterior probabilities."""

    probability_high = _probability("probability_high", probability_high)
    sensitivity = _probability("sensitivity", sensitivity)
    false_positive_rate = _probability(
        "false_positive_rate", false_positive_rate
    )

    probability_positive = (
        probability_high * sensitivity
        + (1.0 - probability_high) * false_positive_rate
    )
    probability_negative = 1.0 - probability_positive

    high_given_positive = (
        probability_high * sensitivity / probability_positive
        if probability_positive
        else None
    )
    high_given_negative = (
        probability_high * (1.0 - sensitivity) / probability_negative
        if probability_negative
        else None
    )

    return BayesianUpdate(
        probability_positive,
        high_given_positive,
        high_given_negative,
    )


def value_without_test(
    probability_high: float,
    value_high: float,
    value_other: float,
) -> float:
    """Return the best expected value without sample information."""

    probability_high = _probability("probability_high", probability_high)
    value_high = _finite_value("value_high", value_high)
    value_other = _finite_value("value_other", value_other)

    development_value = (
        probability_high * value_high
        + (1.0 - probability_high) * value_other
    )
    return max(development_value, 0.0)


def value_with_perfect_information(
    probability_high: float,
    value_high: float,
    value_other: float,
) -> float:
    """Return the value of developing only in profitable reservoir states."""

    probability_high = _probability("probability_high", probability_high)
    value_high = _finite_value("value_high", value_high)
    value_other = _finite_value("value_other", value_other)

    return (
        probability_high * max(value_high, 0.0)
        + (1.0 - probability_high) * max(value_other, 0.0)
    )


def _evaluate_outcome(
    outcome: str,
    probability: float,
    probability_high_and_outcome: float,
    probability_other_and_outcome: float,
    value_high: float,
    value_other: float,
) -> OutcomeDecision:
    joint_development_value = (
        probability_high_and_outcome * value_high
        + probability_other_and_outcome * value_other
    )

    if probability:
        probability_high = probability_high_and_outcome / probability
        development_value = joint_development_value / probability
        decision = _development_decision(development_value)
    else:
        # A posterior is undefined when the test outcome is impossible.
        probability_high = None
        development_value = None
        decision = "outcome impossible"

    return OutcomeDecision(
        outcome=outcome,
        probability=probability,
        probability_high=probability_high,
        expected_value_if_developed=development_value,
        decision=decision,
        contribution_to_gross_value=max(joint_development_value, 0.0),
    )


def analyze_test_decision(
    probability_high: float,
    sensitivity: float,
    false_positive_rate: float,
    value_high: float,
    value_other: float,
    test_cost: float,
) -> DecisionAnalysis:
    """Compare development decisions without a test, with a test, and with perfect information."""

    probability_high = _probability("probability_high", probability_high)
    sensitivity = _probability("sensitivity", sensitivity)
    false_positive_rate = _probability(
        "false_positive_rate", false_positive_rate
    )
    value_high = _finite_value("value_high", value_high)
    value_other = _finite_value("value_other", value_other)
    test_cost = _finite_value("test_cost", test_cost)
    if test_cost < 0.0:
        raise ValueError("test_cost must be nonnegative.")

    prior_development_value = (
        probability_high * value_high
        + (1.0 - probability_high) * value_other
    )
    no_test_value = max(prior_development_value, 0.0)

    positive_high = probability_high * sensitivity
    positive_other = (1.0 - probability_high) * false_positive_rate
    negative_high = probability_high * (1.0 - sensitivity)
    negative_other = (
        (1.0 - probability_high) * (1.0 - false_positive_rate)
    )

    positive = _evaluate_outcome(
        "positive",
        positive_high + positive_other,
        positive_high,
        positive_other,
        value_high,
        value_other,
    )
    negative = _evaluate_outcome(
        "negative",
        negative_high + negative_other,
        negative_high,
        negative_other,
        value_high,
        value_other,
    )

    gross_test_value = (
        positive.contribution_to_gross_value
        + negative.contribution_to_gross_value
    )
    net_test_value = gross_test_value - test_cost
    perfect_information_value = value_with_perfect_information(
        probability_high,
        value_high,
        value_other,
    )

    if net_test_value > no_test_value + 1e-12:
        recommendation = "buy the test"
    elif no_test_value > net_test_value + 1e-12:
        recommendation = "do not buy the test"
    else:
        recommendation = "economically indifferent about testing"

    return DecisionAnalysis(
        expected_value_if_developed_without_test=prior_development_value,
        value_without_test=no_test_value,
        decision_without_test=_development_decision(prior_development_value),
        positive_outcome=positive,
        negative_outcome=negative,
        gross_value_with_test=gross_test_value,
        test_cost=test_cost,
        net_value_with_test=net_test_value,
        gross_evsi=max(gross_test_value - no_test_value, 0.0),
        net_value_of_testing=net_test_value - no_test_value,
        value_with_perfect_information=perfect_information_value,
        evpi=max(perfect_information_value - no_test_value, 0.0),
        recommended_strategy=recommendation,
    )


def run_example(path="BAYES_input.txt") -> DecisionAnalysis:
    """Read the inputs from path, print the analysis and return it."""
    result = analyze_test_decision(**read_parameters(path, SPEC))

    print(f"EV without test: {result.value_without_test:.3f}")
    print(f"EV with test (before test cost): {result.gross_value_with_test:.3f}")
    print(f"EV with test (after test cost): {result.net_value_with_test:.3f}")
    print(f"EVSI (gross): {result.gross_evsi:.3f}")
    print(f"Net value of testing: {result.net_value_of_testing:.3f}")
    print(f"EVPI: {result.evpi:.3f}")
    print(f"Decision without test: {result.decision_without_test}")
    print(f"After a positive test: {result.positive_outcome.decision}")
    print(f"After a negative test: {result.negative_outcome.decision}")
    print(f"Recommended strategy: {result.recommended_strategy}")
    return result


if __name__ == "__main__":
    try:
        run_example(sys.argv[1] if len(sys.argv) > 1 else "BAYES_input.txt")
    except (InputError, ValueError) as exc:
        sys.exit(f"Input error: {exc}")
