"""Verification tests for BAYES.py using only the Python standard library."""

import math
import unittest

from BAYES import (
    analyze_test_decision,
    bayes_update,
    value_with_perfect_information,
    value_without_test,
)


class BayesianDecisionTests(unittest.TestCase):
    def test_original_reservoir_example(self) -> None:
        result = analyze_test_decision(0.35, 0.80, 0.25, 260.0, -50.0, 8.0)

        self.assertAlmostEqual(result.value_without_test, 58.5)
        self.assertAlmostEqual(result.positive_outcome.probability, 0.4425)
        self.assertAlmostEqual(result.gross_value_with_test, 64.675)
        self.assertAlmostEqual(result.net_value_with_test, 56.675)
        self.assertAlmostEqual(result.gross_evsi, 6.175)
        self.assertAlmostEqual(result.net_value_of_testing, -1.825)
        self.assertAlmostEqual(result.evpi, 32.5)
        self.assertEqual(result.decision_without_test, "develop")
        self.assertEqual(result.positive_outcome.decision, "develop")
        self.assertEqual(result.negative_outcome.decision, "do not develop")
        self.assertEqual(result.recommended_strategy, "do not buy the test")

    def test_no_test_strategy_can_reject_development(self) -> None:
        self.assertEqual(value_without_test(0.10, 10.0, -100.0), 0.0)

    def test_evpi_handles_reversed_value_signs(self) -> None:
        # The "high" state has a loss and the other state has a gain. Perfect
        # information must allow development in the other state only.
        result = analyze_test_decision(0.40, 0.75, 0.20, -20.0, 30.0, 0.0)
        self.assertAlmostEqual(result.value_without_test, 10.0)
        self.assertAlmostEqual(result.value_with_perfect_information, 18.0)
        self.assertAlmostEqual(result.evpi, 8.0)
        self.assertAlmostEqual(
            value_with_perfect_information(0.40, -20.0, 30.0), 18.0
        )

    def test_evpi_is_zero_when_both_states_are_losses(self) -> None:
        result = analyze_test_decision(0.50, 0.90, 0.10, -10.0, -20.0, 2.0)
        self.assertEqual(result.value_without_test, 0.0)
        self.assertEqual(result.value_with_perfect_information, 0.0)
        self.assertEqual(result.evpi, 0.0)

    def test_zero_probability_positive_outcome(self) -> None:
        update = bayes_update(0.35, 0.0, 0.0)
        result = analyze_test_decision(0.35, 0.0, 0.0, 260.0, -50.0, 8.0)

        self.assertEqual(update.probability_positive, 0.0)
        self.assertIsNone(update.probability_high_given_positive)
        self.assertAlmostEqual(update.probability_high_given_negative, 0.35)
        self.assertEqual(result.positive_outcome.decision, "outcome impossible")
        self.assertEqual(result.gross_evsi, 0.0)

    def test_zero_probability_negative_outcome(self) -> None:
        update = bayes_update(0.35, 1.0, 1.0)
        result = analyze_test_decision(0.35, 1.0, 1.0, 260.0, -50.0, 8.0)

        self.assertEqual(update.probability_positive, 1.0)
        self.assertIsNone(update.probability_high_given_negative)
        self.assertEqual(result.negative_outcome.decision, "outcome impossible")
        self.assertEqual(result.gross_evsi, 0.0)

    def test_perfect_binary_test_reaches_perfect_information_value(self) -> None:
        result = analyze_test_decision(0.35, 1.0, 0.0, 260.0, -50.0, 0.0)
        self.assertAlmostEqual(
            result.gross_value_with_test,
            result.value_with_perfect_information,
        )
        self.assertAlmostEqual(result.gross_evsi, result.evpi)

    def test_invalid_inputs_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze_test_decision(1.1, 0.8, 0.2, 100.0, -50.0, 1.0)
        with self.assertRaises(ValueError):
            analyze_test_decision(0.5, 0.8, 0.2, 100.0, -50.0, -1.0)
        with self.assertRaises(ValueError):
            analyze_test_decision(0.5, 0.8, 0.2, math.inf, -50.0, 1.0)


if __name__ == "__main__":
    unittest.main()
