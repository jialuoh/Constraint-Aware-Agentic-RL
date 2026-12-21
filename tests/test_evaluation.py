import pytest

from constraint_aware_agentic_rl.evaluation import (
    evaluate_constraint_checker,
)


def test_evaluation_metrics():

    cases = [
        (False, False),
        (True, True),
        (True, True),
        (True, False),
        (False, True),
    ]

    results = evaluate_constraint_checker(cases)

    assert results["total_cases"] == 5

    assert results["TP"] == 2
    assert results["FP"] == 1
    assert results["TN"] == 1
    assert results["FN"] == 1

    assert results["detection_rate"] == pytest.approx(2 / 3)
    assert results["false_positive_rate"] == pytest.approx(0.5)
    assert results["precision"] == pytest.approx(2 / 3)
    assert results["F1"] == pytest.approx(2 / 3)


def test_no_violations():

    cases = [
        (False, False),
        (False, False),
        (False, False),
    ]

    results = evaluate_constraint_checker(cases)

    assert results["TN"] == 3
    assert results["FP"] == 0
    assert results["detection_rate"] == 0
    assert results["false_positive_rate"] == 0


def test_empty_cases():

    results = evaluate_constraint_checker([])

    assert results["total_cases"] == 0
    assert results["TP"] == 0
    assert results["FP"] == 0
    assert results["TN"] == 0
    assert results["FN"] == 0