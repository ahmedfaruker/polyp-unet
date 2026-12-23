"""Tests for the uncertainty interval of the final score."""

import pytest

from score_test_split import bootstrap_interval


def test_equal_scores_leave_no_uncertainty():
    low, high = bootstrap_interval([0.8] * 20)
    assert low == pytest.approx(0.8)
    assert high == pytest.approx(0.8)


def test_interval_matches_the_known_formula():
    # 50 zeros and 50 ones: mean 0.5, standard error sqrt(0.25 / 100) = 0.05,
    # so the 95% interval is about 0.5 +- 1.96 * 0.05.
    low, high = bootstrap_interval([0.0, 1.0] * 50)
    assert low == pytest.approx(0.402, abs=0.015)
    assert high == pytest.approx(0.598, abs=0.015)
