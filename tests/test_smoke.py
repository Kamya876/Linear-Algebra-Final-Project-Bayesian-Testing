"""Fast smoke tests: catch broken formulas or a changed random-number stream.

Run with either
    python tests/test_smoke.py
    pytest -q tests
No dataset needed; takes a few seconds.
"""
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from methods import (my_beta_posterior, my_credible_interval, my_grid_probability,  # noqa: E402
                     my_mc_probability, my_posterior_stats, my_weighted_posterior_mean,
                     my_z_steps, my_z_test)
from common import (beta_posterior_parameters, beta_posterior_mean,  # noqa: E402
                    beta_posterior_variance, theoretical_power, two_proportion_z_test)


def assert_raises_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("Expected ValueError")


def test_seed0_simulation_counts():
    """Iteration 2 and 3 both rely on x_A = 92, x_B = 121 (binomial(n, p), A first)."""
    rng = np.random.default_rng(0)
    assert (rng.binomial(1000, 0.10), rng.binomial(1000, 0.12)) == (92, 121)


def test_conjugate_update():
    assert my_beta_posterior(3, 10) == (4.0, 8.0)
    assert my_beta_posterior(5, 10) == (6.0, 6.0)


def test_posterior_moments_exact_fractions():
    # report, Iteration 3 Q1: Beta(4,8) -> mean 1/3, var 2/117;  Beta(6,6) -> 1/2, 1/52
    mean, var = my_posterior_stats(4, 8)
    assert abs(mean - 1 / 3) < 1e-15 and abs(var - float(Fraction(2, 117))) < 1e-15
    mean, var = my_posterior_stats(6, 6)
    assert abs(mean - 0.5) < 1e-15 and abs(var - float(Fraction(1, 52))) < 1e-15


def test_weighted_average_identity():
    for x, n, a, b in [(3, 10, 1, 1), (92, 1000, 1, 1), (7, 50, 10, 90), (0, 20, 0.5, 0.5)]:
        direct = my_posterior_stats(*my_beta_posterior(x, n, a, b))[0]
        assert abs(direct - my_weighted_posterior_mean(x, n, a, b)) < 1e-12


def test_z_test_hand_example():
    # report: 3/10 vs 5/10 -> z = 0.912871, p = 0.361310
    z, p = my_z_test(3, 10, 5, 10)
    assert abs(z - 0.912871) < 1e-6 and abs(p - 0.361310) < 1e-6
    # Iteration 2 hand example: 2/10 vs 4/10 -> z ~ 0.976, p ~ 0.329
    z, p = my_z_test(2, 10, 4, 10)
    assert abs(z - 0.9759) < 1e-3 and abs(p - 0.3291) < 1e-3


def test_z_test_rejects_zero_se():
    for args in [(0, 10, 0, 10), (10, 10, 10, 10)]:
        try:
            my_z_steps(*args)
        except ValueError:
            continue
        raise AssertionError("z-test should raise when the pooled SE is zero")


def test_grid_probability_small_example():
    # report Table 6: grid value 0.8065015429 for Beta(4,8) vs Beta(6,6)
    assert abs(my_grid_probability(4, 8, 6, 6) - 0.8065015429) < 1e-6


def test_monte_carlo_close_to_grid():
    q_hat, se = my_mc_probability(4, 8, 6, 6, M=100_000, seed=0)
    assert abs(q_hat - 0.8065015429) < 3 * se
    assert abs(se - np.sqrt(q_hat * (1 - q_hat) / 100_000)) < 1e-12


def test_credible_interval_orders_and_covers_truth():
    lo, hi = my_credible_interval(93, 909, 122, 880, M=50_000, seed=0)
    assert lo < hi and lo < 0.02 < hi   # true difference is 0.02


def test_shared_helpers_reject_invalid_inputs():
    invalid_calls = [
        (beta_posterior_parameters, (0, 1, 0, 10)),
        (beta_posterior_parameters, (1, 1, 11, 10)),
        (beta_posterior_parameters, (1, 1, 1.5, 10)),
        (beta_posterior_mean, (np.nan, 1)),
        (beta_posterior_variance, (1, np.inf)),
        (two_proportion_z_test, (0, 0, 0, 10)),
        (two_proportion_z_test, (-1, 10, 5, 10)),
        (theoretical_power, (-0.1, 0.2, 100, 100)),
        (theoretical_power, (0.1, 0.2, 100, 100, 0)),
    ]
    for fn, args in invalid_calls:
        assert_raises_value_error(fn, *args)


def test_from_scratch_methods_reject_invalid_inputs():
    invalid_calls = [
        (my_beta_posterior, (11, 10)),
        (my_beta_posterior, (3, 10, 0, 1)),
        (my_posterior_stats, (0, 1)),
        (my_weighted_posterior_mean, (1, 0)),
        (my_weighted_posterior_mean, (11, 10)),
        (my_mc_probability, (4, 8, 6, 6, 0)),
        (my_credible_interval, (4, 8, 6, 6, 1000, 0, 1)),
        (my_z_steps, (11, 10, 5, 10)),
    ]
    for fn, args in invalid_calls:
        assert_raises_value_error(fn, *args)


def _run_all():
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\n{len(tests)} smoke tests passed.")


if __name__ == "__main__":
    _run_all()
