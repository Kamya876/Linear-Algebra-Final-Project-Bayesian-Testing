"""Shared statistical formulas for the Bayesian A/B testing project."""

import numpy as np
from scipy import stats
import numbers


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number.")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


def _positive_finite(value, name):
    value = _finite_real(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _nonnegative_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be an integer.")
    if not np.isfinite(value) or int(value) != value or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return int(value)


def _positive_integer(value, name):
    value = _nonnegative_integer(value, name)
    if value == 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _proportion(value, name):
    value = _finite_real(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between zero and one.")
    return value


def beta_posterior_parameters(a, b, successes, trials):
    """Return Beta posterior shapes for binomial observations.

    The conjugate update is ``(a + successes, b + trials - successes)``.
    """
    a = _positive_finite(a, "a")
    b = _positive_finite(b, "b")
    successes = _nonnegative_integer(successes, "successes")
    trials = _nonnegative_integer(trials, "trials")
    if successes > trials:
        raise ValueError("Require 0 <= successes <= trials.")
    return a + successes, b + trials - successes


def beta_posterior_mean(a_post, b_post):
    """Return the posterior mean ``alpha / (alpha + beta)``."""
    a_post = _positive_finite(a_post, "a_post")
    b_post = _positive_finite(b_post, "b_post")
    return a_post / (a_post + b_post)


def beta_posterior_variance(a_post, b_post):
    """Return the posterior variance ``alpha * beta / (s^2 * (s + 1))``."""
    a_post = _positive_finite(a_post, "a_post")
    b_post = _positive_finite(b_post, "b_post")
    total = a_post + b_post
    return (a_post * b_post) / (total * total * (total + 1))


def weighted_posterior_mean(a, b, successes, trials):
    """Express the posterior mean as a weighted prior/data average.

    This is the identity
    ``(1 - w) * prior_mean + w * sample_mean``, with
    ``w = trials / (a + b + trials)``.
    """
    a = _positive_finite(a, "a")
    b = _positive_finite(b, "b")
    successes = _nonnegative_integer(successes, "successes")
    trials = _positive_integer(trials, "trials")
    if successes > trials:
        raise ValueError("Require 0 <= successes <= trials.")
    w = trials / (a + b + trials)
    return (1 - w) * a / (a + b) + w * successes / trials, w


def exact_prob_b_greater_a(a_a, b_a, a_b, b_b, grid_size=200_001):
    """Approximate ``P(p_B > p_A | data)`` with deterministic quadrature.

    The value is
    ``integral f_A(t) * (1 - F_B(t)) dt`` over [0, 1]. This serves as a
    reproducible reference for the Monte Carlo estimate.
    """
    a_a = _positive_finite(a_a, "a_a")
    b_a = _positive_finite(b_a, "b_a")
    a_b = _positive_finite(a_b, "a_b")
    b_b = _positive_finite(b_b, "b_b")
    grid_size = _positive_integer(grid_size, "grid_size")
    if grid_size < 2:
        raise ValueError("Grid size must be at least 2.")
    t = np.linspace(0.0, 1.0, grid_size)
    integrand = stats.beta.pdf(t, a_a, b_a)
    integrand *= stats.beta.sf(t, a_b, b_b)
    trapezoid = getattr(np, "trapezoid", None)
    return float(trapezoid(integrand, t) if trapezoid else np.trapz(integrand, t))


def two_proportion_z_test(x_a, n_a, x_b, n_b):
    """Run a two-sided pooled two-proportion z-test."""
    x_a = _nonnegative_integer(x_a, "x_a")
    n_a = _positive_integer(n_a, "n_a")
    x_b = _nonnegative_integer(x_b, "x_b")
    n_b = _positive_integer(n_b, "n_b")
    if not (x_a <= n_a and x_b <= n_b):
        raise ValueError("Success counts must be between zero and sample size.")
    p_a = x_a / n_a
    p_b = x_b / n_b
    p_pool = (x_a + x_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    if se == 0:
        # No variability means the pooled z statistic is undefined.
        return {"p_a": p_a, "p_b": p_b, "pooled": p_pool,
                "se": se, "z": np.nan, "p_value": np.nan}
    z = (p_b - p_a) / se
    p_value = 2 * stats.norm.sf(abs(z))
    return {"p_a": p_a, "p_b": p_b, "pooled": p_pool,
            "se": se, "z": z, "p_value": p_value}


def theoretical_power(p_a, p_b, n_a, n_b, alpha=0.05):
    """Approximate pooled two-sided z-test power for two sample proportions."""
    p_a = _proportion(p_a, "p_a")
    p_b = _proportion(p_b, "p_b")
    n_a = _positive_integer(n_a, "n_a")
    n_b = _positive_integer(n_b, "n_b")
    alpha = _finite_real(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("Significance level must be between zero and one.")
    p_bar = (n_a * p_a + n_b * p_b) / (n_a + n_b)
    se0 = np.sqrt(p_bar * (1 - p_bar) * (1 / n_a + 1 / n_b))
    se1 = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    zc = stats.norm.isf(alpha / 2)
    shift = (p_b - p_a)
    return float(stats.norm.sf((zc * se0 - shift) / se1)
                 + stats.norm.cdf((-zc * se0 - shift) / se1))
