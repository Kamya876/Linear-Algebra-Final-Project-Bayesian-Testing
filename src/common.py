"""Shared statistical formulas for the Bayesian A/B testing project."""

import numpy as np
from scipy import stats


def beta_posterior_parameters(a, b, successes, trials):
    """Return Beta posterior shapes for binomial observations.

    The conjugate update is ``(a + successes, b + trials - successes)``.
    """
    if not (a > 0 and b > 0):
        raise ValueError("Beta prior parameters a and b must be positive.")
    if trials < 0:
        raise ValueError("Trial count must be non-negative.")
    if not (0 <= successes <= trials):
        raise ValueError("Require 0 <= successes <= trials.")
    return a + successes, b + trials - successes


def beta_posterior_mean(a_post, b_post):
    """Return the posterior mean ``alpha / (alpha + beta)``."""
    if not (a_post > 0 and b_post > 0):
        raise ValueError("Posterior shape parameters must be positive.")
    return a_post / (a_post + b_post)


def beta_posterior_variance(a_post, b_post):
    """Return the posterior variance ``alpha * beta / (s^2 * (s + 1))``."""
    if not (a_post > 0 and b_post > 0):
        raise ValueError("Posterior shape parameters must be positive.")
    total = a_post + b_post
    return (a_post * b_post) / (total * total * (total + 1))


def weighted_posterior_mean(a, b, successes, trials):
    """Express the posterior mean as a weighted prior/data average.

    This is the identity
    ``(1 - w) * prior_mean + w * sample_mean``, with
    ``w = trials / (a + b + trials)``.
    """
    if not (a > 0 and b > 0):
        raise ValueError("Beta prior parameters a and b must be positive.")
    if trials <= 0:
        raise ValueError("Trial count must be positive.")
    if not (0 <= successes <= trials):
        raise ValueError("Require 0 <= successes <= trials.")
    w = trials / (a + b + trials)
    return (1 - w) * a / (a + b) + w * successes / trials, w


def exact_prob_b_greater_a(a_a, b_a, a_b, b_b, grid_size=200_001):
    """Approximate ``P(p_B > p_A | data)`` with deterministic quadrature.

    The value is
    ``integral f_A(t) * (1 - F_B(t)) dt`` over [0, 1]. This serves as a
    reproducible reference for the Monte Carlo estimate.
    """
    if min(a_a, b_a, a_b, b_b) <= 0:
        raise ValueError("Beta shape parameters must be positive.")
    if grid_size < 2:
        raise ValueError("Grid size must be at least 2.")
    t = np.linspace(0.0, 1.0, grid_size)
    integrand = stats.beta.pdf(t, a_a, b_a)
    integrand *= stats.beta.sf(t, a_b, b_b)
    trapezoid = getattr(np, "trapezoid", None)
    return float(trapezoid(integrand, t) if trapezoid else np.trapz(integrand, t))


def two_proportion_z_test(x_a, n_a, x_b, n_b):
    """Run a two-sided pooled two-proportion z-test."""
    if n_a <= 0 or n_b <= 0:
        raise ValueError("Sample sizes must be positive.")
    if not (0 <= x_a <= n_a and 0 <= x_b <= n_b):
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
    if n_a <= 0 or n_b <= 0:
        raise ValueError("Sample sizes must be positive.")
    if not (0 <= p_a <= 1 and 0 <= p_b <= 1):
        raise ValueError("Proportions must be between zero and one.")
    if not (0 < alpha < 1):
        raise ValueError("Significance level must be between zero and one.")
    p_bar = (n_a * p_a + n_b * p_b) / (n_a + n_b)
    se0 = np.sqrt(p_bar * (1 - p_bar) * (1 / n_a + 1 / n_b))
    se1 = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    zc = stats.norm.isf(alpha / 2)
    shift = (p_b - p_a)
    return float(stats.norm.sf((zc * se0 - shift) / se1)
                 + stats.norm.cdf((-zc * se0 - shift) / se1))
