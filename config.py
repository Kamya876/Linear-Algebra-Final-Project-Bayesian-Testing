"""Single place for every parameter, seed and path used by the project.

Change a value here and every script (simulation, real data, tests) follows.
Symbols follow the report: M = number of Monte Carlo draws, (a, b) = Beta prior.
"""

from pathlib import Path

# --- paths (relative to the repository root, so nothing is machine specific) ---
ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
FIGS = ROOT / "figures"
DATA_CSV = ROOT / "data" / "cookie_cats.csv"

# --- randomness ---
SEED = 0  # every random stream comes from numpy.random.default_rng(SEED)

# --- Bayesian model ---
PRIOR_A = 1.0  # Beta(a, b) prior shapes; (1, 1) is the uniform prior
PRIOR_B = 1.0
CREDIBLE_LEVEL = 0.95  # equal-tailed credible interval level
ALPHA_SIG = 0.05  # significance level of the frequentist z-test

# --- Monte Carlo and numerical integration ---
M_MC = 100_000  # draws for the estimate q_hat = P(p_B > p_A | data)
M_CI = 200_000  # draws for the credible interval of p_B - p_A
GRID_SIZE = 10_001  # grid points for trapezoidal integration
WINDOW_SDS = 12  # integration window: mean +/- 12 posterior SDs (mass outside < 1e-30)

# --- known-truth simulation (Project 7 specification) ---
P_A_TRUE = 0.10
P_B_TRUE = 0.12
N_PER_GROUP = 1000
