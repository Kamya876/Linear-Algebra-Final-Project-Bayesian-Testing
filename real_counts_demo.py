"""Cookie Cats analysis from the published group counts (no CSV needed).

Runs the from-scratch methods of src/methods.py on the day-1 and day-7 retention counts,
so the demo, the CI job and graders can reproduce the headline numbers without the dataset.

Run:  python src/real_counts_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import M_CI, M_MC, SEED
from methods import (
    my_beta_posterior,
    my_credible_interval,
    my_grid_probability,
    my_mc_probability,
    my_srm_test,
    my_z_test,
)

# (x_A, n_A, x_B, n_B): A = gate_30, B = gate_40, from docs/real_data_overview.csv
COUNTS = {"Day 1": (20034, 44700, 20119, 45489), "Day 7": (8502, 44700, 8279, 45489)}


def analyse_counts(x_A, n_A, x_B, n_B):
    """Return a dict of posterior, Monte Carlo, grid, interval and z-test results for one outcome."""
    a_A, b_A = my_beta_posterior(x_A, n_A)
    a_B, b_B = my_beta_posterior(x_B, n_B)
    q_mc, se = my_mc_probability(a_A, b_A, a_B, b_B, M=M_MC, seed=SEED)
    lo, hi = my_credible_interval(a_A, b_A, a_B, b_B, M=M_CI, seed=SEED)
    z, p = my_z_test(x_A, n_A, x_B, n_B)
    return {
        "rate_A": x_A / n_A,
        "rate_B": x_B / n_B,
        "q_mc": q_mc,
        "se_mc": se,
        "q_grid": my_grid_probability(a_A, b_A, a_B, b_B, auto_window=True),
        "ci": (lo, hi),
        "z": z,
        "p": p,
    }


def main():
    """Print the day-1 and day-7 results and the sample-ratio test."""
    for name, counts in COUNTS.items():
        r = analyse_counts(*counts)
        print(
            f"{name}: rate A={r['rate_A']:.4f} B={r['rate_B']:.4f}  "
            f"P(B>A) MC={r['q_mc']:.5f} (SE {r['se_mc']:.5f}) grid={r['q_grid']:.5f}"
        )
        print(
            f"        95% CI for B-A = [{r['ci'][0]:.6f}, {r['ci'][1]:.6f}]  z={r['z']:.4f}  p={r['p']:.5f}"
        )
    z, p = my_srm_test(COUNTS["Day 1"][1], COUNTS["Day 1"][3])
    print(f"Sample-ratio test: z={z:.3f}, p={p:.4f}")


if __name__ == "__main__":
    main()
