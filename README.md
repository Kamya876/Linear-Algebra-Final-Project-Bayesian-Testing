
# DS5020 Final Project — Bayesian A/B Testing (Project 7)

**Iterations 2 & 3 | Fall 2026**

Bayesian A/B testing with the Beta–Binomial model, Monte Carlo estimation, numerical integration, and the pooled two-proportion z-test, applied to a known-truth simulation and to the Cookie Cats experiment.

The core methods are written with NumPy only; SciPy is used **only for independent verification**.

## Folder Structure

```text
├── run_pipeline.py           # Single command to execute the complete pipeline
├── tests/
│   └── test_smoke.py         # Smoke tests and mathematical validation
├── data/
│   └── cookie_cats.csv       # Raw dataset for real-world analysis
├── docs/
│   ├── Iteration2and3_Report_Bayesian_AB_Testing.pdf
│   ├── Iteration2_Report_Bayesian_AB_Testing.pdf
│   ├── Project_Plan_Iterations_2_and_3.xlsx
│   ├── main.tex
│   ├── verification_table.(csv|tex)
│   └── *.csv, *.txt          # Generated analysis outputs
├── figures/                  # All plots, including error_convergence.png
├── src/
│   ├── methods.py            # NumPy-only algorithm implementations
│   ├── simulate.py           # Simulation data and true parameters
│   ├── verify.py             # Verification-table logger
│   ├── library_checks.py     # SciPy reference implementations
│   ├── small_example.py      # Step-by-step worked example
│   ├── check_simulation.py   # Simulation, convergence, and stress tests
│   ├── run_real.py           # Cookie Cats analysis and library comparison
│   ├── make_verification_table.py
│   ├── common.py             # Iteration 2 code
│   ├── simulation.py
│   ├── real_data.py
│   ├── hand_example.py
│   └── run_all.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset

This project uses the **Cookie Cats Mobile Games A/B Testing Dataset** to investigate the effect of moving the first progression gate from level 30 to level 40 on player retention.

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset | Cookie Cats Mobile Games A/B Testing |
| Source | [Kaggle — Mobile Games A/B Testing](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing) |
| Total observations | 90,189 |
| Number of columns | 5 |
| File format | CSV |
| File location | `data/cookie_cats.csv` |
| License | Refer to the original dataset source |
| Primary outcomes | Day-1 and Day-7 player retention |

### Data Dictionary

| Column | Data Type | Description |
|---|---|---|
| `userid` | Integer | Unique identifier assigned to each player |
| `version` | String | Experimental group: `gate_30` or `gate_40` |
| `sum_gamerounds` | Integer | Total number of game rounds played |
| `retention_1` | Boolean | Whether the player returned after one day |
| `retention_7` | Boolean | Whether the player returned after seven days |

### Experimental Groups

| Group | Description | Number of Players |
|---|---|---:|
| `gate_30` | Control group — progression gate at level 30 | 44,700 |
| `gate_40` | Treatment group — progression gate at level 40 | 45,489 |
| **Total** | | **90,189** |

The retention variables represent binary outcomes, making them suitable for Bayesian analysis using the Beta–Binomial model and frequentist analysis using the two-proportion z-test.

### Data Acquisition

The raw dataset is included in the repository at [`data/cookie_cats.csv`](data/cookie_cats.csv) to support reproducibility.

No manual dataset download or external authentication is required. The dataset is credited to its original Kaggle source linked above.

### Data Preprocessing

The real-world data analysis and cleaning procedures are implemented in [`src/run_real.py`](src/run_real.py).

The script produces a cleaning log, performs the Bayesian analysis, and compares the results against SciPy reference implementations.

The original CSV is retained separately from the generated analysis outputs.

## Run the Project

All commands should be executed from the repository root.

### Everything with One Command

```bash
python run_pipeline.py
```

The pipeline checks dataset availability, runs smoke tests, executes the analysis, generates verification outputs, and stops at the first failure.

Additional execution options:

```bash
python run_pipeline.py --quick
python run_pipeline.py --skip-iter2
```

- `--quick`: Runs smoke tests only. No dataset is required.
- `--skip-iter2`: Runs Iteration 3 only.

The individual commands below perform the same work step by step.

### Iteration 3

```bash
python src/small_example.py
python src/check_simulation.py
python src/run_real.py
python src/make_verification_table.py
```

| Script | Purpose |
|---|---|
| `small_example.py` | Tiny worked example with every step printed and exact fractions |
| `check_simulation.py` | Simulation validation, error convergence plot, and stress tests |
| `run_real.py` | Cookie Cats analysis, cleaning log, and SciPy comparison |
| `make_verification_table.py` | Generates `docs/verification_table.csv` and `docs/verification_table.tex` |

### Iteration 2 (Unchanged)

```bash
python -m src.run_all --csv data/cookie_cats.csv
python -m src.hand_example
```

The Iteration 2 implementation is preserved as originally submitted.

## Testing and Validation

No dataset is required to execute the smoke tests.

```bash
python tests/test_smoke.py
```

Alternatively, if pytest is installed:

```bash
pytest -q tests
```

The smoke tests verify:

- Reproducible simulation counts using seed 0.
- Exact fractions in the small worked example.
- Correctness of the pooled two-proportion z-test.
- Agreement between numerical integration and Monte Carlo estimation.

The project also includes simulation-based validation, numerical stress tests, and comparisons against SciPy reference implementations.

## Reproducibility

- Every random number comes from `numpy.random.default_rng(seed)`; seed 0 is the default.
- The simulation uses the Iteration 2 model: `p_A = 0.10`, `p_B = 0.12`, and `n = 1000` per group.
- With seed 0, the simulation generates `x_A ~ Binomial(n, p_A)` followed by `x_B ~ Binomial(n, p_B)`.
- This produces `x_A = 92` and `x_B = 121` in both iterations, as asserted in `check_simulation.py`.
- Every number in the verification table (`docs/verification_table.csv`) is produced by the scripts above.
- Each verification script prints a PASS/FAIL line per check.
- `make_verification_table.py` reports the number of verification failures.
- The raw dataset, source code, dependency requirements, and execution instructions are provided to support reproducibility.
- Core mathematical implementations use NumPy only. SciPy is used exclusively for independent verification.

## Generated Outputs

The analysis scripts generate:

- Simulation results and verification logs.
- Real-world Cookie Cats analysis results.
- Numerical error convergence plots.
- Comparisons between from-scratch implementations and SciPy.
- Verification tables in CSV and LaTeX formats.

Generated tables and logs are stored in `docs/`, while visualizations are stored in `figures/`.

## Project Documentation

- [Combined Iterations 2 and 3 Report](docs/Iteration2and3_Report_Bayesian_AB_Testing.pdf)
- [Iteration 2 Report](docs/Iteration2_Report_Bayesian_AB_Testing.pdf)
- [Project Plan and Individual Contributions](docs/Project_Plan_Iterations_2_and_3.xlsx)
- [LaTeX Report Source](docs/main.tex)
- [Verification Table](docs/verification_table.csv)

## Team

| Team Member | Role |
|---|---|
| Kamya Kanara | Iteration 2 Leader |
| Rishita Chawla | Iteration 3 Leader |
| Vaibhavi | Project Team Member |

Task ownership, checkers, timelines, and individual contributions are recorded in [`docs/Project_Plan_Iterations_2_and_3.xlsx`](docs/Project_Plan_Iterations_2_and_3.xlsx).

## Acknowledgments

The Cookie Cats dataset is obtained from the [Mobile Games A/B Testing dataset on Kaggle](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing).

This project was developed as part of the DS5020 final project at Northeastern University, Fall 2026.
