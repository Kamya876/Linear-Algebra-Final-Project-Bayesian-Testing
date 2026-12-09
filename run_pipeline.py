"""One command to rebuild everything in the report.

    python run_pipeline.py            # Iteration 3 pipeline + Iteration 2 scripts
    python run_pipeline.py --quick    # smoke tests only (seconds)
    python run_pipeline.py --skip-iter2

Steps, in order (stops at the first failure):
  0. check that data/cookie_cats.csv exists and has the required columns
  1. smoke tests              (tests/test_smoke.py)
  2. src/small_example.py     (worked example, exact fractions)
  3. src/check_simulation.py  (known-truth simulation, error vs n, stress tests)
  4. src/run_real.py          (Cookie Cats analysis, cleaning log, SciPy comparison)
  5. src/make_verification_table.py  (merges the three verification CSVs)
  6. Iteration 2: src.hand_example and src.run_all (unless --skip-iter2)
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "cookie_cats.csv"
REQUIRED = {"userid", "version", "retention_1", "retention_7"}

KAGGLE_HELP = (
    "Dataset not found: data/cookie_cats.csv\n"
    "Download the Kaggle 'Cookie Cats A/B Testing' dataset and save it as\n"
    "data/cookie_cats.csv (columns: userid, version, sum_gamerounds, retention_1, retention_7).\n"
    "The file is ignored by Git, so every member downloads it once."
)


def check_data():
    if not CSV.exists():
        sys.exit(KAGGLE_HELP)
    with open(CSV, newline="") as f:
        header = set(next(csv.reader(f), []))
    missing = REQUIRED - header
    if missing:
        sys.exit(f"data/cookie_cats.csv is missing columns: {sorted(missing)}")
    print(f"[ok] {CSV.relative_to(ROOT)} found with required columns")


def run(label, cmd):
    print(f"\n=== {label} ===", flush=True)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\nFAILED: {label} (exit code {result.returncode})")
    print(f"[done] {label} in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="run the smoke tests only")
    ap.add_argument("--skip-iter2", action="store_true", help="skip the Iteration 2 scripts")
    args = ap.parse_args()
    py = sys.executable

    run("smoke tests", [py, "tests/test_smoke.py"])
    if args.quick:
        print("\nQuick run finished.")
        return

    check_data()
    run("small worked example", [py, "src/small_example.py"])
    run("simulation checks", [py, "src/check_simulation.py"])
    run("Cookie Cats analysis", [py, "src/run_real.py"])
    run("verification table", [py, "src/make_verification_table.py"])
    if not args.skip_iter2:
        run("Iteration 2 hand example", [py, "-m", "src.hand_example"])
        run("Iteration 2 simulation + real data", [py, "-m", "src.run_all", "--csv", str(CSV)])
    print("\nAll steps finished. See docs/verification_table.csv (expect 0 failures).")


if __name__ == "__main__":
    main()
