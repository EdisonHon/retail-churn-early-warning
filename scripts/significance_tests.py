"""Bootstrap customer-level uncertainty for the held-out primary AP contrasts."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.evaluation.significance import (
    DEFAULT_SIGNIFICANCE_TABLE,
    DEFAULT_TEST_DIR,
    write_significance_table,
)


def main() -> None:
    """Run the customer-cluster bootstrap on the saved primary test predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--table", type=Path, default=DEFAULT_SIGNIFICANCE_TABLE)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=4776)
    args = parser.parse_args()
    print(write_significance_table(args.test_dir, args.table, resamples=args.resamples, seed=args.seed))
    print(args.table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
