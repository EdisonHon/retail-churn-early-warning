"""Bootstrap customer-level uncertainty for the held-out primary AP contrasts."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.evaluation.significance import (
    DEFAULT_SIGNIFICANCE_TABLE,
    DEFAULT_TEST_DIR,
    write_significance_table,
)
from retail_churn.training.primary_protocol import DEFAULT_PROTOCOL, load_primary_protocol


def main() -> None:
    """Run the customer-cluster bootstrap on the saved primary test predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--lock", type=Path, help="Frozen validation manifest for the test run.")
    parser.add_argument("--table", type=Path, default=DEFAULT_SIGNIFICANCE_TABLE)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=4776)
    args = parser.parse_args()
    table = write_significance_table(
        args.test_dir,
        args.table,
        protocol=load_primary_protocol(args.protocol),
        lock_file=args.lock,
        resamples=args.resamples,
        seed=args.seed,
    )
    print(table)
    print(table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
