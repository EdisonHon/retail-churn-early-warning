"""Build fixed weekly sequences and purged chronological split metadata."""

from __future__ import annotations

import json

from retail_churn.features.weekly import run_weekly_dataset_build

if __name__ == "__main__":
    print(json.dumps(run_weekly_dataset_build(), indent=2))

