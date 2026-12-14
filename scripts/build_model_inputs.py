"""Build aligned RFM features and fit two variants of weekly preprocessing."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from retail_churn.features.preprocessing import preprocess_weekly
from retail_churn.features.rfm_trend import build_baseline_features
from retail_churn.features.weekly import FEATURE_NAMES
from retail_churn.utils.paths import PROJECT_ROOT, project_path


def main() -> None:
    """Write aligned model inputs and their preprocessing parameters."""
    config = yaml.safe_load((PROJECT_ROOT / "configs/data.yaml").read_text(encoding="utf-8"))
    paths = {key: project_path(path) for key, path in config["paths"].items()}
    # 1. Load the shared sample index and validate the raw sequence schema.
    metadata = pd.read_parquet(paths["weekly_metadata"])
    events = pd.read_parquet(paths["invoice_events"])
    weekly = np.load(paths["weekly_features"], mmap_mode="r", allow_pickle=False)
    schema = json.loads(paths["weekly_schema"].read_text(encoding="utf-8"))
    if tuple(schema["feature_names"]) != FEATURE_NAMES or weekly.shape[1:] != (
        schema["sequence_length"], len(FEATURE_NAMES)
    ):
        raise ValueError("Weekly array shape or feature order does not match the schema.")

    # 2. Build the tabular features and fit each weekly variant on training rows.
    baseline = build_baseline_features(metadata, events, weekly)
    standard, standard_parameters = preprocess_weekly(
        weekly, metadata, config["preprocessing"], clip=True
    )
    no_clip, no_clip_parameters = preprocess_weekly(
        weekly, metadata, config["preprocessing"], clip=False
    )
    # 3. Save every row in SampleID order, including purge rows for alignment.
    baseline.to_parquet(paths["baseline_features"], index=False, compression="zstd")
    np.save(paths["weekly_preprocessed"], standard, allow_pickle=False)
    np.save(paths["weekly_no_clipping"], no_clip, allow_pickle=False)
    parameters = {
        "schema_version": 1,
        "standard": standard_parameters,
        "no_clipping": no_clip_parameters,
    }
    paths["weekly_preprocessing_parameters"].write_text(
        json.dumps(parameters, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps({
        "baseline_rows": len(baseline),
        "baseline_features": len(baseline.columns) - 1,
        "weekly_shape": list(standard.shape),
        "fit_rows_by_gap": {
            gap: values["fit_sequences"] for gap, values in standard_parameters.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
