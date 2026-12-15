"""Bind validation fits to the matched inactivity-horizon inputs."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

from retail_churn.data.download import sha256_file
from retail_churn.data.label_horizons import (
    CONFIG_FILENAME,
    HORIZONS,
    RECEIPT_FILENAME,
    check_label_horizon_inputs,
)
from retail_churn.data.model_inputs import ACTIVE_SPLITS
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.utils.paths import PROJECT_ROOT

ENDPOINT_GAPS = (0, 30)
MIDPOINT_GAP = 14
HORIZON_MODELS = ("logistic_regression", "xgboost", "lstm", "attention_lstm")
HORIZON_OUTPUT = PROJECT_ROOT / "outputs/experiments/robustness/label_horizons"


def label_horizon_protocols(
    primary: PrimaryProtocol,
    selection: dict[str, Any],
    inputs_root: Path,
    *,
    gaps: tuple[int, ...] = ENDPOINT_GAPS,
) -> dict[int, PrimaryProtocol]:
    """Use the original locked settings and the verified common split for each horizon."""
    if primary.weekly_variant != "standard" or selection["primary_protocol"] != primary.fingerprint:
        raise ValueError("Horizon validation requires the standard primary configuration lock.")
    if gaps not in (ENDPOINT_GAPS, (MIDPOINT_GAP,)) or not set(gaps).issubset(primary.gaps):
        raise ValueError(
            "Expected the 0/30-day endpoints or the 14-day gap in the matched dataset."
        )

    receipt = check_label_horizon_inputs(primary, inputs_root)
    dataset_hash = sha256_file(inputs_root / RECEIPT_FILENAME)
    models = {name: [selection["models"][name]["model_config"]] for name in HORIZON_MODELS}

    protocols = {}
    for horizon in HORIZONS:
        config = Path(f"horizon_{horizon}d") / CONFIG_FILENAME
        config_hash = receipt["artifact_sha256"][config.as_posix()]
        # Bind the run to both the horizon config and the checksums of its data files.
        fingerprint = hashlib.sha256(f"{config_hash}:{dataset_hash}".encode("ascii")).hexdigest()
        counts = receipt["splits_per_gap"][str(horizon)]
        protocols[horizon] = replace(
            primary,
            data_config=inputs_root / config,
            data_config_hash=fingerprint,
            gaps=gaps,
            input_gaps=primary.gaps,
            splits={
                split: {key: counts[split][key] for key in ("weeks", "rows")}
                for split in ACTIVE_SPLITS
            },
            model_candidates=models,
        )
    return protocols
