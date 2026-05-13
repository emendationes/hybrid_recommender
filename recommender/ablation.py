"""Ablation study для гібридної моделі."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from recommender.train import parse_args, run_experiment
from recommender.utils import append_jsonl


def main() -> None:
    """Запускає набір абляцій."""
    args = parse_args()
    args.model = "hybrid"

    variants = [
        ("hybrid_full_gated", {"fusion": "gated", "disable_cf": 0, "disable_seq": 0}),
        ("hybrid_weighted_sum", {"fusion": "weighted", "disable_cf": 0, "disable_seq": 0}),
        ("hybrid_seq_only", {"fusion": "gated", "disable_cf": 1, "disable_seq": 0}),
        ("hybrid_cf_only", {"fusion": "gated", "disable_cf": 0, "disable_seq": 1}),
        ("hybrid_transformer", {"seq_encoder": "transformer", "disable_cf": 0, "disable_seq": 0}),
    ]

    output_path = Path(args.log_dir) / "ablation.jsonl"
    for name, patch in variants:
        variant_args = deepcopy(args)
        for key, value in patch.items():
            setattr(variant_args, key, value)
        result = run_experiment(variant_args)
        result["ablation_name"] = name
        append_jsonl(result, output_path)


if __name__ == "__main__":
    main()
