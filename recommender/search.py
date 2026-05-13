"""Простий random search для гіперпараметрів."""

from __future__ import annotations

import argparse
import random
from copy import deepcopy
from pathlib import Path

from recommender.train import parse_args, run_experiment
from recommender.utils import append_jsonl, save_json


def main() -> None:
    """Запускає random search і зберігає найкращу конфігурацію."""
    base_args = parse_args()
    search_space = {
        "embedding_dim": [32, 64, 128],
        "hidden_dim": [64, 128, 256],
        "dropout": [0.1, 0.2, 0.3],
        "lr": [5e-4, 1e-3, 2e-3],
        "weight_decay": [1e-7, 1e-6, 1e-5],
        "max_seq_len": [30, 50, 100],
        "fusion": ["gated", "weighted"],
        "seq_encoder": ["gru", "transformer"],
    }

    rng = random.Random(base_args.seed)
    best_score = -1.0
    best_result = None
    trials = 10

    out_path = Path(base_args.log_dir) / "search_trials.jsonl"
    for trial in range(trials):
        args = deepcopy(base_args)
        args.model = "hybrid"
        for key, values in search_space.items():
            setattr(args, key, rng.choice(values))

        result = run_experiment(args)
        result["trial"] = trial
        append_jsonl(result, out_path)

        score = result["val_NDCG@10"]
        if score > best_score:
            best_score = score
            best_result = result

    if best_result is not None:
        save_json(best_result, Path(base_args.log_dir) / "best_config.json")


if __name__ == "__main__":
    main()
