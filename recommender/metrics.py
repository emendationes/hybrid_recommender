"""Обчислення ranking-метрик та часу формування рекомендацій."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch


@dataclass
class MetricBundle:
    """Контейнер із фінальними метриками."""
    hitrate: float
    ndcg: float
    mrr: float
    precision: float
    avg_inference_time_s: float


def _rank_of_target(scores: np.ndarray, target_idx: int) -> int:
    """Повертає 1-based ранг цільового item."""
    target_score = scores[target_idx]
    return int(1 + np.sum(scores > target_score))


@torch.no_grad()
def evaluate_model(
    model,
    dataloader,
    user_seen: Dict[int, set[int]],
    n_items: int,
    device: torch.device,
    k: int = 10,
) -> MetricBundle:
    """Оцінює модель у leave-one-out постановці з повним ранжуванням."""
    if hasattr(model, "eval"):
        model.eval()

    hits, ndcgs, mrrs, precisions = [], [], [], []
    total_time = 0.0
    n_examples = 0

    for batch in dataloader:
        users = batch["user"].to(device)
        seq = batch["seq"].to(device)
        targets = batch["target"].cpu().numpy()

        t0 = time.perf_counter()
        scores = model.score_all(users, seq)
        if isinstance(scores, torch.Tensor):
            scores = scores.detach().cpu().numpy()
        total_time += time.perf_counter() - t0

        users_np = users.detach().cpu().numpy()

        for row_id, target in enumerate(targets):
            seen = user_seen.get(int(users_np[row_id]), set())
            row_scores = scores[row_id].copy()

            # Забороняємо PAD та вже бачені item-и.
            row_scores[0] = -1e9
            for item in seen:
                row_scores[item] = -1e9

            rank = _rank_of_target(row_scores, int(target))
            hit = 1.0 if rank <= k else 0.0
            ndcg = 1.0 / np.log2(rank + 1.0) if rank <= k else 0.0
            reciprocal = 1.0 / rank
            precision = hit / k

            hits.append(hit)
            ndcgs.append(ndcg)
            mrrs.append(reciprocal)
            precisions.append(precision)
            n_examples += 1

    return MetricBundle(
        hitrate=float(np.mean(hits) if hits else 0.0),
        ndcg=float(np.mean(ndcgs) if ndcgs else 0.0),
        mrr=float(np.mean(mrrs) if mrrs else 0.0),
        precision=float(np.mean(precisions) if precisions else 0.0),
        avg_inference_time_s=float(total_time / max(n_examples, 1)),
    )


def metric_bundle_to_dict(m: MetricBundle, prefix: str = "") -> dict:
    """Перетворює bundle у словник з префіксом."""
    return {
        f"{prefix}HitRate@10": m.hitrate,
        f"{prefix}NDCG@10": m.ndcg,
        f"{prefix}MRR": m.mrr,
        f"{prefix}Precision@10": m.precision,
        f"{prefix}Time": m.avg_inference_time_s,
    }
