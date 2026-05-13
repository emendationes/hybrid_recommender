"""CLI для навчання, валідації та тестування моделей."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from recommender.data import (
    BPRPairwiseDataset,
    DataConfig,
    EvalDataset,
    NextItemDataset,
    build_eval_history_frames,
    build_seen_sets,
    prepare_data,
)
from recommender.metrics import evaluate_model, metric_bundle_to_dict
from recommender.models import BPRMF, GRU4Rec, HybridRecommender, ItemKNNRecommender, ModelConfig
from recommender.utils import AverageMeter, append_jsonl, config_to_dict, get_device, save_checkpoint, set_seed, setup_logger


def parse_args() -> argparse.Namespace:
    """Розбирає аргументи CLI."""
    parser = argparse.ArgumentParser(description="Навчання recommender-моделей")
    parser.add_argument("--model", type=str, default="hybrid", choices=["itemknn", "bpr", "gru4rec", "hybrid"])
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--user-col", type=str, default="userId")
    parser.add_argument("--item-col", type=str, default="movieId")
    parser.add_argument("--time-col", type=str, default="timestamp")
    parser.add_argument("--rating-col", type=str, default="rating")
    parser.add_argument("--implicit-threshold", type=float, default=4.0)
    parser.add_argument("--use-sessionization", type=int, default=0)
    parser.add_argument("--session-gap-minutes", type=int, default=30)
    parser.add_argument("--min-user-interactions", type=int, default=5)
    parser.add_argument("--min-item-interactions", type=int, default=5)

    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=50)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--fusion", type=str, default="gated", choices=["gated", "weighted"])
    parser.add_argument("--seq-encoder", type=str, default="gru", choices=["gru", "transformer"])
    parser.add_argument("--num-transformer-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--topk-sim", type=int, default=100)
    parser.add_argument("--disable-cf", type=int, default=0)
    parser.add_argument("--disable-seq", type=int, default=0)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lambda-rank", type=float, default=1.0)
    parser.add_argument("--lambda-seq", type=float, default=0.2)
    parser.add_argument("--lambda-reg", type=float, default=1e-6)

    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    return parser.parse_args()


def build_configs(args: argparse.Namespace):
    """Створює DataConfig та ModelConfig."""
    data_cfg = DataConfig(
        data_path=args.data_path,
        user_col=args.user_col,
        item_col=args.item_col,
        time_col=args.time_col,
        rating_col=args.rating_col if args.rating_col else None,
        implicit_threshold=args.implicit_threshold,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
        max_seq_len=args.max_seq_len,
        session_gap_minutes=args.session_gap_minutes,
        use_sessionization=bool(args.use_sessionization),
    )
    return data_cfg


def train_torch_model(model, train_loader, val_loader, val_seen, prepared, args, logger, model_name: str):
    """Універсальний цикл навчання для PyTorch-моделей."""
    device = get_device(args.device)
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_ndcg = -1.0
    best_path = Path(args.checkpoint_dir) / f"{model_name}_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_meter = AverageMeter()

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(batch)
            loss.backward()
            optimizer.step()
            loss_meter.update(float(loss.item()), n=batch["user"].size(0))

        val_metrics = evaluate_model(
            model=model,
            dataloader=val_loader,
            user_seen=val_seen,
            n_items=prepared.n_items,
            device=device,
            k=args.k,
        )

        logger.info(
            f"epoch={epoch:03d} "
            f"loss={loss_meter.avg:.6f} "
            f"val_HR@10={val_metrics.hitrate:.4f} "
            f"val_NDCG@10={val_metrics.ndcg:.4f} "
            f"val_MRR={val_metrics.mrr:.4f} "
            f"val_P@10={val_metrics.precision:.4f}"
        )

        if val_metrics.ndcg > best_ndcg:
            best_ndcg = val_metrics.ndcg
            save_checkpoint(
                {
                    "model_type": model_name,
                    "model_state_dict": model.state_dict(),
                    "model_config": config_to_dict(model.cfg),
                    "mappings": {
                        "user2idx": prepared.mappings.user2idx,
                        "item2idx": prepared.mappings.item2idx,
                        "idx2user": prepared.mappings.idx2user,
                        "idx2item": prepared.mappings.idx2item,
                    },
                    "meta": prepared.meta,
                    "seed": args.seed,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_history_df = torch.load  # лише щоб редактори не скаржились, фактичне test-оцінювання виконується нижче
    return model, str(best_path)


def run_experiment(args: argparse.Namespace) -> dict:
    """Запускає повний експеримент та повертає словник метрик."""
    set_seed(args.seed)
    logger = setup_logger(args.log_dir, name=f"{args.model}_{args.seed}")

    data_cfg = build_configs(args)
    prepared = prepare_data(data_cfg)
    val_history_df, test_history_df = build_eval_history_frames(prepared)

    val_seen = build_seen_sets({u: items for u, items in prepared.user_train_items.items()})
    test_seen = build_seen_sets({
        u: prepared.user_train_items.get(u, []) + prepared.val_df[prepared.val_df["user_idx"] == u]["item_idx"].astype(int).tolist()
        for u in prepared.user_all_items.keys()
    })

    val_eval_ds = EvalDataset(val_history_df, prepared.val_df, args.max_seq_len)
    test_eval_ds = EvalDataset(test_history_df, prepared.test_df, args.max_seq_len)

    val_eval_loader = DataLoader(val_eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_eval_loader = DataLoader(test_eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    if args.model == "itemknn":
        model = ItemKNNRecommender(topk=args.topk_sim)
        model.fit(prepared.train_matrix)
        val_metrics = evaluate_model(model, val_eval_loader, val_seen, prepared.n_items, torch.device("cpu"), k=args.k)
        test_metrics = evaluate_model(model, test_eval_loader, test_seen, prepared.n_items, torch.device("cpu"), k=args.k)

        out = {
            "model": "itemknn",
            **metric_bundle_to_dict(val_metrics, prefix="val_"),
            **metric_bundle_to_dict(test_metrics, prefix="test_"),
        }
        logger.info(str(out))
        append_jsonl(out, Path(args.log_dir) / "results.jsonl")
        model.save(str(Path(args.checkpoint_dir) / "itemknn.pkl"))
        return out

    model_cfg = ModelConfig(
        n_users=prepared.n_users,
        n_items=prepared.n_items,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
        fusion=args.fusion,
        seq_encoder=args.seq_encoder,
        num_transformer_layers=args.num_transformer_layers,
        num_heads=args.num_heads,
        lambda_rank=args.lambda_rank,
        lambda_seq=args.lambda_seq,
        lambda_reg=args.lambda_reg,
        disable_cf=bool(args.disable_cf),
        disable_seq=bool(args.disable_seq),
        topk_sim=args.topk_sim,
    )

    if args.model == "bpr":
        train_ds = BPRPairwiseDataset(prepared.user_train_items, prepared.n_items, args.max_seq_len, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        model = BPRMF(model_cfg)
        best_model, best_path = train_torch_model(model, train_loader, val_eval_loader, val_seen, prepared, args, logger, "bpr")
    elif args.model == "gru4rec":
        train_ds = NextItemDataset(prepared.user_train_items, args.max_seq_len)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        model = GRU4Rec(model_cfg)
        best_model, best_path = train_torch_model(model, train_loader, val_eval_loader, val_seen, prepared, args, logger, "gru4rec")
    else:
        train_ds = BPRPairwiseDataset(prepared.user_train_items, prepared.n_items, args.max_seq_len, seed=args.seed)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
        model = HybridRecommender(model_cfg)
        best_model, best_path = train_torch_model(model, train_loader, val_eval_loader, val_seen, prepared, args, logger, "hybrid")

    device = get_device(args.device)
    best_model = best_model.to(device)

    val_metrics = evaluate_model(best_model, val_eval_loader, val_seen, prepared.n_items, device, k=args.k)
    test_metrics = evaluate_model(best_model, test_eval_loader, test_seen, prepared.n_items, device, k=args.k)

    out = {
        "model": args.model,
        "checkpoint": best_path,
        **metric_bundle_to_dict(val_metrics, prefix="val_"),
        **metric_bundle_to_dict(test_metrics, prefix="test_"),
    }
    logger.info(str(out))
    append_jsonl(out, Path(args.log_dir) / "results.jsonl")
    return out


if __name__ == "__main__":
    run_experiment(parse_args())
