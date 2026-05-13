"""Baseline-моделі та власна гібридна архітектура."""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from typing import Optional

import numpy as np
import scipy.sparse as sps
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import normalize


@dataclass
class ModelConfig:
    """Спільні гіперпараметри для моделей."""

    n_users: int
    n_items: int
    embedding_dim: int = 64
    hidden_dim: int = 128
    max_seq_len: int = 50
    dropout: float = 0.2
    fusion: str = "gated"          # gated | weighted
    seq_encoder: str = "gru"       # gru | transformer
    num_transformer_layers: int = 2
    num_heads: int = 4
    lambda_rank: float = 1.0
    lambda_seq: float = 0.2
    lambda_reg: float = 1e-6
    disable_cf: bool = False
    disable_seq: bool = False
    topk_sim: int = 100


class ItemKNNRecommender:
    """Класична item-based CF на косинусній подібності."""

    def __init__(self, topk: int = 100) -> None:
        self.topk = topk
        self.user_matrix: Optional[sps.csr_matrix] = None
        self.similarity: Optional[sps.csr_matrix] = None

    def fit(self, user_item_matrix: sps.csr_matrix) -> None:
        """Навчає модель через побудову item-item similarity."""
        self.user_matrix = user_item_matrix.tocsr()
        item_user = self.user_matrix.T.tocsr()
        item_user = normalize(item_user, norm="l2", axis=1)
        sim = item_user @ item_user.T
        sim = sim.tolil()
        sim.setdiag(0.0)
        sim = sim.tocsr()

        if self.topk is not None and self.topk > 0:
            sim = self._keep_topk(sim, self.topk)

        self.similarity = sim.tocsr()

    @staticmethod
    def _keep_topk(mat: sps.csr_matrix, k: int) -> sps.csr_matrix:
        """Залишає top-k ненульових елементів у кожному рядку."""
        mat = mat.tocsr()
        rows, cols, vals = [], [], []

        for row in range(mat.shape[0]):
            start, end = mat.indptr[row], mat.indptr[row + 1]
            row_cols = mat.indices[start:end]
            row_vals = mat.data[start:end]
            if len(row_vals) == 0:
                continue
            if len(row_vals) > k:
                keep = np.argpartition(-row_vals, kth=k - 1)[:k]
                row_cols = row_cols[keep]
                row_vals = row_vals[keep]
            rows.extend([row] * len(row_vals))
            cols.extend(row_cols.tolist())
            vals.extend(row_vals.tolist())

        return sps.csr_matrix((vals, (rows, cols)), shape=mat.shape)

    def score_all(self, users: torch.Tensor, seq: torch.Tensor | None = None) -> np.ndarray:
        """Повертає матрицю score для всіх item."""
        assert self.user_matrix is not None and self.similarity is not None
        users_np = users.detach().cpu().numpy().astype(int)
        hist = self.user_matrix[users_np]
        scores = hist.dot(self.similarity).toarray()
        return scores

    def save(self, path: str) -> None:
        """Зберігає модель у pickle."""
        with open(path, "wb") as f:
            pickle.dump({"topk": self.topk, "user_matrix": self.user_matrix, "similarity": self.similarity}, f)

    @classmethod
    def load(cls, path: str) -> "ItemKNNRecommender":
        """Завантажує модель з pickle."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        model = cls(topk=state["topk"])
        model.user_matrix = state["user_matrix"]
        model.similarity = state["similarity"]
        return model


class BPRMF(nn.Module):
    """Матрична факторизація з pairwise BPR-loss."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.user_emb = nn.Embedding(cfg.n_users, cfg.embedding_dim)
        self.item_emb = nn.Embedding(cfg.n_items + 1, cfg.embedding_dim, padding_idx=0)
        self.item_bias = nn.Embedding(cfg.n_items + 1, 1, padding_idx=0)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Ініціалізує параметри."""
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)
        nn.init.zeros_(self.item_bias.weight)

    def score_pair(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Рахує score для пари user-item."""
        pu = self.user_emb(users)
        qi = self.item_emb(items)
        bi = self.item_bias(items).squeeze(-1)
        return (pu * qi).sum(dim=-1) + bi

    def score_all(self, users: torch.Tensor, seq: torch.Tensor | None = None) -> torch.Tensor:
        """Повертає score всіх item для батчу користувачів."""
        pu = self.user_emb(users)
        all_items = self.item_emb.weight
        all_bias = self.item_bias.weight.squeeze(-1)
        return pu @ all_items.T + all_bias

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Рахує BPR-втрати."""
        users = batch["user"]
        pos = batch["pos"]
        neg = batch["neg"]

        s_pos = self.score_pair(users, pos)
        s_neg = self.score_pair(users, neg)
        bpr = -F.logsigmoid(s_pos - s_neg).mean()

        reg = (
            self.user_emb(users).pow(2).sum(dim=-1).mean()
            + self.item_emb(pos).pow(2).sum(dim=-1).mean()
            + self.item_emb(neg).pow(2).sum(dim=-1).mean()
        )
        return bpr + self.cfg.lambda_reg * reg


class GRU4Rec(nn.Module):
    """Реалізація GRU4Rec для next-item recommendation."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.item_emb = nn.Embedding(cfg.n_items + 1, cfg.embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(cfg.dropout)
        self.gru = nn.GRU(
            input_size=cfg.embedding_dim,
            hidden_size=cfg.hidden_dim,
            batch_first=True,
        )
        self.proj = nn.Linear(cfg.hidden_dim, cfg.embedding_dim) if cfg.hidden_dim != cfg.embedding_dim else nn.Identity()

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        """Кодує історію взаємодій у вектор користувацького контексту."""
        emb = self.dropout(self.item_emb(seq))
        _, h = self.gru(emb)
        return self.proj(h[-1])

    def score_all(self, users: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        """Повертає logits по всіх item."""
        h = self.encode(seq)
        return h @ self.item_emb.weight.T

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Рахує next-item cross-entropy loss."""
        logits = self.score_all(batch["user"], batch["seq"])
        return F.cross_entropy(logits, batch["target"])


class HybridRecommender(nn.Module):
    """Власна гібридна модель: CF-профіль + послідовнісний encoder."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.user_emb = nn.Embedding(cfg.n_users, cfg.embedding_dim)
        self.item_emb_cf = nn.Embedding(cfg.n_items + 1, cfg.embedding_dim, padding_idx=0)
        self.item_emb_seq = nn.Embedding(cfg.n_items + 1, cfg.embedding_dim, padding_idx=0)
        self.item_out = nn.Embedding(cfg.n_items + 1, cfg.embedding_dim, padding_idx=0)
        self.item_bias = nn.Embedding(cfg.n_items + 1, 1, padding_idx=0)
        self.dropout = nn.Dropout(cfg.dropout)

        if cfg.seq_encoder == "gru":
            self.seq_encoder = nn.GRU(
                input_size=cfg.embedding_dim,
                hidden_size=cfg.hidden_dim,
                batch_first=True,
            )
            self.seq_proj = nn.Linear(cfg.hidden_dim, cfg.embedding_dim) if cfg.hidden_dim != cfg.embedding_dim else nn.Identity()
        else:
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.embedding_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=cfg.embedding_dim,
                nhead=cfg.num_heads,
                dim_feedforward=cfg.hidden_dim,
                dropout=cfg.dropout,
                batch_first=True,
            )
            self.seq_encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_transformer_layers)
            self.seq_proj = nn.Identity()

        # Параметри fusion.
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.gate = nn.Sequential(
            nn.Linear(cfg.embedding_dim * 2, cfg.embedding_dim),
            nn.ReLU(),
            nn.Linear(cfg.embedding_dim, cfg.embedding_dim),
            nn.Sigmoid(),
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Ініціалізує ваги ембедингів."""
        for emb in [self.user_emb, self.item_emb_cf, self.item_emb_seq, self.item_out]:
            nn.init.normal_(emb.weight, std=0.01)
        nn.init.zeros_(self.item_bias.weight)

    def encode_cf(self, users: torch.Tensor, seq: torch.Tensor, use_user_embedding: bool = True) -> torch.Tensor:
        """Будує довготривалий CF-профіль як user embedding + mean pool історії."""
        mask = (seq != 0).float().unsqueeze(-1)
        hist_emb = self.item_emb_cf(seq)
        hist_mean = (hist_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        base = self.user_emb(users) if use_user_embedding else torch.zeros_like(hist_mean)
        return base + hist_mean

    def encode_seq(self, seq: torch.Tensor) -> torch.Tensor:
        """Кодує короткостроковий контекст через GRU або Transformer."""
        emb = self.dropout(self.item_emb_seq(seq))
        if self.cfg.seq_encoder == "gru":
            _, h = self.seq_encoder(emb)
            return self.seq_proj(h[-1])
        positions = torch.arange(seq.size(1), device=seq.device).unsqueeze(0).expand(seq.size(0), -1)
        x = emb + self.pos_emb(positions)
        hidden = self.seq_encoder(x)
        return hidden[:, -1, :]

    def fuse(self, h_cf: torch.Tensor, h_seq: torch.Tensor) -> torch.Tensor:
        """Інтегрує дві підмоделі у спільне подання."""
        if self.cfg.disable_cf:
            return h_seq
        if self.cfg.disable_seq:
            return h_cf

        if self.cfg.fusion == "weighted":
            alpha = torch.sigmoid(self.alpha)
            return alpha * h_seq + (1.0 - alpha) * h_cf

        gate = self.gate(torch.cat([h_cf, h_seq], dim=-1))
        return gate * h_seq + (1.0 - gate) * h_cf

    def fused_representation(self, users: torch.Tensor, seq: torch.Tensor, use_user_embedding: bool = True) -> torch.Tensor:
        """Повертає фінальне fused-подання."""
        h_cf = self.encode_cf(users, seq, use_user_embedding=use_user_embedding)
        h_seq = self.encode_seq(seq)
        return self.fuse(h_cf, h_seq)

    def score_items(self, users: torch.Tensor, seq: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Скоринг конкретних кандидатів."""
        h = self.fused_representation(users, seq)
        vi = self.item_out(items)
        bi = self.item_bias(items).squeeze(-1)
        return (h * vi).sum(dim=-1) + bi

    def score_all(self, users: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        """Повертає score всіх item."""
        h = self.fused_representation(users, seq)
        return h @ self.item_out.weight.T + self.item_bias.weight.squeeze(-1)

    def score_all_from_history(self, seq: torch.Tensor) -> torch.Tensor:
        """Cold-start режим: scoring лише з історії, без explicit user embedding."""
        fake_users = torch.zeros(seq.size(0), dtype=torch.long, device=seq.device)
        h = self.fused_representation(fake_users, seq, use_user_embedding=False)
        return h @ self.item_out.weight.T + self.item_bias.weight.squeeze(-1)

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Гібридна втрата: BPR + допоміжна seq-компонента + L2-регуляризація."""
        users = batch["user"]
        seq = batch["seq"]
        pos = batch["pos"]
        neg = batch["neg"]

        s_pos = self.score_items(users, seq, pos)
        s_neg = self.score_items(users, seq, neg)
        rank_loss = -F.logsigmoid(s_pos - s_neg).mean()

        seq_logits = self.encode_seq(seq) @ self.item_out.weight.T
        seq_loss = F.cross_entropy(seq_logits, pos)

        reg = (
            self.user_emb(users).pow(2).sum(dim=-1).mean()
            + self.item_emb_cf(pos).pow(2).sum(dim=-1).mean()
            + self.item_emb_seq(pos).pow(2).sum(dim=-1).mean()
            + self.item_out(pos).pow(2).sum(dim=-1).mean()
        )

        return (
            self.cfg.lambda_rank * rank_loss
            + self.cfg.lambda_seq * seq_loss
            + self.cfg.lambda_reg * reg
        )
