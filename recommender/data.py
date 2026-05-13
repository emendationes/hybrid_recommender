"""Підготовка implicit-feedback даних та побудова Dataset-об'єктів."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sps
import torch
from torch.utils.data import Dataset

PAD_ITEM_ID = 0


@dataclass
class DataConfig:
    """Конфігурація оброблення даних."""

    data_path: str
    user_col: str = "userId"
    item_col: str = "movieId"
    time_col: str = "timestamp"
    rating_col: Optional[str] = "rating"
    implicit_threshold: float = 4.0
    min_user_interactions: int = 5
    min_item_interactions: int = 5
    max_seq_len: int = 50
    session_gap_minutes: int = 30
    use_sessionization: bool = False


@dataclass
class MappingBundle:
    """Відображення між зовнішніми та внутрішніми ідентифікаторами."""

    user2idx: Dict[str, int]
    item2idx: Dict[str, int]
    idx2user: Dict[int, str]
    idx2item: Dict[int, str]


@dataclass
class PreparedData:
    """Підготовлені дані для навчання та оцінювання."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    full_df: pd.DataFrame
    mappings: MappingBundle
    n_users: int
    n_items: int
    train_matrix: sps.csr_matrix
    user_train_items: Dict[int, List[int]]
    user_all_items: Dict[int, List[int]]
    meta: Dict[str, object]


def _read_table(path: str | Path) -> pd.DataFrame:
    """Зчитує CSV/TSV/Parquet."""
    path = str(path)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    sep = "\t" if path.endswith(".tsv") else ","
    return pd.read_csv(path, sep=sep)


def load_implicit_events(config: DataConfig) -> pd.DataFrame:
    """Завантажує події та бінаризує їх у позитивний implicit feedback."""
    df = _read_table(config.data_path).copy()

    required = [config.user_col, config.item_col, config.time_col]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"У вхідному файлі немає колонки '{col}'.")

    if config.rating_col and config.rating_col in df.columns:
        df = df[df[config.rating_col] >= config.implicit_threshold].copy()

    df[config.user_col] = df[config.user_col].astype(str)
    df[config.item_col] = df[config.item_col].astype(str)
    df[config.time_col] = pd.to_numeric(df[config.time_col], errors="coerce")
    df = df.dropna(subset=[config.time_col]).copy()
    df[config.time_col] = df[config.time_col].astype(np.int64)
    df["label"] = 1.0
    df = df.sort_values([config.user_col, config.time_col, config.item_col]).reset_index(drop=True)
    return df


def filter_min_interactions(df: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Прибирає надто рідкісних користувачів та item-и."""
    changed = True
    filtered = df.copy()
    while changed:
        changed = False

        ucnt = filtered.groupby(config.user_col)[config.item_col].size()
        keep_users = ucnt[ucnt >= config.min_user_interactions].index
        if len(keep_users) < filtered[config.user_col].nunique():
            filtered = filtered[filtered[config.user_col].isin(keep_users)].copy()
            changed = True

        icnt = filtered.groupby(config.item_col)[config.user_col].size()
        keep_items = icnt[icnt >= config.min_item_interactions].index
        if len(keep_items) < filtered[config.item_col].nunique():
            filtered = filtered[filtered[config.item_col].isin(keep_items)].copy()
            changed = True

    return filtered.reset_index(drop=True)


def sessionize_events(df: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Сегментує послідовності на сесії за часовим розривом."""
    gap = config.session_gap_minutes * 60
    df = df.sort_values([config.user_col, config.time_col]).copy()
    prev_user = df[config.user_col].shift(1)
    prev_time = df[config.time_col].shift(1)
    is_new = (df[config.user_col] != prev_user) | ((df[config.time_col] - prev_time) > gap)
    df["session_id"] = is_new.cumsum().astype(int)
    return df


def build_mappings(df: pd.DataFrame, config: DataConfig) -> Tuple[pd.DataFrame, MappingBundle]:
    """Перетворює зовнішні ID у щільні індекси.

    Нульовий item_idx зарезервовано для PAD.
    """
    users = sorted(df[config.user_col].unique().tolist())
    items = sorted(df[config.item_col].unique().tolist())

    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {it: i + 1 for i, it in enumerate(items)}

    idx2user = {i: u for u, i in user2idx.items()}
    idx2item = {i: it for it, i in item2idx.items()}
    idx2item[0] = "<PAD>"

    out = df.copy()
    out["user_idx"] = out[config.user_col].map(user2idx).astype(int)
    out["item_idx"] = out[config.item_col].map(item2idx).astype(int)
    return out, MappingBundle(user2idx, item2idx, idx2user, idx2item)


def leave_one_out_split(df: pd.DataFrame, time_col: str = "timestamp") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Робить train/val/test розбиття за останніми подіями кожного користувача."""
    train_parts, val_parts, test_parts = [], [], []

    for _, g in df.groupby("user_idx", sort=False):
        g = g.sort_values(time_col)
        if len(g) < 3:
            continue
        train_parts.append(g.iloc[:-2])
        val_parts.append(g.iloc[[-2]])
        test_parts.append(g.iloc[[-1]])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, val_df, test_df


def group_user_items(df: pd.DataFrame) -> Dict[int, List[int]]:
    """Повертає історію item-ів кожного користувача у часовому порядку."""
    result: Dict[int, List[int]] = {}
    for u, g in df.groupby("user_idx", sort=False):
        result[int(u)] = g.sort_values("timestamp")["item_idx"].astype(int).tolist()
    return result


def build_interaction_matrix(train_df: pd.DataFrame, n_users: int, n_items: int) -> sps.csr_matrix:
    """Формує sparse-матрицю користувач-об'єкт."""
    rows = train_df["user_idx"].to_numpy()
    cols = train_df["item_idx"].to_numpy()
    data = np.ones_like(rows, dtype=np.float32)
    return sps.csr_matrix((data, (rows, cols)), shape=(n_users, n_items + 1), dtype=np.float32)


def prepare_data(config: DataConfig) -> PreparedData:
    """Повний pipeline підготовки даних."""
    df = load_implicit_events(config)
    if config.use_sessionization:
        df = sessionize_events(df, config)
    df = filter_min_interactions(df, config)
    df, mappings = build_mappings(df, config)
    df = df.rename(columns={config.time_col: "timestamp"})

    train_df, val_df, test_df = leave_one_out_split(df, time_col="timestamp")
    n_users = len(mappings.user2idx)
    n_items = len(mappings.item2idx)

    prepared = PreparedData(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        full_df=df,
        mappings=mappings,
        n_users=n_users,
        n_items=n_items,
        train_matrix=build_interaction_matrix(train_df, n_users, n_items),
        user_train_items=group_user_items(train_df),
        user_all_items=group_user_items(df),
        meta={
            "n_interactions": len(df),
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "n_users": n_users,
            "n_items": n_items,
            "max_seq_len": config.max_seq_len,
        },
    )
    return prepared


def pad_sequence(seq: Sequence[int], max_len: int, pad_value: int = PAD_ITEM_ID) -> np.ndarray:
    """Обрізає послідовність зліва та доповнює PAD."""
    seq = list(seq)[-max_len:]
    out = np.full(max_len, pad_value, dtype=np.int64)
    if len(seq) > 0:
        out[-len(seq):] = np.asarray(seq, dtype=np.int64)
    return out


def build_seen_sets(histories: Dict[int, List[int]]) -> Dict[int, set[int]]:
    """Формує множини переглянутих item для маскування та негативного семплінгу."""
    return {u: set(items) for u, items in histories.items()}


def sample_negative(user_seen: set[int], n_items: int, rng: random.Random) -> int:
    """Семплює випадковий негативний item, який не входить у user history."""
    while True:
        j = rng.randint(1, n_items)
        if j not in user_seen:
            return j


class BPRPairwiseDataset(Dataset):
    """Pairwise dataset для BPR та hybrid-моделі."""

    def __init__(self, histories: Dict[int, List[int]], n_items: int, max_seq_len: int, seed: int = 42) -> None:
        self.samples = []
        self.max_seq_len = max_seq_len
        self.n_items = n_items
        self.rng = random.Random(seed)
        self.user_seen = build_seen_sets(histories)

        for u, items in histories.items():
            if len(items) < 2:
                continue
            for t in range(1, len(items)):
                self.samples.append((u, items[:t], items[t]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        u, hist, pos = self.samples[idx]
        neg = sample_negative(self.user_seen[u], self.n_items, self.rng)
        seq = pad_sequence(hist, self.max_seq_len)
        return {
            "user": torch.tensor(u, dtype=torch.long),
            "seq": torch.tensor(seq, dtype=torch.long),
            "pos": torch.tensor(pos, dtype=torch.long),
            "neg": torch.tensor(neg, dtype=torch.long),
        }


class NextItemDataset(Dataset):
    """Next-item dataset для GRU4Rec."""

    def __init__(self, histories: Dict[int, List[int]], max_seq_len: int) -> None:
        self.samples = []
        self.max_seq_len = max_seq_len

        for u, items in histories.items():
            if len(items) < 2:
                continue
            for t in range(1, len(items)):
                self.samples.append((u, items[:t], items[t]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        u, hist, target = self.samples[idx]
        seq = pad_sequence(hist, self.max_seq_len)
        return {
            "user": torch.tensor(u, dtype=torch.long),
            "seq": torch.tensor(seq, dtype=torch.long),
            "target": torch.tensor(target, dtype=torch.long),
        }


class EvalDataset(Dataset):
    """Leave-one-out dataset для валідації чи тесту."""

    def __init__(self, history_df: pd.DataFrame, target_df: pd.DataFrame, max_seq_len: int) -> None:
        hist_map = group_user_items(history_df)
        self.max_seq_len = max_seq_len
        self.samples = []
        for _, row in target_df.sort_values("user_idx").iterrows():
            u = int(row["user_idx"])
            target = int(row["item_idx"])
            hist = hist_map.get(u, [])
            self.samples.append((u, hist, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        u, hist, target = self.samples[idx]
        seq = pad_sequence(hist, self.max_seq_len)
        return {
            "user": torch.tensor(u, dtype=torch.long),
            "seq": torch.tensor(seq, dtype=torch.long),
            "target": torch.tensor(target, dtype=torch.long),
        }


def build_eval_history_frames(prepared: PreparedData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Будує history-фрейми для validation і test."""
    val_history_df = prepared.train_df.copy()
    test_history_df = pd.concat([prepared.train_df, prepared.val_df], ignore_index=True)
    return val_history_df, test_history_df
