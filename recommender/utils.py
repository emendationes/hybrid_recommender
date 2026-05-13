"""Утиліти для відтворюваності, логування та чекпойнтів."""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Фіксує зерна генераторів випадковості."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    """Повертає CPU/GPU-пристрій."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def setup_logger(log_dir: str = "logs", name: str = "run") -> logging.Logger:
    """Створює логер у файл та консоль."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(Path(log_dir) / f"{name}.log", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Зберігає словник у JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_jsonl(data: Dict[str, Any], path: str | Path) -> None:
    """Дописує один запис у JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def save_checkpoint(state: Dict[str, Any], path: str | Path) -> None:
    """Серіалізує чекпойнт PyTorch."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> Dict[str, Any]:
    """Завантажує чекпойнт PyTorch."""
    return torch.load(path, map_location=map_location, weights_only=False)


def config_to_dict(config: Any) -> Dict[str, Any]:
    """Перетворює dataclass/namespace у словник."""
    if isinstance(config, dict):
        return config
    if is_dataclass(config):
        return asdict(config)
    return config.__dict__


class AverageMeter:
    """Акумулятор для середнього значення."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n
