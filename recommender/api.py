"""FastAPI-сервіс для видачі рекомендацій з hybrid-чекпойнта."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from recommender.models import HybridRecommender, ModelConfig
from recommender.utils import get_device, load_checkpoint


APP_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = Path("checkpoints/hybrid_best.pt")


class RecommendRequest(BaseModel):
    """Вхідна схема запиту на рекомендації."""
    user_id: Optional[str] = Field(default=None, description="Зовнішній id користувача")
    history_item_ids: List[str] = Field(default_factory=list, description="Список зовнішніх item-id у часовому порядку")
    k: int = Field(default=10, ge=1, le=100)


class RecommendItem(BaseModel):
    """Один рекомендований результат."""
    item_id: str
    score: float


class RecommendResponse(BaseModel):
    """Вихідна схема відповіді."""
    model: str
    recommendations: List[RecommendItem]


app = FastAPI(title="Hybrid Recommender API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")

STATE = {
    "device": get_device("auto"),
    "model": None,
    "user2idx": None,
    "item2idx": None,
    "idx2item": None,
}


def load_hybrid_checkpoint(checkpoint_path: Path = DEFAULT_CHECKPOINT) -> None:
    """Завантажує checkpoint hybrid-моделі у пам'ять процесу."""
    ckpt = load_checkpoint(checkpoint_path, map_location=STATE["device"])
    if ckpt["model_type"] != "hybrid":
        raise RuntimeError("API налаштований на hybrid-модель.")

    cfg = ModelConfig(**ckpt["model_config"])
    model = HybridRecommender(cfg).to(STATE["device"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    mappings = ckpt["mappings"]
    STATE["model"] = model
    STATE["user2idx"] = mappings["user2idx"]
    STATE["item2idx"] = mappings["item2idx"]
    STATE["idx2item"] = mappings["idx2item"]


@app.on_event("startup")
def startup_event() -> None:
    """Автозавантаження моделі на старті."""
    if DEFAULT_CHECKPOINT.exists():
        load_hybrid_checkpoint(DEFAULT_CHECKPOINT)


@app.get("/")
def index() -> FileResponse:
    """Повертає HTML-демо."""
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    """Health-check."""
    return {"status": "ok", "model_loaded": STATE["model"] is not None}


@app.post("/reload")
def reload_model() -> dict:
    """Перезавантажує checkpoint."""
    if not DEFAULT_CHECKPOINT.exists():
        raise HTTPException(status_code=404, detail="Checkpoint не знайдено.")
    load_hybrid_checkpoint(DEFAULT_CHECKPOINT)
    return {"status": "reloaded"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    """Повертає top-k рекомендації."""
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Модель ще не завантажена.")

    item2idx = STATE["item2idx"]
    idx2item = STATE["idx2item"]
    user2idx = STATE["user2idx"]
    model: HybridRecommender = STATE["model"]
    device = STATE["device"]

    # Перетворення історії у внутрішні індекси.
    hist = []
    for raw_id in req.history_item_ids:
        if raw_id in item2idx:
            hist.append(item2idx[raw_id])

    max_seq_len = model.cfg.max_seq_len
    seq = [0] * max_seq_len
    hist = hist[-max_seq_len:]
    seq[-len(hist):] = hist if hist else seq
    seq_t = torch.tensor([seq], dtype=torch.long, device=device)

    if req.user_id is not None and req.user_id in user2idx:
        user_idx = user2idx[req.user_id]
        user_t = torch.tensor([user_idx], dtype=torch.long, device=device)
        scores = model.score_all(user_t, seq_t)[0]
    else:
        # Cold-start режим: спираємось лише на історію взаємодій.
        scores = model.score_all_from_history(seq_t)[0]

    scores = scores.detach().cpu().numpy()
    scores[0] = -1e9
    for item in hist:
        scores[item] = -1e9

    top_idx = scores.argsort()[::-1][: req.k]
    recommendations = [
        RecommendItem(item_id=idx2item[int(i)], score=float(scores[int(i)]))
        for i in top_idx
    ]
    return RecommendResponse(model="hybrid", recommendations=recommendations)
