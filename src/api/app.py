"""FastAPI serving endpoint for Two-Stage Product Recommender."""
from functools import lru_cache
from pathlib import Path
from typing import List

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

app = FastAPI(
    title="Two-Stage Product Recommender API",
    description="Candidate retrieval (BPR-MF top-100) + Stage 2 GBDT reranking with cold-start popularity fallback.",
    version="1.0.0",
)


class RecommendedItem(BaseModel):
    item_id: str
    score: float
    rank: int


class RecommendResponse(BaseModel):
    user_id: str
    is_cold_start: bool
    strategy: str
    recommendations: List[RecommendedItem]


@lru_cache(maxsize=1)
def load_bundle():
    bundle_path = Path("models/recommender_bundle.joblib")
    if not bundle_path.exists():
        return None
    return joblib.load(bundle_path)


@app.get("/health")
def health():
    bundle = load_bundle()
    return {"status": "ok", "model_loaded": bundle is not None}


@app.get("/recommend/{user_id}", response_model=RecommendResponse)
def recommend(user_id: str, k: int = Query(default=10, ge=1, le=50)):
    bundle = load_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model bundle not trained yet.")

    bpr_model = bundle["bpr_model"]
    cooc_model = bundle["cooc_model"]
    ranker = bundle["ranker"]
    pop_model = bundle["pop_model"]
    seen_map = bundle["train_val_seen"]

    if user_id not in bpr_model.user_to_idx:
        # Cold-start fallback to global popularity
        pop_items = pop_model.recommend(set(), k=k)
        recs = [
            RecommendedItem(item_id=it, score=round(1.0 / (idx + 1), 4), rank=idx + 1)
            for idx, it in enumerate(pop_items)
        ]
        return RecommendResponse(
            user_id=user_id,
            is_cold_start=True,
            strategy="global_popularity_fallback",
            recommendations=recs,
        )

    seen = seen_map.get(user_id, set())
    cands = bpr_model.retrieve_candidates(user_id, seen, top_k=100)
    cooc_arr = cooc_model.score_user_items(user_id)
    cooc_map = {
        it: float(cooc_arr[cooc_model.item_to_idx[it]]) if it in cooc_model.item_to_idx else 0.0
        for it, _ in cands
    }
    feats = ranker.build_features(user_id, cands, cooc_map)
    scores = ranker.predict_scores(feats)
    order = np.argsort(scores)[::-1][:k]

    recs = [
        RecommendedItem(item_id=cands[idx][0], score=round(float(scores[idx]), 4), rank=rank_i + 1)
        for rank_i, idx in enumerate(order)
    ]
    return RecommendResponse(
        user_id=user_id,
        is_cold_start=False,
        strategy="two_stage_bpr_gbdt",
        recommendations=recs,
    )
