#!/usr/bin/env python3
"""Train and evaluate Two-Stage Recommender (Popularity, Co-occurrence, BPR-MF, Stage 2 GBDT Ranker)."""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd

from src.data.split import verify_temporal_split
from src.metrics.rec_metrics import evaluate_recommendations
from src.models.baselines import PopularityRecommender, ItemCooccurrenceRecommender
from src.models.bpr_mf import BPRRetriever
from src.models.ranker import Stage2Ranker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main(seed: int = 42):
    train_df = pd.read_parquet("data/train.parquet")
    val_df = pd.read_parquet("data/val.parquet")
    test_df = pd.read_parquet("data/test.parquet")
    verify_temporal_split(train_df, val_df, test_df)

    with open("data/sample_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    # User seen items in train (and train+val for test evaluation)
    train_seen = train_df.groupby("user_id")["item_id"].apply(set).to_dict()
    train_val_seen = pd.concat([train_df, val_df]).groupby("user_id")["item_id"].apply(set).to_dict()
    val_truth = val_df.groupby("user_id")["item_id"].apply(set).to_dict()
    test_truth = test_df.groupby("user_id")["item_id"].apply(set).to_dict()

    all_items = set(train_df["item_id"].unique())
    item_pop = train_df["item_id"].value_counts().to_dict()
    test_users = list(test_truth.keys())

    # 1. Global Popularity Baseline
    logger.info("Fitting Global Popularity Baseline...")
    pop_model = PopularityRecommender().fit(train_df)
    pop_recs = {u: pop_model.recommend(train_val_seen.get(u, set()), k=20) for u in test_users}
    pop_metrics = evaluate_recommendations(pop_recs, test_truth, all_items, item_pop, ks=(10, 20))
    logger.info(f"Popularity -> {pop_metrics}")

    # 2. Item-Item Co-occurrence Baseline
    logger.info("Fitting Item-Item Co-occurrence Baseline...")
    cooc_model = ItemCooccurrenceRecommender().fit(train_df)
    cooc_recs = {u: cooc_model.recommend(u, train_val_seen.get(u, set()), k=20) for u in test_users}
    cooc_metrics = evaluate_recommendations(cooc_recs, test_truth, all_items, item_pop, ks=(10, 20))
    logger.info(f"Co-occurrence -> {cooc_metrics}")

    # 3. Stage 1 Retrieval: BPR Matrix Factorization
    logger.info("Training Stage 1 BPR-MF Retriever...")
    t0 = time.time()
    bpr_model = BPRRetriever(emb_dim=32, lr=0.01, reg=1e-4, epochs=10, batch_size=2048, seed=seed).fit(train_df)
    bpr_train_sec = round(time.time() - t0, 2)
    logger.info(f"BPR-MF trained in {bpr_train_sec}s.")

    bpr_recs = {}
    for u in test_users:
        cands = bpr_model.retrieve_candidates(u, train_val_seen.get(u, set()), top_k=100)
        bpr_recs[u] = [it for it, _ in cands]
    bpr_metrics = evaluate_recommendations(bpr_recs, test_truth, all_items, item_pop, ks=(10, 20))
    bpr_recall100 = float(np.mean([1.0 if len(set(bpr_recs[u]).intersection(test_truth[u])) > 0 else 0.0 for u in test_users]))
    bpr_metrics["recall@100"] = round(bpr_recall100, 5)
    logger.info(f"BPR-MF Retrieval -> {bpr_metrics}")

    # 4. Stage 2 Ranker: GBDT Reranker over Top-100 BPR Candidates
    logger.info("Building training data for Stage 2 Ranker from validation split...")
    ranker = Stage2Ranker(random_state=seed).fit_stats(train_df)

    # Sample up to 2500 validation users for fast ranker training
    rng = np.random.default_rng(seed)
    val_users = list(val_truth.keys())
    if len(val_users) > 2500:
        val_users = rng.choice(val_users, size=2500, replace=False).tolist()

    X_list, y_list = [], []
    for u in val_users:
        seen = train_seen.get(u, set())
        truth_items = val_truth[u]
        cands = bpr_model.retrieve_candidates(u, seen, top_k=100)
        # Ensure ground truth item is included for supervised training if missed by Stage 1
        cand_ids = {it for it, _ in cands}
        for t_it in truth_items:
            if t_it not in cand_ids and t_it in bpr_model.item_to_idx:
                all_s = bpr_model.get_all_item_scores(u)
                cands.append((t_it, float(all_s[bpr_model.item_to_idx[t_it]])))

        cooc_arr = cooc_model.score_user_items(u)
        cooc_map = {
            it: float(cooc_arr[cooc_model.item_to_idx[it]]) if it in cooc_model.item_to_idx else 0.0
            for it, _ in cands
        }
        feats = ranker.build_features(u, cands, cooc_map)
        labels = np.array([1 if it in truth_items else 0 for it, _ in cands], dtype=np.int32)
        X_list.append(feats)
        y_list.append(labels)

    X_train_rank = np.vstack(X_list)
    y_train_rank = np.concatenate(y_list)

    t0 = time.time()
    ranker.fit(X_train_rank, y_train_rank)
    ranker_train_sec = round(time.time() - t0, 2)
    logger.info(f"Stage 2 Ranker trained in {ranker_train_sec}s on {len(y_train_rank)} candidate pairs.")

    # Evaluate Two-Stage Pipeline on Test Users
    logger.info("Evaluating Two-Stage (BPR + GBDT Ranker) on test split...")
    two_stage_recs = {}
    for u in test_users:
        seen = train_val_seen.get(u, set())
        cands = bpr_model.retrieve_candidates(u, seen, top_k=100)
        cooc_arr = cooc_model.score_user_items(u)
        cooc_map = {
            it: float(cooc_arr[cooc_model.item_to_idx[it]]) if it in cooc_model.item_to_idx else 0.0
            for it, _ in cands
        }
        feats = ranker.build_features(u, cands, cooc_map)
        scores = ranker.predict_scores(feats)
        order = np.argsort(scores)[::-1]
        two_stage_recs[u] = [cands[idx][0] for idx in order[:20]]

    two_stage_metrics = evaluate_recommendations(two_stage_recs, test_truth, all_items, item_pop, ks=(10, 20))
    logger.info(f"Two-Stage (BPR + Ranker) -> {two_stage_metrics}")

    # Cold-start analysis: users with <= 4 train interactions vs >= 8 train interactions
    low_act_users = [u for u in test_users if len(train_seen.get(u, set())) <= 4]
    high_act_users = [u for u in test_users if len(train_seen.get(u, set())) >= 8]

    cold_start_analysis = {
        "low_activity_users_count": len(low_act_users),
        "high_activity_users_count": len(high_act_users),
        "two_stage_low_activity": evaluate_recommendations(
            {u: two_stage_recs[u] for u in low_act_users},
            {u: test_truth[u] for u in low_act_users},
            all_items, item_pop, ks=(10,)
        ) if low_act_users else {},
        "two_stage_high_activity": evaluate_recommendations(
            {u: two_stage_recs[u] for u in high_act_users},
            {u: test_truth[u] for u in high_act_users},
            all_items, item_pop, ks=(10,)
        ) if high_act_users else {},
    }

    # Save artifacts
    Path("models").mkdir(exist_ok=True)
    joblib.dump({
        "pop_model": pop_model,
        "cooc_model": cooc_model,
        "bpr_model": bpr_model,
        "ranker": ranker,
        "train_val_seen": train_val_seen,
    }, "models/recommender_bundle.joblib")

    results = {
        "dataset": summary,
        "training_time_seconds": {
            "bpr_mf": bpr_train_sec,
            "stage2_ranker": ranker_train_sec,
        },
        "models": {
            "global_popularity": pop_metrics,
            "item_cooccurrence": cooc_metrics,
            "stage1_bpr_mf": bpr_metrics,
            "two_stage_bpr_gbdt": two_stage_metrics,
        },
        "cold_start_slice": cold_start_analysis,
    }
    Path("results").mkdir(exist_ok=True)
    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved results to results/metrics.json and models/recommender_bundle.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(seed=args.seed)
