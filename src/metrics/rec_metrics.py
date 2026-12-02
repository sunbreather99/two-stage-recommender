"""Recommendation evaluation metrics: Recall@K, NDCG@K, MAP@K, Coverage, Popularity Bias."""
from typing import Dict, List, Sequence, Set
import numpy as np


def recall_at_k(recommended: Sequence[str], ground_truth: Set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    hits = len(set(recommended[:k]).intersection(ground_truth))
    return float(hits / len(ground_truth))


def ndcg_at_k(recommended: Sequence[str], ground_truth: Set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    dcg = 0.0
    for idx, item in enumerate(recommended[:k]):
        if item in ground_truth:
            dcg += 1.0 / np.log2(idx + 2)
    ideal_hits = min(len(ground_truth), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


def map_at_k(recommended: Sequence[str], ground_truth: Set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for idx, item in enumerate(recommended[:k]):
        if item in ground_truth:
            hits += 1
            sum_prec += hits / (idx + 1)
    return float(sum_prec / min(len(ground_truth), k))


def evaluate_recommendations(
    user_recs: Dict[str, List[str]],
    user_truth: Dict[str, Set[str]],
    all_catalog_items: Set[str],
    item_popularity: Dict[str, int],
    ks: Sequence[int] = (10, 20),
) -> Dict[str, float]:
    """Compute Recall@K, NDCG@K, MAP@K, Catalogue Coverage, and Mean Popularity Bias."""
    metrics: Dict[str, float] = {}
    users = list(user_truth.keys())

    for k in ks:
        recalls, ndcgs, maps = [], [], []
        recommended_items_union: Set[str] = set()
        pop_counts: List[int] = []

        for u in users:
            recs = user_recs.get(u, [])
            truth = user_truth[u]
            recalls.append(recall_at_k(recs, truth, k))
            ndcgs.append(ndcg_at_k(recs, truth, k))
            maps.append(map_at_k(recs, truth, k))
            for item in recs[:k]:
                recommended_items_union.add(item)
                pop_counts.append(item_popularity.get(item, 0))

        metrics[f"recall@{k}"] = round(float(np.mean(recalls)), 5)
        metrics[f"ndcg@{k}"] = round(float(np.mean(ndcgs)), 5)
        metrics[f"map@{k}"] = round(float(np.mean(maps)), 5)
        metrics[f"coverage@{k}"] = round(float(len(recommended_items_union) / max(1, len(all_catalog_items))), 5)
        metrics[f"mean_rec_popularity@{k}"] = round(float(np.mean(pop_counts)) if pop_counts else 0.0, 2)

    return metrics
