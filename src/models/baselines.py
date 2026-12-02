"""Baseline recommenders: Global Popularity and Item-Item Co-occurrence."""
from typing import Dict, List, Set
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class PopularityRecommender:
    """Recommends globally most popular items not yet seen by the user."""

    def __init__(self):
        self.ranked_items: List[str] = []
        self.item_counts: Dict[str, int] = {}

    def fit(self, train_df: pd.DataFrame):
        counts = train_df["item_id"].value_counts()
        self.ranked_items = counts.index.tolist()
        self.item_counts = counts.to_dict()
        return self

    def recommend(self, seen_items: Set[str], k: int = 100) -> List[str]:
        recs = []
        for item in self.ranked_items:
            if item not in seen_items:
                recs.append(item)
                if len(recs) >= k:
                    break
        return recs


class ItemCooccurrenceRecommender:
    """Item-Item Cosine Co-occurrence collaborative filtering baseline."""

    def __init__(self):
        self.user_to_idx: Dict[str, int] = {}
        self.item_to_idx: Dict[str, int] = {}
        self.idx_to_item: List[str] = []
        self.sim_matrix: csr_matrix = None
        self.ui_matrix: csr_matrix = None

    def fit(self, train_df: pd.DataFrame):
        users = train_df["user_id"].unique().tolist()
        items = train_df["item_id"].unique().tolist()
        self.user_to_idx = {u: i for i, u in enumerate(users)}
        self.item_to_idx = {it: i for i, it in enumerate(items)}
        self.idx_to_item = items

        rows = train_df["user_id"].map(self.user_to_idx).values
        cols = train_df["item_id"].map(self.item_to_idx).values
        data = np.ones(len(train_df), dtype=np.float32)

        self.ui_matrix = csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
        # Item-item co-occurrence normalized by item sqrt degree (cosine-like)
        item_norms = np.sqrt(np.asarray(self.ui_matrix.sum(axis=0)).ravel()) + 1e-8
        normed = self.ui_matrix.multiply(1.0 / item_norms)
        self.sim_matrix = (normed.T @ normed).tocsr()
        self.sim_matrix.setdiag(0.0)
        return self

    def score_user_items(self, user_id: str) -> np.ndarray:
        if user_id not in self.user_to_idx:
            return np.zeros(len(self.idx_to_item), dtype=np.float32)
        u_vec = self.ui_matrix[self.user_to_idx[user_id]]
        scores = (u_vec @ self.sim_matrix).toarray().ravel()
        return scores

    def recommend(self, user_id: str, seen_items: Set[str], k: int = 100) -> List[str]:
        scores = self.score_user_items(user_id)
        for item in seen_items:
            if item in self.item_to_idx:
                scores[self.item_to_idx[item]] = -1e9
        top_idx = np.argpartition(scores, -min(k, len(scores)))[-min(k, len(scores)):]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [self.idx_to_item[i] for i in top_idx[:k]]
