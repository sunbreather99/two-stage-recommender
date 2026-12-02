"""Stage 2 Ranker: Gradient Boosted Reranker over Stage 1 Top-100 Candidates."""
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


class Stage2Ranker:
    """Reranks Stage 1 candidates using user, item, recency, and retrieval features."""

    FEATURE_NAMES = [
        "bpr_score",
        "bpr_rank",
        "cooc_score",
        "item_pop_log",
        "item_avg_rating",
        "user_hist_len",
        "user_avg_rating",
        "user_recency_days",
    ]

    def __init__(self, random_state: int = 42):
        self.clf = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.06,
            max_leaf_nodes=31,
            random_state=random_state,
        )
        self.item_pop: Dict[str, int] = {}
        self.item_avg_rating: Dict[str, float] = {}
        self.user_hist_len: Dict[str, int] = {}
        self.user_avg_rating: Dict[str, float] = {}
        self.user_recency_days: Dict[str, float] = {}

    def fit_stats(self, train_df: pd.DataFrame):
        max_ts = float(train_df["timestamp"].max())
        self.item_pop = train_df["item_id"].value_counts().to_dict()
        self.item_avg_rating = train_df.groupby("item_id")["rating"].mean().to_dict()
        self.user_hist_len = train_df.groupby("user_id")["item_id"].count().to_dict()
        self.user_avg_rating = train_df.groupby("user_id")["rating"].mean().to_dict()
        user_last_ts = train_df.groupby("user_id")["timestamp"].max().to_dict()
        # Convert ms or seconds to days
        scale = 86400000.0 if max_ts > 1e11 else 86400.0
        self.user_recency_days = {u: (max_ts - ts) / scale for u, ts in user_last_ts.items()}
        return self

    def build_features(
        self,
        user_id: str,
        candidates: List[Tuple[str, float]],
        cooc_scores_map: Dict[str, float],
    ) -> np.ndarray:
        u_len = float(self.user_hist_len.get(user_id, 0))
        u_rat = float(self.user_avg_rating.get(user_id, 4.0))
        u_rec = float(self.user_recency_days.get(user_id, 30.0))

        rows = []
        for rank_idx, (item_id, bpr_score) in enumerate(candidates):
            rows.append([
                bpr_score,
                float(rank_idx + 1),
                float(cooc_scores_map.get(item_id, 0.0)),
                float(np.log1p(self.item_pop.get(item_id, 0))),
                float(self.item_avg_rating.get(item_id, 4.0)),
                u_len,
                u_rat,
                u_rec,
            ])
        return np.array(rows, dtype=np.float32)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.clf.fit(X, y)
        return self

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)[:, 1]
