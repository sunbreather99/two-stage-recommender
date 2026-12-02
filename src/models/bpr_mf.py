"""Stage 1 Retrieval: PyTorch Matrix Factorization with BPR Loss."""
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class BPRMatrixFactorization(nn.Module):
    """Matrix Factorization trained with Bayesian Personalized Ranking (BPR) loss."""

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 32):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.item_bias = nn.Embedding(num_items, 1)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, u_idx: torch.Tensor, i_idx: torch.Tensor) -> torch.Tensor:
        dot = (self.user_emb(u_idx) * self.item_emb(i_idx)).sum(dim=-1)
        return dot + self.item_bias(i_idx).squeeze(-1)


class BPRRetriever:
    """Trainer and top-K candidate retriever for BPR Matrix Factorization."""

    def __init__(self, emb_dim: int = 32, lr: float = 0.01, reg: float = 1e-4, epochs: int = 8, batch_size: int = 2048, seed: int = 42):
        self.emb_dim = emb_dim
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.user_to_idx: Dict[str, int] = {}
        self.item_to_idx: Dict[str, int] = {}
        self.idx_to_item: List[str] = []
        self.model: BPRMatrixFactorization = None

    def fit(self, train_df: pd.DataFrame):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        users = train_df["user_id"].unique().tolist()
        items = train_df["item_id"].unique().tolist()
        self.user_to_idx = {u: i for i, u in enumerate(users)}
        self.item_to_idx = {it: i for i, it in enumerate(items)}
        self.idx_to_item = items

        n_users, n_items = len(users), len(items)
        self.model = BPRMatrixFactorization(n_users, n_items, self.emb_dim)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        u_arr = train_df["user_id"].map(self.user_to_idx).values
        pos_arr = train_df["item_id"].map(self.item_to_idx).values
        n_interactions = len(u_arr)

        self.model.train()
        for epoch in range(self.epochs):
            perm = np.random.permutation(n_interactions)
            u_shuf = u_arr[perm]
            pos_shuf = pos_arr[perm]
            neg_shuf = np.random.randint(0, n_items, size=n_interactions)

            for start in range(0, n_interactions, self.batch_size):
                end = start + self.batch_size
                u_b = torch.tensor(u_shuf[start:end], dtype=torch.long)
                p_b = torch.tensor(pos_shuf[start:end], dtype=torch.long)
                n_b = torch.tensor(neg_shuf[start:end], dtype=torch.long)

                pos_scores = self.model(u_b, p_b)
                neg_scores = self.model(u_b, n_b)

                bpr_loss = -torch.nn.functional.logsigmoid(pos_scores - neg_scores).mean()
                l2_loss = self.reg * (
                    self.model.user_emb(u_b).pow(2).sum()
                    + self.model.item_emb(p_b).pow(2).sum()
                    + self.model.item_emb(n_b).pow(2).sum()
                ) / len(u_b)
                loss = bpr_loss + l2_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.model.eval()
        return self

    @torch.no_grad()
    def get_all_item_scores(self, user_id: str) -> np.ndarray:
        if user_id not in self.user_to_idx:
            return np.zeros(len(self.idx_to_item), dtype=np.float32)
        u_idx = torch.tensor([self.user_to_idx[user_id]], dtype=torch.long)
        u_vec = self.model.user_emb(u_idx)  # (1, D)
        scores = (u_vec @ self.model.item_emb.weight.T).squeeze(0) + self.model.item_bias.weight.squeeze(-1)
        return scores.numpy()

    def retrieve_candidates(self, user_id: str, seen_items: Set[str], top_k: int = 100) -> List[Tuple[str, float]]:
        scores = self.get_all_item_scores(user_id)
        for item in seen_items:
            if item in self.item_to_idx:
                scores[self.item_to_idx[item]] = -1e9
        k_actual = min(top_k, len(scores))
        top_idx = np.argpartition(scores, -k_actual)[-k_actual:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [(self.idx_to_item[i], float(scores[i])) for i in top_idx]
