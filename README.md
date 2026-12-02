# Two-Stage Product Recommender (Retrieval + Ranking)

[![CI](https://github.com/sunbreather99/two-stage-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/sunbreather99/two-stage-recommender/actions/workflows/ci.yml)

An end-to-end, two-stage implicit-feedback product recommendation system built in Python/PyTorch/scikit-learn, mirroring modern e-commerce recommendation architecture: **Stage 1 fast candidate retrieval (BPR Matrix Factorization, top-100)** followed by **Stage 2 supervised reranking (Gradient Boosted Decision Trees)**, served via FastAPI and Docker.

---

## 1. Problem Statement

Given a user's historical implicit product interactions (clicks/purchases/reviews treated as binary positive feedback), recommend the top-$K$ unseen products the user is most likely to interact with next—while balancing **accuracy**, **catalogue coverage**, and **popularity bias**.

In production e-commerce (millions of SKUs), scoring every item with a feature-rich ranker per request is computationally infeasible. A **two-stage funnel** solves this:
1. **Retrieval (Stage 1):** Narrow $N$ items down to top-100 candidates using fast dot-product embeddings.
2. **Ranking (Stage 2):** Rerank those 100 candidates using richer user-item, recency, and popularity signals.

---

## 2. Dataset & Temporal Split

- **Dataset:** [Amazon Reviews 2023 (5-core Baby Products)](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- **License:** MIT / Academic Research (McAuley Lab, UCSD)
- **Download Script:** `python scripts/download_data.py --max-interactions 75000 --seed 42`
- **Sampled Subset (seed `42`):**
  - **Users:** `8,703` (active users with $\ge 5$ interactions)
  - **Items:** `9,857`
  - **Train:** `46,483` interactions
  - **Validation:** `8,703` interactions (used to generate Stage 2 ranker training pairs)
  - **Test:** `8,703` interactions

### Why Temporal Leave-Last-Out Split?
Randomly splitting interactions leaks future preferences into the past (e.g., training on a user's 2023 purchase to predict a 2021 purchase). Instead, we sort each user's history chronologically by `timestamp`:
- **Test:** Latest interaction ($t_{\max}$)
- **Validation:** Second-latest interaction ($t_{\max-1}$)
- **Train:** All interactions strictly prior to $t_{\max-1}$

Verified by `verify_temporal_split()` in `src/data/split.py` (`train_max <= val_ts <= test_ts` for all `8,703` users).

---

## 3. Approach

1. **Baselines:**
   - **Global Popularity:** Ranks unseen items by training interaction frequency.
   - **Item-Item Co-occurrence:** Sparse cosine-normalized co-occurrence matrix ($R^T R$) over user histories.
2. **Stage 1 Retrieval (`BPRRetriever`):**
   - PyTorch Matrix Factorization (`emb_dim=32`, item bias, L2 reg `1e-4`, `10` epochs, batch `2048`) trained with **Bayesian Personalized Ranking (BPR)** pairwise loss: $-\log \sigma(\hat{y}_{ui} - \hat{y}_{uj})$.
   - Retrieves top-100 unseen candidates per user (`76.75s` CPU training).
3. **Stage 2 Ranker (`Stage2Ranker`):**
   - `HistGradientBoostingClassifier` trained on `252,238` `(user, candidate_item)` pairs from the validation split (`6.04s` CPU training).
   - **8 Features:** `bpr_score`, `bpr_rank`, `cooc_score`, `item_pop_log`, `item_avg_rating`, `user_hist_len`, `user_avg_rating`, `user_recency_days`.

---

## 4. Results (`results/metrics.json`)

Reproduced via: `python scripts/train_pipeline.py --seed 42`

| Model | Recall@10 | NDCG@10 | MAP@10 | Coverage@10 | Mean Pop@10 | Recall@20 | NDCG@20 | MAP@20 | Coverage@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Popularity** | **0.02091** | **0.00897** | **0.00544** | 0.00142 | 123.36 | **0.03344** | **0.01211** | **0.00628** | 0.00264 |
| **Item-Item Co-occurrence** | 0.00184 | 0.00114 | 0.00092 | **0.94775** | 2.50 | 0.00414 | 0.00170 | 0.00107 | **0.99513** |
| **Stage 1: BPR-MF (Retrieval)** | 0.00942 | 0.00435 | 0.00283 | 0.19174 | 45.08 | 0.01563 | 0.00591 | 0.00326 | 0.27077 |
| **Stage 2: BPR-MF + GBDT Ranker** | **0.01436** | **0.00684** | **0.00459** | 0.22400 | 64.26 | **0.02218** | **0.00879** | **0.00512** | 0.31886 |

*Stage 1 Retrieval Recall@100:* `0.05079`.

### Key Takeaways & Popularity Bias Tradeoff
- **Two-Stage Lift:** Stage 2 GBDT reranking improves **Recall@10 by +52.4%** (`0.00942` $\to$ `0.01436`) and **NDCG@10 by +57.2%** (`0.00435` $\to$ `0.00684`) over Stage 1 BPR-MF alone.
- **Popularity Bias vs. Coverage:** Global Popularity achieves the highest raw Recall@10 (`0.02091`) because sparse e-commerce categories have strong head-item skew—but it recommends only **0.142%** of the catalog (`14` items out of `9,857`, mean popularity `123.36`). The Two-Stage model achieves **158x higher catalog coverage (`22.4%`)** while cutting popularity bias nearly in half (`64.26`).

### Cold-Start Slice Analysis
- **Low-activity users ($\le 4$ train items, `5,235` users):** `Recall@10 = 0.01528`, `NDCG@10 = 0.00769`, `Coverage@10 = 0.18768`.
- **High-activity users ($\ge 8$ train items, `1,495` users):** `Recall@10 = 0.01070`, `NDCG@10 = 0.00463`, `Coverage@10 = 0.11231`.
- **Unknown users (strict cold-start):** Handled in `/recommend/{user_id}` via `global_popularity_fallback`.

---

## 5. Error Analysis (5 Concrete Failure Modes)

1. **Stage 1 Retrieval Ceiling (`Recall@100 = 0.05079`):** ~94.9% of held-out test items are not in the top-100 BPR candidates, capping Stage 2's maximum possible recall. Adding a second retrieval source (e.g., popularity + item-KNN union) would raise the Stage 1 ceiling.
2. **Co-occurrence Long-Tail Noise:** Item-Item Co-occurrence gets `94.78%` coverage (`mean_rec_popularity@10 = 2.50`) but `0.00184` Recall@10 because dividing by $\sqrt{\text{degree}}$ over-boosts rare 2-interaction items.
3. **Head-Item Dominance in Sparse 5-Core Data:** With average ~5.3 train interactions per user across 9,857 items, collaborative signals are sparse, allowing Global Popularity (`0.02091`) to outperform pure ID-based CF.
4. **High-Activity User Drift:** Users with $\ge 8$ interactions have lower Recall@10 (`0.01070` vs `0.01528`) because baby-product needs change rapidly as a child grows (strollers $\to$ toddler toys), violating static preference assumptions.
5. **Missing Item Metadata:** Using interaction IDs only (`rating_only` 5-core) prevents content-based generalization across visually or textually similar items (e.g., same brand, different pack size).

---

## 6. Limitations & What I Would Do Next at Production Scale

- **Limitations:** Pure ID-based retrieval cannot generalize to new (zero-shot) items; offline leave-last-out does not capture position bias or slate-level diversity.
- **Production Next Steps:**
  1. **Multi-Source Retrieval:** Union candidates from a **Two-Tower DNN** (with item title/category embeddings for item cold-start), **Item-KNN**, and **Trending Popularity** using FAISS/ScaNN ANN search.
  2. **Sequence Modeling:** Replace static user embeddings with a lightweight **SASRec / GRU4Rec** session encoder to capture lifecycle transitions (newborn $\to$ toddler).
  3. **Diversity & Debiasing:** Apply Inverse Propensity Scoring (IPS) during training and Maximal Marginal Relevance (MMR) reranking to avoid redundant recommendations.

---

## 7. Quickstart & Serving

```bash
make data     # Download & split 5-core Baby Products (seed=42)
make train    # Train baselines, BPR-MF, and Stage 2 GBDT ranker
make test     # Run pytest unit tests
make serve    # Start FastAPI on port 8001
```

Endpoint: `GET /recommend/{user_id}?k=10` | Demo: `python scripts/demo_client.py`
