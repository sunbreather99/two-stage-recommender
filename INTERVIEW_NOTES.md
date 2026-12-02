# Interview Notes: Two-Stage Product Recommender

1. **Why use a two-stage architecture instead of a single model?**
   Scoring 10,000+ (or in production, 100M+) items with a feature-rich GBDT or neural ranker per request violates latency SLAs (<100ms). Stage 1 (BPR-MF) uses fast inner-product retrieval (O(D) per item, or sub-linear with FAISS) to narrow to 100 candidates; Stage 2 (GBDT) applies expensive cross-features only on those 100 items.

2. **Why did you use a temporal leave-last-out split instead of a random 80/20 split?**
   Random splits cause future-to-past data leakage—using a user's future purchase to predict an earlier one inflates offline metrics. Temporal leave-last-out (`train < val < test` by `timestamp`) mirrors production, where we only observe past behavior to predict the next action.

3. **Why train BPR-MF with BPR loss instead of MSE on ratings?**
   In implicit feedback, missing interactions are a mix of true negatives and unexposed positives, not explicit 0-ratings. BPR optimizes pairwise ordering ($\hat{y}_{ui} > \hat{y}_{uj}$), which directly aligns with ranking metrics (Recall@K, NDCG@K).

4. **Why did Global Popularity beat BPR-MF on raw Recall@10 (0.02091 vs 0.00942)?**
   In sparse e-commerce data (~5.3 train interactions/user across 9,857 items), head items account for a large share of interactions. However, Global Popularity only covers 0.14% of the catalog (14 items) and has `mean_rec_popularity@10 = 123.36`. Our Two-Stage model achieves 22.4% coverage (158x higher) while lifting Recall@10 by +52.4% over Stage 1 alone.

5. **How did you avoid data leakage when training the Stage 2 GBDT ranker?**
   Stage 1 (BPR-MF) and all item/user statistics (`item_pop`, `user_hist_len`, `cooc_score`) are fit strictly on `train_df`. The Stage 2 GBDT is then trained on `val_df` targets (the $t_{\max-1}$ interaction) and evaluated on `test_df` ($t_{\max}$).

6. **What does NDCG@10 measure compared to Recall@10?**
   Recall@10 is order-agnostic within the top 10 (whether the hit is at rank 1 or rank 10). NDCG@10 applies a logarithmic position discount ($1/\log_2(\text{rank}+1)$), rewarding models that place the relevant item at the very top of the slate.

7. **Why did Item-Item Co-occurrence have 94.8% coverage but 0.00184 Recall@10?**
   Dividing co-occurrence counts by $\sqrt{\text{degree}}$ over-amplified noisy co-occurrences among rare long-tail items (`mean_rec_popularity@10 = 2.50`). Adding popularity shrinkage (e.g., $\sqrt{\text{degree}} + \lambda$) would fix this.

8. **Why do high-activity users ($\ge 8$ items) have lower Recall@10 (0.01070) than low-activity users (0.01528)?**
   In Baby Products, user needs evolve over time (newborn essentials $\to$ feeding $\to$ toddler gear). High-activity users span longer time windows, so static BPR embeddings average over outdated preferences—a classic motivation for sequential recommenders (SASRec).

9. **How do you handle cold-start users and cold-start items?**
   For unknown users in `GET /recommend/{user_id}`, the API falls back to `global_popularity_fallback` (`is_cold_start=True`). For cold-start items in production, I would replace pure ID embeddings with a Two-Tower model that encodes item text/category metadata.

10. **What was the main bottleneck you hit and how did you fix it?**
    Calling `HistGradientBoostingClassifier.predict_proba` inside a per-user Python loop for 8,703 users took >8 minutes due to per-call dispatch overhead. Batching all 870,300 candidate rows into a single `np.vstack` call reduced Stage 2 test inference to a few seconds.
