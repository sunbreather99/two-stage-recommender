#!/usr/bin/env python3
"""Download and sample Amazon Reviews 2023 (5-core Baby Products) for implicit feedback."""
import argparse
import json
import logging
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src.data.split import leave_last_out_split, verify_temporal_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/benchmark/5core/rating_only/Baby_Products.csv"
SOURCE_URL = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
LICENSE = "MIT / Academic Research (McAuley Lab, UCSD)"


def download_and_prepare(max_interactions: int = 75000, seed: int = 42, output_dir: str = "data"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_csv = out_path / "raw_baby_products.csv"

    if not raw_csv.exists():
        logger.info(f"Downloading 5-core Baby Products from {DATA_URL}...")
        req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(raw_csv, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        logger.info(f"Downloaded to {raw_csv}")

    logger.info("Loading and sampling active users...")
    df = pd.read_csv(raw_csv)
    # Columns in rating_only 5core: user_id, parent_asin, rating, timestamp
    df = df.rename(columns={"parent_asin": "item_id"})
    df = df[["user_id", "item_id", "rating", "timestamp"]].dropna()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])

    # Deduplicate (user_id, item_id) keeping earliest interaction
    df = df.sort_values("timestamp").drop_duplicates(subset=["user_id", "item_id"], keep="first")

    # Filter users with >= 5 interactions, then sample users deterministically up to max_interactions
    u_counts = df.groupby("user_id")["item_id"].count()
    valid_users = u_counts[u_counts >= 5].index.tolist()
    rng = pd.Series(valid_users).sample(frac=1.0, random_state=seed).tolist()

    selected_users = []
    cum_count = 0
    u_count_dict = u_counts.to_dict()
    for u in rng:
        selected_users.append(u)
        cum_count += u_count_dict[u]
        if cum_count >= max_interactions:
            break

    sampled_df = df[df["user_id"].isin(selected_users)].copy()
    # Filter items appearing at least twice in sample to avoid dead-end items
    i_counts = sampled_df.groupby("item_id")["user_id"].count()
    valid_items = set(i_counts[i_counts >= 2].index)
    sampled_df = sampled_df[sampled_df["item_id"].isin(valid_items)].copy()

    train_df, val_df, test_df = leave_last_out_split(sampled_df)
    verify_temporal_split(train_df, val_df, test_df)

    train_df.to_parquet(out_path / "train.parquet", index=False)
    val_df.to_parquet(out_path / "val.parquet", index=False)
    test_df.to_parquet(out_path / "test.parquet", index=False)

    summary = {
        "dataset_name": "Amazon Reviews 2023 (5-core Baby Products)",
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "seed": seed,
        "split_strategy": "temporal_leave_last_out",
        "num_users": int(test_df["user_id"].nunique()),
        "num_items": int(train_df["item_id"].nunique()),
        "train_interactions": int(len(train_df)),
        "val_interactions": int(len(val_df)),
        "test_interactions": int(len(test_df)),
    }
    with open(out_path / "sample_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Prepared splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}, users={summary['num_users']}, items={summary['num_items']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-interactions", type=int, default=75000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="data")
    args = parser.parse_args()
    download_and_prepare(args.max_interactions, args.seed, args.output_dir)
