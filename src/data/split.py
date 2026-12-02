"""Temporal leave-last-out splitting and leakage verification."""
from typing import Tuple
import pandas as pd


def leave_last_out_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform strict temporal leave-last-out split per user.

    For each user with >= 4 interactions:
      - test: latest interaction (t_max)
      - val: second-latest interaction (t_{max-1})
      - train: all prior interactions
    """
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    user_counts = df.groupby("user_id")["item_id"].transform("count")
    df = df[user_counts >= 4].copy()

    # Rank from the end per user: 0 = latest (test), 1 = second-latest (val), >=2 = train
    df["rev_rank"] = df.groupby("user_id").cumcount(ascending=False)

    test_df = df[df["rev_rank"] == 0].drop(columns=["rev_rank"]).reset_index(drop=True)
    val_df = df[df["rev_rank"] == 1].drop(columns=["rev_rank"]).reset_index(drop=True)
    train_df = df[df["rev_rank"] >= 2].drop(columns=["rev_rank"]).reset_index(drop=True)

    return train_df, val_df, test_df


def verify_temporal_split(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> bool:
    """Verify no future-to-past leakage and exact 1 item per user in val/test."""
    train_max = train_df.groupby("user_id")["timestamp"].max()
    val_ts = val_df.set_index("user_id")["timestamp"]
    test_ts = test_df.set_index("user_id")["timestamp"]

    common = train_max.index.intersection(val_ts.index).intersection(test_ts.index)
    assert len(common) == len(val_ts) == len(test_ts), "User mismatch across splits"
    assert (train_max.loc[common] <= val_ts.loc[common]).all(), "Train timestamp > Val timestamp!"
    assert (val_ts.loc[common] <= test_ts.loc[common]).all(), "Val timestamp > Test timestamp!"
    return True
