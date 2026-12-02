"""Unit tests for temporal split, recommendation metrics, and FastAPI app."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.data.split import leave_last_out_split, verify_temporal_split
from src.metrics.rec_metrics import recall_at_k, ndcg_at_k, map_at_k, evaluate_recommendations
from src.api.app import app


def test_leave_last_out_split_no_leakage():
    df = pd.DataFrame({
        "user_id": ["u1"] * 5 + ["u2"] * 4,
        "item_id": ["i1", "i2", "i3", "i4", "i5", "i1", "i2", "i3", "i4"],
        "rating": [5.0] * 9,
        "timestamp": [10, 20, 30, 40, 50, 100, 200, 300, 400],
    })
    train, val, test = leave_last_out_split(df)
    assert verify_temporal_split(train, val, test) is True
    assert test.set_index("user_id").loc["u1", "item_id"] == "i5"
    assert val.set_index("user_id").loc["u1", "item_id"] == "i4"
    assert len(train[train["user_id"] == "u1"]) == 3


def test_rec_metrics():
    recs = ["i1", "i2", "i3", "i4"]
    truth = {"i2", "i4"}
    assert np.isclose(recall_at_k(recs, truth, 2), 0.5)
    assert np.isclose(recall_at_k(recs, truth, 4), 1.0)
    assert ndcg_at_k(recs, truth, 4) > 0.5
    assert map_at_k(recs, truth, 4) > 0.4


def test_evaluate_recommendations_coverage_and_pop():
    user_recs = {"u1": ["i1", "i2"], "u2": ["i1", "i3"]}
    user_truth = {"u1": {"i2"}, "u2": {"i4"}}
    catalog = {"i1", "i2", "i3", "i4"}
    pop = {"i1": 100, "i2": 10, "i3": 5, "i4": 2}
    res = evaluate_recommendations(user_recs, user_truth, catalog, pop, ks=(2,))
    assert np.isclose(res["recall@2"], 0.5)
    assert np.isclose(res["coverage@2"], 0.75)
    assert res["mean_rec_popularity@2"] > 0


def test_api_health():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
