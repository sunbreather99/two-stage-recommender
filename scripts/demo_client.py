#!/usr/bin/env python3
"""Tiny demo script querying the FastAPI recommender service via TestClient or HTTP."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from fastapi.testclient import TestClient
from src.api.app import app

if __name__ == "__main__":
    client = TestClient(app)
    test_df = pd.read_parquet("data/test.parquet")
    sample_user = str(test_df["user_id"].iloc[0])

    print(f"1. Known user recommendation ({sample_user}):")
    r1 = client.get(f"/recommend/{sample_user}?k=5")
    print(r1.json())

    print("\n2. Cold-start unknown user recommendation:")
    r2 = client.get("/recommend/UNKNOWN_USER_XYZ?k=5")
    print(r2.json())
