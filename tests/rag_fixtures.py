"""Frozen parent input for historical RAG tests."""
import numpy as np
import pandas as pd

from weather_lab.common import write_json
from weather_lab.rag.index import METHODS, embedding
from weather_lab.storage.artifacts import Store

PRODUCT = "meteofrance_arome_france"


def parent_index(tmp_path, kind):
    source = tmp_path / "parent-files"
    source.mkdir()
    origin = pd.Timestamp("2025-12-30T06:00Z")
    meta = {"version": 1, "kind": kind, "variables": ["t", "pmer"], "context_hours": 24,
            "query_hours": 6, "horizon_hours": 5, "observation_delay_hours": 3,
            "start": "2025-01-01T00:00Z", "end_exclusive": "2026-01-01T00:00Z",
            "scale": [2., 5.], "product": PRODUCT, "error_summary_horizon_hours": 2, "forecast_query_hours": 2,
            "retrieval": {"query_hours": 6, "forecast_query_hours": 2, "stride_hours": 1, "k": 1,
                          "scale_end_exclusive": "2026-01-01T00:00Z"},
            "configuration": {"retrieval": {"scale_end_exclusive": "2026-01-01T00:00Z"}}}
    row = {"station": "07149", "origin": origin, "payload_end": origin + pd.Timedelta(hours=2),
           "available_at": origin + pd.Timedelta(hours=5)}
    if kind == "weather":
        row["origin"] = origin - pd.Timedelta(hours=3)
    else:
        row.update(run=origin - pd.Timedelta(hours=3), forecast_available_at=origin - pd.Timedelta(hours=2),
                   mae_t=1., mae_pmer=1., bias_t=0., bias_pmer=0.)
    block = np.stack([10 + np.arange(29) / 10, 1000 + np.arange(29)]).astype(np.float32)
    np.save(source / "payload.npy", block[None], allow_pickle=False)
    for method in METHODS:
        vector = embedding(block[:, 18:24], np.array(meta["scale"], np.float32), method) if kind == "weather" else np.zeros(28, np.float32)
        np.save(source / f"vectors-{method}.npy", vector[None], allow_pickle=False)
    pd.DataFrame([row]).to_parquet(source / "windows.parquet", index=False)
    write_json(source / "index.json", meta)
    return Store(root=tmp_path / "active").put("indexes", source)
