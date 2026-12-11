from dataclasses import replace
import shutil

import numpy as np
import pandas as pd
import pytest

from weather_lab.common import ROOT, read_json, sha256_file
from weather_lab.data.inputs import hourly_inputs
from weather_lab.rag.growing import build, GrowingIndex, POLICY
from weather_lab.data.inputs import make_batch
from weather_lab.rag.index import load_index, METHODS
from weather_lab.storage.artifacts import Store
from rag_fixtures import parent_index, PRODUCT


def replay_frames():
    origin = pd.Timestamp("2026-01-03T12:00Z")
    times = pd.date_range(origin - pd.Timedelta(hours=30), origin + pd.Timedelta(hours=2), freq="h")
    obs = pd.DataFrame({"station": "07149", "time": times,
                        "t": np.r_[np.full(28, 100.), np.full(5, 11.)],
                        "pmer": np.r_[np.full(28, 500.), np.full(5, 1001.)],
                        "observation_version": np.repeat(["history-revision", "verification"], [28, 5])})
    runs = pd.date_range(origin - pd.Timedelta(hours=48), origin - pd.Timedelta(hours=3), freq="3h")
    issued = pd.DataFrame([
        {"station": "07149", "run": run, "available_at": run + pd.Timedelta(minutes=30),
         "valid_time": run + pd.Timedelta(hours=lead), "variable": variable, "value": value,
         "product": PRODUCT, "source_kind": "issued_run", "availability_basis": "actual_first_collection",
         "forecast_version": str(run)}
        for run in runs for lead in range(1, 49) for variable, value in [("t", 10.), ("pmer", 1000.)]
    ])
    return obs, issued


def shifted(batch, hours):
    delta = np.timedelta64(hours, "h")
    cases = batch.cases.copy()
    cases["origin"] += pd.Timedelta(hours=hours)
    return replace(batch, cases=cases, origins=batch.origins + delta, future_times=batch.future_times + delta)


@pytest.mark.parametrize("kind", ["weather", "arome_error"])
def test_growing_memory_preserves_rules_and_excludes_future_outcomes(tmp_path, kind, monkeypatch):
    parent_path = parent_index(tmp_path, kind)
    # Match the earliest new weather window's UTC hour, preserving a valid parent case.
    if kind == "weather":
        source = tmp_path / "adjusted-parent"
        shutil.copytree(parent_path, source)
        (source / "artifact.json").unlink()
        rows = pd.read_parquet(source / "windows.parquet")
        for column in ("origin", "payload_end", "available_at"):
            rows[column] += pd.Timedelta(hours=2)
        rows.to_parquet(source / "windows.parquet", index=False)
        parent_path = Store(root=tmp_path / "active").put("indexes", source)
    parent = load_index(parent_path)
    before = Store.verify(parent_path)
    obs, issued = replay_frames()
    destination = Store(root=tmp_path / "growing")
    path = build(obs, issued, parent_path, destination=destination)
    index = GrowingIndex(path, parent)
    with pytest.raises(ValueError, match="explicit Benchmark replay"):
        load_index(path)
    monkeypatch.setattr(Store, "get", lambda self, category, ident: parent_path)
    assert load_index(path, allow_growing=True).ident == index.ident
    assert len(index.windows) > len(parent.windows)
    assert index.meta["policy"] == POLICY
    evidence = index.meta["growing_evidence"]
    assert evidence["code_sha256_version"] == 2
    for name in ("rag/growing.py", "rag/arome_error.py", "rag/index.py", "data/inputs.py"):
        source = f"src/weather_lab/{name}"
        assert evidence["code_sha256"][source] == sha256_file(ROOT / source)
    assert index.meta["retrieval"] == parent.meta["retrieval"]
    np.testing.assert_array_equal(index.scale, parent.scale)
    np.testing.assert_array_equal(index.payload[:len(parent.windows)], parent.payload)
    for method in METHODS:
        np.testing.assert_array_equal(index.vectors[method][:len(parent.windows)], parent.vectors[method])
    assert Store.verify(parent_path) == before
    assert build(obs, issued, parent_path, destination=destination).name == path.name
    first = index.windows.iloc[len(parent.windows)]
    delay = parent.meta["observation_delay_hours"]
    decision = first.origin + pd.Timedelta(hours=delay if kind == "weather" else 0)
    case = pd.Series({"station": first.station, "origin": decision}, name="query")
    if kind == "weather":
        batch = hourly_inputs(obs, pd.DataFrame([{"case_id": case.name, **case.to_dict()}]),
            parent.meta["variables"], parent.meta["context_hours"], parent.meta["horizon_hours"] - delay, delay)
    else:
        issued = issued[issued.available_at.le(decision) & issued.run.le(decision)]
        batch, _ = make_batch(obs, issued, case, parent.meta["variables"], parent.meta["context_hours"],
            parent.meta["horizon_hours"] - delay, delay, parent.meta["product"])
    for method in METHODS:
        _, early = index.retrieve(batch, method, 1)
        assert early[0]["neighbors"][0]["row"] < len(parent.windows)
        future_query = shifted(batch, 24)
        _, late = index.retrieve(future_query, method, 1)
        assert late[0]["neighbors"][0]["row"] >= len(parent.windows)
        query_cutoff = pd.Timestamp(future_query.origins[0] if kind == "weather" else future_query.decision_origins[0], tz="UTC")
        assert all(pd.Timestamp(n["available_at"]) < query_cutoff for n in late[0]["neighbors"])
    if kind == "arome_error":
        delta = int((first.available_at - decision).total_seconds() // 3600)
        _, at_publication = index.retrieve(shifted(batch, delta), "shape", 1)
        assert at_publication[0]["neighbors"][0]["row"] < len(parent.windows)
        _, after_publication = index.retrieve(shifted(batch, delta + 1), "shape", 1)
        assert after_publication[0]["neighbors"][0]["row"] >= len(parent.windows)
    with pytest.raises(ValueError, match="parent identity"):
        GrowingIndex(path, type("WrongParent", (), {"ident": "wrong"})())
    assert read_json(path / "index.json")["source_records"]
