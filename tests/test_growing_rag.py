from dataclasses import replace
import shutil

import numpy as np
import pandas as pd
import pytest

from weather_lab import prospective
from weather_lab.common import read_json
from weather_lab.forecast import hourly_inputs
from weather_lab.growing_rag import build, GrowingIndex, POLICY
from weather_lab.rag_arome_error import make_batch
from weather_lab.rag_index import load_index, METHODS
from weather_lab.rag_store import Store
from test_rag_snapshot import parent_index, live_archive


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
    archive = live_archive(tmp_path, retrospective=True)
    destination = Store(root=tmp_path / "growing")
    path = build(archive, parent_path, destination=destination)
    index = GrowingIndex(path, parent)
    with pytest.raises(ValueError, match="explicit Benchmark replay"):
        load_index(path)
    monkeypatch.setattr(Store, "get", lambda self, category, ident: parent_path)
    assert load_index(path, allow_growing=True).ident == index.ident
    assert len(index.windows) > len(parent.windows)
    assert index.meta["policy"] == POLICY
    assert index.meta["retrieval"] == parent.meta["retrieval"]
    np.testing.assert_array_equal(index.scale, parent.scale)
    np.testing.assert_array_equal(index.payload[:len(parent.windows)], parent.payload)
    for method in METHODS:
        np.testing.assert_array_equal(index.vectors[method][:len(parent.windows)], parent.vectors[method])
    assert Store.verify(parent_path) == before
    assert build(archive, parent_path, destination=destination).name == path.name
    first = index.windows.iloc[len(parent.windows)]
    delay = parent.meta["observation_delay_hours"]
    decision = first.origin + pd.Timedelta(hours=delay if kind == "weather" else 0)
    obs = prospective.observation_frame(archive, replay=True)
    case = pd.Series({"station": first.station, "origin": decision}, name="query")
    if kind == "weather":
        batch = hourly_inputs(obs, pd.DataFrame([{"case_id": case.name, **case.to_dict()}]),
            parent.meta["variables"], parent.meta["context_hours"], parent.meta["horizon_hours"] - delay, delay)
    else:
        issued = prospective.forecast_frame(archive, decision, replay=True)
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


def test_growing_index_cannot_enter_live_or_unconditioned_inference():
    cfg = type("Config", (), {"retrieval_method": "none"})()
    with pytest.raises(ValueError, match="historical RAG replay"):
        prospective.predict_config(cfg, {}, None, "model", replay=True, growing_index=object())
    cfg.retrieval_method = "shape"
    with pytest.raises(ValueError, match="historical RAG replay"):
        prospective.predict_config(cfg, {}, None, "model", replay=False, growing_index=object())


def test_cli_keeps_fixed_and_growing_attempts_separate(tmp_path):
    from weather_lab.cli import main
    from weather_lab.prospective_store import Archive

    args = ["prospective", "infer", "--archive-root", str(tmp_path)]
    with pytest.raises(ValueError, match="local --retrospective"):
        main([*args, "--growing-rag"])
    archive = Archive(tmp_path)
    with archive.writer():
        archive.put("predictions", "existing", {"rows": []})
    with pytest.raises(ValueError, match="separate archive"):
        main([*args, "--growing-rag", "--retrospective"])
    with archive.writer():
        archive.put("status", "growing-indexes", {"policy": POLICY, "indexes": {}})
    with pytest.raises(ValueError, match="resume with --growing-rag"):
        main([*args, "--retrospective"])
