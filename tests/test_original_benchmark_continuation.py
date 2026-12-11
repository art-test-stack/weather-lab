from dataclasses import replace

import pandas as pd
import pytest

from weather_lab.common import read_json, write_json
from weather_lab.forecast_config import ForecastConfig
from weather_lab.evaluation.hourly import prepare
from weather_lab.evaluation.matrix import configurations
from weather_lab.storage.artifacts import Store
from weather_lab.evaluation import catalog as saved_catalog


def test_original_hourly_builder_limits_new_window_without_changing_defaults(tmp_path):
    source = tmp_path / "archive-files"
    source.mkdir()
    times = pd.date_range("2025-12-31T00:00Z", "2026-01-03T06:00Z", freq="h")
    pd.DataFrame({"station": "07149", "time": times, "t": 10., "pmer": 1000.}).to_parquet(source / "observations.parquet")
    run = pd.Timestamp("2026-01-01", tz="UTC")
    pd.DataFrame([{"station": "07149", "run": run, "available_at": run + pd.Timedelta(hours=3),
        "valid_time": run + pd.Timedelta(hours=lead), "variable": variable, "value": value,
        "product": "meteofrance_arome_france", "source_kind": "issued_run", "availability_basis": "assumed_run_plus_3h"}
        for lead in range(72) for variable, value in [("t", 11.), ("pmer", 1001.)]]).to_parquet(source / "issued.parquet")
    write_json(source / "archive.json", {"fixture": True})
    store = Store(root=tmp_path / "store")
    archive = store.put("archives", source)
    config = {"suite": "hourly-fixture-v1", "manifest": "fixture", "archive_id": archive.name,
        "label": "Synthetic test fixture", "variables": ["t", "pmer"], "product": "meteofrance_arome_france",
        "stations": [{"id": "07149", "lat": 48.718, "lon": 2.397}]}
    old = prepare(config, store)
    bounded = prepare({**config, "suite": "bounded-fixture-v1", "origins_start": "2026-01-02T18:00Z",
        "origins_end": "2026-01-03T03:00Z"}, store)
    cases = read_json(bounded / "manifest.json")["cases"]
    assert len(cases) == 10  # every hour, including hours without a new issuance
    origins = pd.to_datetime([c["origin"] for c in cases], utc=True)
    assert origins.min() == pd.Timestamp("2026-01-02T18:00Z")
    assert origins.max() == pd.Timestamp("2026-01-03T03:00Z")
    old_origins = pd.to_datetime([c["origin"] for c in read_json(old / "manifest.json")["cases"]], utc=True)
    assert old_origins.min() == pd.Timestamp("2026-01-01T00:00Z")
    assert old_origins.max() == pd.Timestamp("2026-01-03T06:00Z")
    for name in ("targets.parquet", "arome_reference.parquet"):
        original = pd.read_parquet(old / name)
        new = pd.read_parquet(bounded / name)
        original["origin"] = original.get("origin", original.valid_time - pd.to_timedelta(original.lead_h, unit="h"))
        selected = original[original.origin.between(origins.min(), origins.max())]
        keys = ["variable", "valid_time", "lead_h"]
        value = "observed" if name.startswith("targets") else "point"
        pd.testing.assert_frame_equal(selected[keys + [value]].reset_index(drop=True), new[keys + [value]].reset_index(drop=True))


def test_original_matrix_reconstructs_only_saved_configurations(monkeypatch):
    parent, extension = "a" * 64, "b" * 64
    plain = ForecastConfig.make("Timestral-28M", targets=("t", "pmer"), step_hours=1)
    rag = replace(plain, retrieval_method="shape", retrieval_index=parent)
    monkeypatch.setattr(saved_catalog, "saved_configurations", lambda suite: {
        "first": {"label": "plain", "config": plain.as_dict()},
        "second": {"label": "rag", "config": rag.as_dict()}})
    actual = dict(configurations({"saved_catalog": "original", "growing_indexes": {parent: extension}}))
    assert actual["plain"] == plain
    assert actual["rag"] == replace(rag, retrieval_index=extension)


def test_original_matrix_pins_published_runs_and_refuses_missing_ones(monkeypatch):
    cfg = ForecastConfig.make("Timestral-28M", targets=("t", "pmer"), step_hours=1)
    monkeypatch.setattr(saved_catalog, "saved_configurations", lambda suite: {
        "published": {"label": "published", "config": cfg.as_dict(),
            "summary": {"run_json_sha256": "a" * 64, "configuration_id": "Timestral-28M/raw"}},
        "failed-attempt": {"label": "failed", "config": cfg.as_dict(), "summary": {}}})
    config = {"saved_catalog": "original", "saved_run_sha256": ["a" * 64]}
    assert configurations(config) == [("Timestral-28M/raw", cfg)]
    with pytest.raises(ValueError, match="not installed"):
        configurations({**config, "saved_run_sha256": ["b" * 64]})


def test_saved_catalog_configuration_rejects_different_feature_version():
    cfg = ForecastConfig.make("Timestral-28M", features=["solar"], targets=("t", "pmer"), step_hours=1)
    recorded = cfg.as_dict()
    assert saved_catalog.configuration(recorded) == cfg
    recorded["features"][0]["version"] += 1
    with pytest.raises(ValueError, match="feature version no longer reproduces exactly"):
        saved_catalog.configuration(recorded)
