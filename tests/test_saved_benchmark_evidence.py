from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from weather_lab.evaluation import catalog
from weather_lab.evaluation.saved_results import horizon
from weather_lab_app import benchmark


def test_horizon_table_reports_rmse_on_the_same_saved_support():
    rows = pd.DataFrame({
        "model": ["a", "a", "a", "a"],
        "lead_h": [1, 1, 2, 2],
        "abs_err": [3.0, 4.0, 0.0, 6.0],
        "case_id": ["x", "y", "x", "y"],
    })

    at_lead = horizon(rows).set_index(["model", "lead_h"])
    assert at_lead.loc[("a", 1), "mae"] == 3.5
    assert at_lead.loc[("a", 1), "rmse"] == np.sqrt(12.5)

    through_lead = horizon(rows, cumulative=True).set_index(["model", "lead_h"])
    assert through_lead.loc[("a", 2), "mae"] == 3.25
    assert through_lead.loc[("a", 2), "rmse"] == np.sqrt(15.25)


def test_cumulative_rmse_carries_across_leads_without_new_pairs():
    rows = pd.DataFrame({"model": ["a", "a"], "lead_h": [1, 3], "abs_err": [3.0, 4.0],
                         "case_id": ["x", "y"]})
    through = horizon(rows, cumulative=True).set_index(["model", "lead_h"])
    assert through.loc[("a", 1), "rmse"] == 3.0
    assert through.loc[("a", 2), "mae"] == 3.0
    assert through.loc[("a", 2), "rmse"] == 3.0
    assert through.loc[("a", 3), "rmse"] == np.sqrt(12.5)


def test_calendar_keeps_the_year_and_reports_common_support_even_when_empty():
    origin = pd.Timestamp("2026-04-02T00:00Z")
    rows = pd.DataFrame({"model": ["a", "arome-raw"], "case_id": ["x", "x"],
                         "variable": ["t", "t"], "lead_h": [1, 1], "origin": [origin, origin],
                         "valid_time": [origin + pd.Timedelta(hours=1)] * 2, "abs_err": [1., 2.]})
    draft = benchmark.defaults({}, "validation") | {"selected": ["a"]}
    applied = {"draft": draft, "rows": rows, "names": {"a": "A", "arome-raw": "AROME"}, "styles": {},
               "releases": {}, "checkpoint_names": {}}
    for data, expected in ((rows, 1), (rows.iloc[:0], 0)):
        _, daily, monthly, hourly, detail = benchmark.render_calendar({**applied, "rows": data})
        assert daily.layout.xaxis.range == (pd.Timestamp("2026-01-01T00:00Z"), pd.Timestamp("2026-12-31T00:00Z"))
        for trace in (*daily.data, *hourly.data):
            assert trace.connectgaps is False
            assert sum(row[0] for row in trace.customdata) == expected
            assert np.isfinite(trace.y).sum() == expected
        assert list(monthly.groupby("model")["Common observed pairs"].sum()) == [expected, expected]
        assert list(detail.groupby(["model", "period"])["Common observed pairs"].sum()) == [expected] * 6


def test_published_catalog_filters_suites_and_stages_only_selected_outputs(tmp_path, monkeypatch):
    source_files = {}
    descriptors = {}
    release = {"files": [], "runs": {}}
    for suite, run_id, model in (
        ("hourly-post-benchmark-2026-v1", "cont-a", "t0-gamma"),
        ("hourly-post-benchmark-2026-v1", "cont-b", "Timestral-28M"),
        ("hourly-december-week7-2026-v1", "week7", "Timestral-209M"),
        ("hourly-2026-v3", "chronos", "Chronos-3-Tiny"),
    ):
        base = f"runs/{run_id}"
        outputs = []
        for name in ("run.json", "manifest.json", "forecast_config.json", "predictions.parquet",
                     "targets.parquet", "case_availability.csv"):
            path = f"{base}/{name}"
            content = (json.dumps({"model": model, "conditioning": "archived", "arome_mode": "archived",
                                   "features": [], "calendar": True, "context_days": 30, "horizon_h": 48,
                                   "targets": ["t", "pmer"], "step_hours": 1,
                                   "prediction_target": "weather", "precision": {"policy": "bf16"}})
                       if name == "forecast_config.json" else name)
            file_path = tmp_path / run_id / name
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content)
            digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
            source_files[path] = file_path
            release["files"].append({"path": path, "sha256": digest, "bytes": file_path.stat().st_size,
                                     "bucket_path": f"fixture/{run_id}/{name}"})
            outputs.append(path)
        descriptors[run_id] = {"suite": suite, "run_id": run_id, "classification": "development",
                               "outputs": outputs}
    release["runs"] = descriptors
    manifest_path = tmp_path / "release.json"
    manifest_path.write_text(json.dumps(release, sort_keys=True))
    release_id = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    monkeypatch.setattr(catalog, "ROOT", tmp_path / "cache-root")
    monkeypatch.setattr(catalog, "EVIDENCE_RELEASE", release_id)
    monkeypatch.setattr(catalog, "EVIDENCE_PREFIX", f"evidence/{release_id}")
    monkeypatch.setattr(catalog, "_evidence_catalog", catalog._evidence_catalog.__wrapped__)

    def resolve(entry, cache, mounts):
        if entry.get("path") == "manifest.json":
            return manifest_path
        return source_files[entry["path"]]

    monkeypatch.setattr(catalog, "_bucket_file", resolve)
    continuation = catalog._evidence_catalog("hourly-post-benchmark-2026-v1")
    week7 = catalog._evidence_catalog("hourly-december-week7-2026-v1")

    assert [item["summary"]["run_id"] for item in continuation] == ["cont-a", "cont-b"]
    assert [item["summary"]["run_id"] for item in week7] == ["week7"]
    assert all("Chronos" not in item["config"]["model"] for item in continuation + week7)
    assert benchmark.defaults({str(item["path"]): item for item in week7}, "validation")["selected"] == [
        str(week7[0]["path"])]

    catalog.prepare_evidence_run(continuation[0]["path"])
    assert (continuation[0]["path"] / "run.json").is_symlink()
    assert (continuation[0]["path"] / "predictions.parquet").is_symlink()
