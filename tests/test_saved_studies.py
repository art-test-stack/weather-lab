from dataclasses import replace
from types import SimpleNamespace
import json

import gradio as gr
import pandas as pd
import pytest
import yaml

from weather_lab.common import sha256_file, write_json
from weather_lab.forecast_config import ForecastConfig
from weather_lab.saved_results import matched
from weather_lab_app import benchmark, results, studies
from weather_lab_app import extended


@pytest.fixture
def saved_study(tmp_path, monkeypatch):
    monkeypatch.setattr(studies, "ROOT", tmp_path)
    source, parent, baseline = [tmp_path / name for name in ("source", "joint", "baseline")]
    joint = parent / "runs/Timestral-28M-arome"
    for path in (source, parent, baseline, joint):
        path.mkdir(parents=True, exist_ok=True)
    origin = pd.Timestamp("2026-11-05T03:00Z")
    cases = [{"case_id": f"old/{station}/origin", "station": station, "origin": origin.isoformat(),
              "eligible": True, "reason": "", "split": "validation", "season": "autumn"}
             for station in ("07149", "07630")]
    manifest = {"suite": "old", "cases": cases, "leads_h": list(range(1, 49)), "dataset": {"stations": [{"id": c["station"]} for c in cases]},
                "protocol": {"forecast": {"step_hours": 1, "horizon_steps": 48, "context_days": 30}}}
    write_json(source / "manifest.json", manifest)
    mapping = {c["case_id"]: c["case_id"].replace("old/", "new/") for c in cases}
    rows = pd.DataFrame([{**{k: c[k] for k in ("case_id", "station")}, "origin": origin,
        "valid_time": origin + pd.Timedelta(hours=lead), "lead_h": lead, "variable": variable,
        "observed": value} for c in cases for lead in range(1, 49) for variable, value in (("t", 10.), ("pmer", 1000.))])
    def predictions(path, model, error, mapped=False):
        frame = rows.drop(columns="observed").assign(model=model, point=rows.observed + error)
        if mapped:
            frame["case_id"] = frame.case_id.map(mapping)
        if model == "arome-raw":
            frame["arome_run"] = origin - pd.Timedelta(hours=3)
            frame["arome_available_at"] = origin
        frame.to_parquet(path, index=False)
    predictions(source / "arome_reference.parquet", "arome-raw", 2.)
    predictions(baseline / "predictions.parquet", "independent", 1.)
    predictions(joint / "predictions.parquet", "joint/Timestral-28M/arome", .5, True)
    cfg = ForecastConfig.make("Timestral-28M", "archived", targets=("t", "pmer"), step_hours=1)
    for path, model in ((baseline, "independent"), (joint, "joint/Timestral-28M/arome")):
        availability = pd.DataFrame(cases)[["case_id", "station"]].assign(status="available", reason="")
        if path == joint:
            availability["case_id"] = availability.case_id.map(mapping)
        availability.to_csv(path / "case_availability.csv", index=False)
        write_json(path / "run.json", {"forecast_config": (cfg if path == baseline else
            replace(cfg, targets=("07149/t", "07149/pmer", "07630/t", "07630/pmer"))).as_dict(),
            "model": "Timestral-28M", "setup": "arome", "checkpoint": {"revision": "pinned"},
            "systems": [{"id": model}], "independent_run": "baseline",
            "independent_run_sha256": sha256_file(baseline / "run.json") if path == joint else None,
            "files_sha256": {p.name: sha256_file(p) for p in path.iterdir()}})
    new_manifest = {**manifest, "suite": "new", "cases": [{**c, "case_id": mapping[c["case_id"]]} for c in cases]}
    write_json(parent / "manifest.json", new_manifest)
    targets = rows[["case_id", "variable", "lead_h", "valid_time", "observed"]].copy()
    targets.to_parquet(source / "targets.parquet", index=False)
    targets["case_id"] = targets.case_id.map(mapping)
    targets.to_parquet(parent / "targets.parquet", index=False)
    specs = tmp_path / "benchmarks/specs"
    specs.mkdir(parents=True)
    (specs / "new.yaml").write_text(yaml.safe_dump({"manifest_sha256": sha256_file(parent / "manifest.json"),
        "targets_sha256": sha256_file(parent / "targets.parquet")}))
    monkeypatch.setattr(studies.Store, "verify", lambda path: None)
    reference = results.Run("old", source, "fixture", {}, manifest)
    catalog = studies.joint_catalog(parent, reference)
    separate = studies.JointRun(baseline, parent, reference, "separate/Timestral-28M/arome", "independent", {})
    catalog[str(baseline)] = {"label": "Timestral-28M · separate stations · arome", "config": cfg.as_dict(),
        "saved_run": separate, "summary": {"source_suite": "old", "run_json_sha256": sha256_file(baseline / "run.json")}}
    return catalog, next(iter(catalog.values()))["saved_run"]


def test_joint_saved_view_preserves_stations_pairs_and_independent_predictions(saved_study):
    catalog, run = saved_study
    before = {p: sha256_file(p) for p in run.parent.parent.rglob("*.parquet")}
    d = benchmark.defaults(catalog, "validation")
    d["origin"] = run.cases().iloc[0].case_id
    applied, message = benchmark.read_saved({"draft": d, "previous": None}, catalog)
    assert applied is not None, message
    assert applied["support"]["observed_pairs"] == 96
    assert set(applied["cases"].station) == {"07149", "07630"}
    assert set(applied["cases"].case_id.str.split("/").str[0]) == {"old"}
    means = applied["rows"].groupby("model").abs_err.mean().to_dict()
    assert sorted(means.values()) == [.5, 1., 2.]
    assert not applied["inspection_error"]
    rendered = benchmark.render(applied)
    assert len(rendered) == 21
    assert rendered[1].layout.xaxis.title.text == "hours ahead (H)"
    for chart in (rendered[9], rendered[17]):
        assert [line.x0 for line in chart.layout.shapes] == ["2026-10-15"]
    assert not rendered[11].layout.shapes  # hour-of-day axis
    assert len(rendered[6].data) >= 3  # saved forecasts and measured verification
    assert before == {p: sha256_file(p) for p in before}
    foreign = dict(catalog)
    selected = list(foreign)[-1]
    foreign[selected] = {**foreign[selected], "summary": {**foreign[selected]["summary"], "source_suite": "other"}}
    invalid, message = benchmark.read_saved({"draft": d, "previous": None}, foreign)
    assert invalid is None and "suite" in message.lower()


def test_new_study_panels_only_run_on_explicit_button(saved_study, monkeypatch):
    catalog, run = saved_study
    monkeypatch.setattr(benchmark, "read_saved", lambda *a: pytest.fail("construction/edits read predictions"))
    with gr.Blocks() as demo:
        panel = benchmark.build("old", run, demo, catalog=catalog, autoload=False)
    deps = demo.get_config_file()["dependencies"]
    assert not any(event == "load" for dep in deps for _, event in dep["targets"])
    reader = next(dep for dep in deps if dep.get("trigger_after") is not None)
    trigger = deps[reader["trigger_after"]]
    assert trigger["targets"] == [(panel["run"]._id, "click")]
    assert panel["run"].interactive and panel["applied"].value is None



def test_missing_or_corrupt_later_artifacts_leave_original_available(saved_study, monkeypatch):
    _, run = saved_study
    root = run.parent.parent
    configs = root / "configs"
    configs.mkdir()
    (configs / "hourly_matrix_post_benchmark_2026_v1.yaml").write_text("source_artifact: fixture\n")
    monkeypatch.setattr(studies, "Store", lambda: SimpleNamespace(root=root / "store"))
    assert list(studies.available("old", run)) == ["original"]
    source = root / "store/suites/fixture"
    source.mkdir(parents=True)
    (source / "run.json").write_text("{}")
    def corrupt(*args):
        raise ValueError("corrupt saved artifact")
    monkeypatch.setattr(results, "load_run", corrupt)
    found = studies.available("old", run)
    assert found["original"]["run"] is run
    assert "corrupt saved artifact" in found["later"]["error"]


def test_extended_view_keeps_old_rows_appends_new_rows_and_marks_partial_coverage(saved_study, monkeypatch):
    catalog, joint = saved_study
    original = next(r for r in catalog.values() if "separate stations" in r["label"])
    first = joint.reference
    later_path = first.path.parent / "later-source"
    later_path.mkdir()
    offset = pd.Timedelta(days=31)
    def shift(frame):
        frame = frame.copy()
        frame["case_id"] = frame.case_id.str.replace("old/", "later/", regex=False)
        for column in ("origin", "valid_time", "arome_run", "arome_available_at"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column], utc=True) + offset
        return frame
    manifest = {**first.manifest, "suite": "later", "cases": shift(first.cases()).to_dict("records")}
    write_json(later_path / "manifest.json", manifest)
    for name in ("targets.parquet", "arome_reference.parquet"):
        shift(pd.read_parquet(first.path / name)).to_parquet(later_path / name, index=False)
    later = results.Run("later", later_path, "fixture", {}, manifest)
    baseline = first.path.parent / "later-baseline"
    baseline.mkdir()
    part = original["saved_run"]
    pred = shift(pd.read_parquet(part.path / "predictions.parquet"))
    pred["point"] += 1
    pred.to_parquet(baseline / "predictions.parquet", index=False)
    shift(pd.read_csv(part.path / "case_availability.csv")).to_csv(baseline / "case_availability.csv", index=False)
    record = json.loads((part.path / "run.json").read_text())
    record["files_sha256"] = {p.name: sha256_file(p) for p in baseline.iterdir()}
    write_json(baseline / "run.json", record)
    second = studies.JointRun(baseline, joint.parent, later, "separate", "independent", {})
    addition = {**original, "saved_run": second, "summary": {"source_suite": "later",
                "run_json_sha256": sha256_file(baseline / "run.json")}}
    source = extended.Source([first, later])
    before = {p: sha256_file(p) for p in first.path.parent.rglob("*.parquet")}
    records = [(str(part.path), original), (str(baseline), addition)]
    run = extended.Run(source, "configuration", records).verified()
    points = run.point_predictions("configuration", "t")
    old_points = part.point_predictions(part.models[-1], "t")
    pd.testing.assert_frame_equal(points[points.case_id.isin(old_points.case_id)].drop(columns="model").reset_index(drop=True),
                                  old_points.drop(columns="model").reset_index(drop=True))
    assert len(points) == 192 and points.origin.min() == first.cases().origin.min()
    assert points.origin.max() == later.cases().origin.max()
    rows, support = matched(
        {"model": points}, source.targets(), source.cases(), "t", split="validation")
    assert support["observed_pairs"] == 192 and rows.abs_err.mean() == 1.5
    assert set(run.issued_reference(later.cases().iloc[0].case_id, "t").case_id) == {later.cases().iloc[0].case_id}
    partial = extended.Run(source, "recent-only", records[1:])
    assert len(partial.point_predictions("recent-only", "t")) == 96
    assert partial.case_availability().status.value_counts().to_dict() == {"available": 2, "unavailable": 2}
    assert before == {p: sha256_file(p) for p in before}
    with pytest.raises(ValueError, match="overlap"):
        extended.Source([first, first])
    with pytest.raises(ValueError, match="recipes"):
        extended.Run(source, "changed", [records[0], ("changed", {**addition, "config": {**addition["config"], "context_days": 90}})])
    view_catalog = {"appended/configuration": {"label": "Existing configuration", "config": run.run["forecast_config"],
        "saved_run": run, "summary": {"configuration_id": "configuration", "source_suite": source.suite}}}
    monkeypatch.setattr(studies, "available", lambda *a: {"old": {"run": first}, "new": {"run": later}})
    monkeypatch.setattr(extended, "make", lambda *a: (source, view_catalog, None))
    with gr.Blocks() as demo:
        panel = studies.build("old", first, demo)
    props = [c["props"] for c in demo.get_config_file()["components"]]
    assert not any(p.get("label") in ("Period", "Saved study") for p in props)
    assert sum(p.get("label") == "Saved configurations to compare" for p in props) == 1
    assert len(panel["draft"][13].choices) == 2  # both original and recent origins in the same inspector
