from dataclasses import replace
from types import SimpleNamespace

import gradio as gr
import pandas as pd
import pytest
import yaml

from weather_lab.common import sha256_file, write_json
from weather_lab.forecast_config import ForecastConfig
from weather_lab_app import benchmark, results, studies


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
    manifest = {"suite": "old", "cases": cases, "dataset": {"stations": [{"id": c["station"]} for c in cases]},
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
    assert len(rendered) == 23
    assert rendered[1].layout.xaxis.title.text == "hours ahead (H)"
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


def test_one_panel_period_edits_only_change_pending_controls(saved_study, monkeypatch):
    catalog, run = saved_study
    original = {"original/" + p: r for p, r in catalog.items() if "separate" in r["label"]}
    records = {key: {"label": key, "suite": run.suite, "run": run, "catalog": c}
               for key, c in (("original", original), ("later", catalog))}
    monkeypatch.setattr(studies, "available", lambda *a: records)
    read_saved = benchmark.read_saved
    monkeypatch.setattr(benchmark, "read_saved", lambda *a: pytest.fail("Switching studies read predictions"))
    with gr.Blocks() as demo:
        selector, panel = studies.build(run.suite, run, demo)
    assert selector.label == "Period"
    assert selector.value == "later"
    assert [value for _, value in selector.choices] == ["original", "later"]
    assert sum(c.get("props", {}).get("label") == "Saved configurations to compare"
               for c in demo.get_config_file()["components"]) == 1
    d = panel["initial"]["later"].copy()
    d["period"] = "original"
    updates = panel["change_period"](*[d[k] for k in benchmark.KEYS], None, {"busy": False})
    assert set(updates[0]["value"]) == set(original)
    assert updates[4] == gr.skip()  # frozen table and plots keep the applied period
    dep = next(d for d in demo.get_config_file()["dependencies"] if d["targets"] == [(selector._id, "input")])
    result_ids = {component._id for component in panel["render"][:-2]}
    assert not result_ids.intersection(dep["outputs"])
    mixed = {**panel["initial"]["later"], "selected": [*catalog, *original]}
    result, message = read_saved({"draft": mixed, "previous": None}, panel["catalog"])
    assert result is None and "cohort" in message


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
