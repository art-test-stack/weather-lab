"""Join the published saved Benchmark segments at read time."""

import json
from pathlib import Path

import pandas as pd
import yaml

from weather_lab.common import ROOT, read_json, sha256_text
from weather_lab.evaluation.catalog import EVIDENCE_SUITES, _bucket_file, configuration, saved_configurations
from weather_lab.evaluation.saved_results import KEYS, POINT_COLUMNS
from weather_lab.models.registry import CHECKPOINTS
from weather_lab_app import results

HISTORICAL = "hourly-2026-v3"
SUITES = (HISTORICAL, *EVIDENCE_SUITES)
AROME_COLUMNS = (*POINT_COLUMNS, "arome_run", "arome_available_at")
PR4_EVIDENCE = "d4cf59585138a3e5e475134fbfa0ef0bf45807dfd48676b2d61df3396f5e52b4"


def source_identity(run):
    if "source_sha256" in run.run:
        return tuple(run.run["source_sha256"][name] for name in ("manifest.json", "targets.parquet"))
    return tuple(results._sha256(run.path / name) for name in ("manifest.json", "targets.parquet"))


def read_sources():
    sources, warnings = {}, []
    for suite in SUITES:
        try:
            run = results.RUNS.get(suite) if suite == HISTORICAL else results.evidence_anchor(suite)
            if run is None:
                raise ValueError("saved suite is unavailable")
            protocol = run.manifest["protocol"]
            forecast = protocol["forecast"]
            if (forecast["step_hours"], forecast["horizon_steps"], forecast["observation_delay_hours"],
                    protocol["variables"], protocol["product"]) != (1, 48, 3, ["t", "pmer"], "meteofrance_arome_france"):
                raise ValueError("forecast grid, variables, observation delay or weather product differs")
            stations = [(s["id"], s["lat"], s["lon"]) for s in run.stations()]
            cases = run.cases()
            if (not cases.origin.dt.year.eq(2026).all() or set(cases.split) != {"validation"}
                    or cases.duplicated(["station", "origin"]).any() or cases.case_id.duplicated().any()
                    or set(cases.station) != {sid for sid, _, _ in stations}):
                raise ValueError("unexpected saved case grid")
            if sources:
                previous = next(reversed(sources.values()))
                if (stations != [(s["id"], s["lat"], s["lon"]) for s in previous.stations()]
                        or cases.origin.min() <= previous.cases().origin.max()):
                    raise ValueError("station definitions differ or forecast origins overlap")
            sources[suite] = run
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            warnings.append(f"{suite}: {exc}")
    return sources, warnings


def catalogue(sources):
    extension_recipe = yaml.safe_load((ROOT / "configs/hourly_matrix_post_benchmark_2026_v1.yaml").read_text())
    parents = {child: parent for parent, child in extension_recipe["growing_indexes"].items()}
    original = set(extension_recipe["saved_run_sha256"])
    combined, warnings = {}, []
    for suite in sources:
        try:
            records = saved_configurations(suite)
        except (ValueError, OSError, RuntimeError) as exc:
            warnings.append(f"{suite}: {exc}")
            continue
        if suite == HISTORICAL:
            records = {p: r for p, r in records.items() if r["summary"].get("run_json_sha256") in original}
        for path, record in records.items():
            saved = record["config"]
            try:
                cfg = configuration(saved)
                signature = cfg.as_dict()
                if suite == EVIDENCE_SUITES[0] and cfg.retrieval_method != "none":
                    signature["retrieval_index"] = parents[cfg.retrieval_index]
            except (ValueError, KeyError) as exc:
                warnings.append(f"{suite} / {record['label']}: {exc}")
                continue
            key = sha256_text(json.dumps(signature, sort_keys=True))
            label = record["label"]
            if suite != HISTORICAL:
                features = ", ".join(f["name"] for f in saved["features"])
                label = " · ".join(filter(None, (cfg.model, cfg.prediction_target, cfg.conditioning,
                    "calendar" if cfg.calendar else "", features, f"{cfg.retrieval_method} retrieval"
                    if cfg.retrieval_method != "none" else "", cfg.precision)))
            entry = combined.setdefault(key, {"label": label, "config": signature,
                "summary": record["summary"], "parts": {}})
            if suite in entry["parts"]:
                raise ValueError(f"Multiple published runs have the same configuration in {suite}: {label}")
            entry["parts"][suite] = (Path(path), record)
    return combined, warnings


def verify_part(source, path, record):
    part = results.verified_run(path)
    receipt = part.run
    expected = CHECKPOINTS[record["config"]["model"]]
    source_manifest, _ = source_identity(source)
    if (receipt["forecast_config"] != record["config"] or receipt["source_suite"] != source.suite
            or source_identity(part) != source_identity(source)
            or receipt["archive_id"] != source.manifest["protocol"]["archive_id"]
            or part.manifest["source_manifest_sha256"] != source_manifest
            or part.manifest["cases"] != source.manifest["cases"]
            or receipt["checkpoint"] != {"repo": expected.repo, "revision": expected.revision, "sha256": expected.sha256}
            or results._sha256(path / "run.json") != record["summary"]["run_json_sha256"]
            or receipt["files_sha256"]["targets.parquet"] != results._sha256(source.path / "targets.parquet")):
        raise ValueError(f"Saved configuration, checkpoint or source provenance differs: {path.name}")
    return part


def continuation_matrix(source):
    """Read the three frozen continuation summaries from the published evidence."""
    from weather_lab.storage.locations import load_bootstrap_config

    prefix = f"evidence/pr4/v1/{PR4_EVIDENCE}"
    cache = results.ROOT / "data/cache/benchmark-evidence" / PR4_EVIDENCE
    mounts = load_bootstrap_config()["bootstrap"]["snapshot"].get("mounts") or {}
    manifest = read_json(_bucket_file({"path": "manifest.json", "sha256": PR4_EVIDENCE,
                                     "bucket_path": f"{prefix}/manifest.json"}, cache, mounts))
    entries = {item["path"]: item for item in manifest["files"]}
    directory = "runs/post-benchmark-2026-mps-batch8-v1/comparisons"
    paths = []
    for name in ("provenance.json", "shared_arome_metrics.csv", "common_support.parquet"):
        entry = entries[f"{directory}/{name}"]
        paths.append(_bucket_file({**entry, "bucket_path": entry.get("bucket_path") or
                                  f"{prefix}/{entry['bundle_path']}"}, cache, mounts))
    receipt, scores, support = results.read_matrix_files(*paths)
    spec = yaml.safe_load((ROOT / "benchmarks/specs/hourly-post-benchmark-2026-v1.yaml").read_text())
    if (receipt["suite"] != source.suite or receipt["source_artifact"] != spec["artifact_id"]
            or source_identity(source)[0] != spec["files_sha256"]["manifest.json"]):
        raise ValueError("Frozen continuation matrix belongs to a different source suite")
    return receipt, scores, support


def read_reference(source, available, catalogue, variable):
    if source.suite == HISTORICAL:
        path = source.path / "arome_reference.parquet"
        if results._sha256(path) != read_json(source.path / "artifact.json")["files_sha256"][path.name]:
            raise ValueError("Historical AROME reference checksum differs")
        return results._parquet(path, AROME_COLUMNS, (("variable", "==", variable),))
    candidate = next((p for p in available if "arome-raw" in p.models), None)
    if candidate is None:
        for record in catalogue.values():
            if source.suite not in record["parts"] or record["config"]["conditioning"] != "archived":
                continue
            path, receipt = record["parts"][source.suite]
            candidate = verify_part(source, path, receipt)
            break
    if candidate is None or "arome-raw" not in candidate.models:
        raise FileNotFoundError("Published issued AROME reference unavailable")
    return results._parquet(candidate.path / "predictions.parquet", AROME_COLUMNS,
                           (("model", "==", "arome-raw"), ("variable", "==", variable)))
