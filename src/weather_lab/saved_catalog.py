"""Shared discovery of the exact saved configurations displayed by Benchmark."""
from pathlib import Path

from weather_lab.common import read_json
from weather_lab.forecast_config import ForecastConfig, check


def saved_configurations(suite: str) -> dict[str, dict]:
    """Read exact saved configuration records, without loading predictions or running inference."""
    from weather_lab.development import location, saved_runs

    found, seen = {}, set()
    def priority(item):
        p = Path(item[1])
        complete_matrix = (p.parents[1] / "comparisons/provenance.json").is_file()
        return not complete_matrix, not p.is_relative_to(location())

    for label, path in sorted(saved_runs(suite), key=priority):
        p = Path(path)
        summary = p / "matrix_setup.json"
        rec = read_json(summary if summary.exists() else p / "run.json")
        c = rec["forecast_config"]
        digest = rec.get("run_json_sha256")
        if digest and digest in seen:
            continue  # the same immutable record may exist locally and on the bucket mount
        if c["step_hours"] == 1 and c["horizon_h"] == 48:
            if digest:
                seen.add(digest)
            found[path] = {"label": rec.get("configuration_id", label).replace("/", " · ").replace("-prediction", " prediction"),
                           "config": c, "summary": rec}
    from weather_lab.development import _evidence_catalog

    for item in _evidence_catalog(suite):
        path = str(item["path"])
        found[path] = {"label": item["label"], "config": item["config"], "summary": item["summary"]}
    labels = [r["label"] for r in found.values()]
    for path, record in found.items():
        if labels.count(record["label"]) > 1:
            record["label"] += f" · {Path(path).name}"
    return found



def configuration(record):
    """Reconstruct only an exact, version-compatible saved identity."""
    cfg = ForecastConfig.make(record["model"], record["conditioning"],
        {f["name"]: f["params"] for f in record["features"]},
        calendar=record["calendar"], context_days=record["context_days"], horizon_h=record["horizon_h"],
        targets=tuple(record["targets"]), step_hours=record["step_hours"],
        prediction_target=record["prediction_target"], retrieval_method=record.get("retrieval_method", "none"),
        retrieval_index=record.get("retrieval_index", ""), precision=record.get("precision", {}).get("policy", "native"))
    if cfg.as_dict() != record:
        raise ValueError("saved configuration/feature version no longer reproduces exactly")
    issues = check(cfg, max_horizon_h=48)
    if issues:
        raise ValueError("; ".join(i.text() for i in issues))
    return cfg
