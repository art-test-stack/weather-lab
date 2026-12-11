"""Shared discovery of the exact saved configurations displayed by Benchmark."""
import os
from functools import lru_cache
from pathlib import Path

from weather_lab.common import ROOT, read_json, sha256_file, write_json
from weather_lab.forecast_config import ForecastConfig, check


EVIDENCE_RELEASE = "d8bcd2b9673460176c502104e376ea7df93f3346844465998676c5a4ebec7dec"
EVIDENCE_SUITES = ("hourly-post-benchmark-2026-v1", "hourly-december-week7-2026-v1")
EVIDENCE_PREFIX = f"evidence/benchmark-results/v1/{EVIDENCE_RELEASE}"


def _bucket_file(entry: dict, cache: Path, mounts: dict[str, str]) -> Path:
    """Resolve one immutable evidence object, preferring the attached bucket over a local cache."""
    from weather_lab.storage.locations import BUCKET_PREFIX, download, resolve_bucket

    bucket = "ai-testack/weather-lab-storage"
    remote = entry.get("bucket_path") or f"{EVIDENCE_PREFIX}/{entry['bundle_path']}"
    url = f"{BUCKET_PREFIX}{bucket}/{remote}"
    _, _, mounted = resolve_bucket(url, mounts)
    if mounted is not None:
        if sha256_file(mounted) != entry["sha256"]:
            raise ValueError(f"Published artifact checksum differs: {remote}")
        return mounted
    destination = cache / entry["sha256"] / Path(entry["path"]).name
    return download(url, destination, entry["sha256"], lambda *_: None, entry["path"], 0, 1, mounts)


@lru_cache(maxsize=2)
def _evidence_catalog(suite: str) -> list[dict]:
    """Read small catalogue metadata for the two published, app-compatible result suites."""
    if suite not in EVIDENCE_SUITES:
        return []
    from weather_lab.storage.locations import load_bootstrap_config

    mounts = load_bootstrap_config()["bootstrap"]["snapshot"].get("mounts") or {}
    cache = ROOT / "data/cache/benchmark-evidence" / EVIDENCE_RELEASE
    manifest_entry = {"path": "manifest.json", "bucket_path": f"{EVIDENCE_PREFIX}/manifest.json",
                      "sha256": EVIDENCE_RELEASE}
    release_path = _bucket_file(manifest_entry, cache, mounts)
    if sha256_file(release_path) != EVIDENCE_RELEASE:
        raise ValueError("Published benchmark catalogue checksum differs from its pinned identity")
    release = read_json(release_path)
    files = {item["path"]: item for item in release["files"]}
    found = []
    for descriptor in release["runs"].values():
        if descriptor.get("suite") != suite or descriptor.get("classification") != "development":
            continue
        outputs = [files[path] for path in descriptor["outputs"] if path in files]
        by_name = {Path(item["path"]).name: item for item in outputs}
        config_entry = by_name.get("forecast_config.json")
        run_entry = by_name.get("run.json")
        manifest_run = by_name.get("manifest.json")
        if not (config_entry and run_entry and manifest_run and "predictions.parquet" in by_name
                and "targets.parquet" in by_name):
            continue
        config = read_json(_bucket_file(config_entry, cache, mounts))
        if config.get("model") not in {"Timestral-28M", "Timestral-209M", "t0-gamma"}:
            continue
        run_path = cache / "runs" / suite / descriptor["run_id"]
        run_path.mkdir(parents=True, exist_ok=True)
        # A compact sidecar lets selected-run verification resolve every saved file lazily.
        write_json(run_path / ".evidence.json", {
            "suite": suite,
            "run_id": descriptor["run_id"],
            "outputs": outputs,
        })
        label = (f"{config['model']} · {config['prediction_target']} · {config['conditioning']} · "
                 f"{config['context_days']} d · {'calendar' if config['calendar'] else 'no calendar'} · "
                 f"{descriptor['run_id']}")
        found.append({"path": run_path, "label": label, "config": config,
                      "summary": {"source_suite": suite, "forecast_config": config,
                                  "run_id": descriptor["run_id"], "run_json_sha256": run_entry["sha256"],
                                  "manifest_sha256": manifest_run["sha256"]},
                      "descriptor": descriptor, "outputs": outputs})
    return sorted(found, key=lambda item: item["summary"]["run_id"])


def prepare_evidence_run(path: Path) -> None:
    """Link or cache a selected run's pinned objects in the ordinary run layout for existing readers."""
    sidecar = path / ".evidence.json"
    if not sidecar.exists():
        return
    from weather_lab.storage.locations import load_bootstrap_config

    record = read_json(sidecar)
    mounts = load_bootstrap_config()["bootstrap"]["snapshot"].get("mounts") or {}
    cache = ROOT / "data/cache/benchmark-evidence" / EVIDENCE_RELEASE
    for entry in record["outputs"]:
        name = Path(entry["path"]).name
        if Path(entry["path"]).parent.name != record["run_id"]:
            continue
        target = path / name
        source = _bucket_file(entry, cache, mounts)
        if target.is_symlink() and target.resolve() == source.resolve():
            continue
        target.unlink(missing_ok=True)
        target.symlink_to(source)


def location() -> Path:
    from weather_lab.storage.locations import load_bootstrap_config

    bootstrap = load_bootstrap_config()["bootstrap"]
    bucket = (bootstrap.get("caches", {}).get("predictions") or {}).get("bucket")
    mount = (bootstrap.get("snapshot", {}).get("mounts") or {}).get(bucket)
    if mount and Path(mount).is_dir() and os.access(mount, os.W_OK):
        return Path(mount) / "development-runs"
    return ROOT / "data/evidence/development-runs"


def verify_run(path):
    rec = read_json(path / "run.json")
    for name, digest in rec["files_sha256"].items():
        if Path(name).name != name or sha256_file(path / name) != digest:
            raise ValueError(f"saved run failed verification: {path / name}")
    return rec


def saved_runs(suite: str) -> list[tuple[str, str]]:
    runs = []
    # Local matrix outputs and explicitly published runs on the existing bucket mount.
    paths = set(location().glob("*/run.json")) | set((ROOT / "runs").glob("*/runs/*/run.json"))
    for p in sorted(paths, reverse=True):
        summary = p.parent / "matrix_setup.json"
        rec = read_json(summary if summary.exists() else p)
        if rec.get("source_suite") == suite:
            c = rec["forecast_config"]
            label = (f"{rec['created_at']} · {rec['configuration_id']}" if rec.get("configuration_id") else
                     f"{rec['created_at']} · {c['model']} · {c['prediction_target']} · {c['context_days']} d")
            if c.get("precision"):
                label += f" · {c['precision']['policy']}"
            runs.append((label, str(p.parent)))
    return runs


def saved_configurations(suite: str) -> dict[str, dict]:
    """Read exact saved configuration records, without loading predictions or running inference."""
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


def installed_runs() -> list[dict]:
    rows = []
    for source, base in (("local run", ROOT / "runs"), ("installed example", ROOT / "data" / "examples")):
        for p in sorted(base.glob("*/*/run.json")) + sorted(base.glob("*/run.json")):
            r = read_json(p)
            if (p.parent / "predictions.parquet").exists():
                rows.append({"suite": r["suite"], "run_id": r["run_id"], "systems": len(r["systems"]),
                             "source": source, "path": str(p.parent.relative_to(ROOT))})
    return rows
