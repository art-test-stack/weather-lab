"""Freeze the union of two saved hourly suites without running models."""
import json

import pandas as pd
import yaml

from weather_lab.common import ROOT, read_json, sha256_text, write_json

CONFIG = ROOT / "configs/hourly_2026_extended_view_v1.yaml"


def spec(config):
    return yaml.safe_load((ROOT / "benchmarks/specs" / f"{config['suite']}.yaml").read_text())


def verify_manifest(config, derived):
    expected = spec(config)
    payload = json.dumps(derived, indent=2, default=str, ensure_ascii=False) + "\n"
    if (sha256_text(payload) != expected["manifest_sha256"]
            or derived["protocol_sha256"] != expected["protocol_sha256"]):
        raise ValueError("Derived manifest differs from its frozen spec")


def manifest(config, segments):
    cases = pd.concat([pd.DataFrame(m["cases"]) for m in segments], ignore_index=True)
    cases["origin"] = pd.to_datetime(cases.origin, utc=True)
    if cases.duplicated(["station", "origin"]).any() or cases.case_id.duplicated().any():
        raise ValueError("Saved forecast segments overlap")
    first = segments[0]
    for other in segments[1:]:
        if (other["dataset"]["stations"] != first["dataset"]["stations"]
                or other["protocol"]["forecast"] != first["protocol"]["forecast"]
                or other["leads_h"] != first["leads_h"]):
            raise ValueError("Saved segments have different stations or forecast grids")
    protocol = {**config, "forecast": first["protocol"]["forecast"],
                "arome": "Genuine archived issued forecasts from the pinned source suites"}
    return {"suite": config["suite"], "label": config["label"], "protocol": protocol,
            "protocol_sha256": sha256_text(json.dumps(protocol, sort_keys=True)),
            "dataset": first["dataset"], "leads_h": first["leads_h"], "n_cases": len(cases),
            "n_eligible": int(cases.eligible.sum()),
            "cases": json.loads(cases.sort_values(["origin", "station"]).to_json(orient="records", date_format="iso"))}


def summarize(matrices, models):
    """Combine segment MAEs by pair count on the union of frozen support."""
    rows = pd.concat([m["scores"].loc[lambda r: r.model.isin(models | {"arome-raw", "persistence"})
                     & r.station.eq("ALL") & r.season.eq("ALL") & r.lead_h.isna()] for m in matrices], ignore_index=True)
    rows["total_error"] = rows.mae * rows.n
    scores = rows.groupby(["split", "model", "variable"], as_index=False).agg(
        total_error=("total_error", "sum"), n=("n", "sum"))
    scores["mae"] = scores.total_error / scores.n
    return scores.assign(station="ALL", season="ALL", lead_h=float("nan"))


def main():
    from weather_lab.rag_store import Store

    config = yaml.safe_load(CONFIG.read_text())
    store = Store()
    segments = []
    for source in config["sources"]:
        path = store.root / "suites" / source["artifact"]
        if Store.verify(path)["id"] != source["artifact"]:
            raise ValueError("Installed source differs from the frozen suite")
        segments.append(read_json(path / "manifest.json"))
    derived = manifest(config, segments)
    path = ROOT / config["manifest"]
    verify_manifest(config, derived)
    if path.exists() and read_json(path) != derived:
        raise ValueError("Derived manifest is frozen")
    if not path.exists():
        write_json(path, derived)
    print(path)


if __name__ == "__main__":
    main()
