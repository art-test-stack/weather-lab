"""Append saved forecast segments without rewriting either source archive."""
import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from weather_lab.common import ROOT, sha256_text
from weather_lab import extended_suite
from weather_lab_app import results


class Source(results.Run):
    def __init__(self, sources, config=None):
        self.sources = sources
        config = config or {"suite": "hourly-2026-extended-view-v1", "label": "January–December saved forecasts"}
        suite = config["suite"]
        manifest = extended_suite.manifest(config, [s.manifest for s in sources])
        if "sources" in config:
            extended_suite.verify_manifest(config, manifest)
        hashes = {name: sha256_text(json.dumps({s.suite: results._sha256(s.path / name) for s in sources}, sort_keys=True))
                  for name in ("manifest.json", "targets.parquet")}
        meta = {"run_id": suite, "label": "January–December saved forecasts", "source_suite": suite,
                "source_sha256": hashes, "systems": []}
        super().__init__(suite, sources[0].path, "appended saved results", meta, manifest,
                         {"metrics_point": pd.DataFrame({"split": sorted({c["split"] for c in manifest["cases"]})})})
        self._targets = None

    def targets(self):
        if self._targets is None:
            self._targets = pd.concat([s.targets() for s in self.sources], ignore_index=True)
        return self._targets

    def case_availability(self):
        return pd.concat([s.case_availability() for s in self.sources], ignore_index=True)


def recipe(config):
    # Growing retrieval data changes with the origin; all model/feature/retrieval rules stay pinned.
    return {k: v for k, v in config.items() if k != "retrieval_index"}


@lru_cache(maxsize=4)
def verify_source(path):
    from weather_lab.rag_store import Store
    Store.verify(path)


class Run(results.Run):
    def __init__(self, source, name, records):
        self.reference, self.records, self.parts = source, records, []
        config = records[0][1]["config"]
        if any(recipe(r["config"]) != recipe(config) for _, r in records):
            raise ValueError("Cannot append different model recipes under one configuration")
        first = records[0][1].get("saved_run")
        path = first.path if first is not None else Path(records[0][0])
        meta = {**source.run, "run_id": name, "forecast_config": config,
                "systems": [{"id": "arome-raw"}, {"id": name}]}
        super().__init__(source.suite, path, source.source, meta, source.manifest, source.tables)

    def verified(self):
        from weather_lab_app.studies import verified_joint

        if not self.parts:
            for source in self.reference.sources:
                verify_source(source.path)
            parts = []
            for path, record in self.records:
                part = verified_joint(record["saved_run"]) if "saved_run" in record else results.verified_run(Path(path))
                if part.run["forecast_config"] != record["config"]:
                    raise ValueError("Saved segment configuration differs from discovery")
                if part.run["source_suite"] != record["summary"]["source_suite"]:
                    raise ValueError("Saved segment suite differs from discovery")
                if "source_sha256" in part.run:
                    source = next(s for s in self.reference.sources if s.suite == part.run["source_suite"])
                    if any(part.run["source_sha256"][name] != results._sha256(source.path / name)
                           for name in ("manifest.json", "targets.parquet")):
                        raise ValueError("Saved segment refers to different cases or verification targets")
                digest = record["summary"].get("run_json_sha256")
                if digest and results._sha256(part.path / "run.json") != digest:
                    raise ValueError("Saved segment provenance checksum differs")
                parts.append(part)
            if any(p.run["checkpoint"] != parts[0].run["checkpoint"] for p in parts):
                raise ValueError("Cannot append forecasts from different checkpoints")
            self.run["checkpoint"] = parts[0].run["checkpoint"]
            self.parts = parts
        return self

    def targets(self):
        return self.reference.targets()

    def point_predictions(self, model, variable):
        from weather_lab.saved_results import POINT_COLUMNS

        if model == "arome-raw":
            frames = [results._parquet(s.path / "arome_reference.parquet", POINT_COLUMNS,
                       (("variable", "==", variable),)) for s in self.reference.sources]
        else:
            frames = [p.point_predictions(p.models[-1], variable) for p in self.verified().parts]
        return pd.concat(frames, ignore_index=True).assign(model=model)

    def issued_reference(self, case_id, variable):
        from weather_lab.saved_results import POINT_COLUMNS

        source = next(s for s in self.reference.sources if case_id in set(s.cases().case_id))
        return results._parquet(source.path / "arome_reference.parquet",
            (*POINT_COLUMNS, "arome_run", "arome_available_at"), (("case_id", "==", case_id), ("variable", "==", variable)))

    def case_availability(self):
        frames = [p.case_availability() for p in self.verified().parts]
        covered = set(pd.concat(frames, ignore_index=True).case_id)
        missing = self.cases().loc[lambda c: ~c.case_id.isin(covered), ["case_id", "station", "origin"]]
        frames.append(missing.assign(status="unavailable", reason="No saved forecast for this configuration and origin"))
        return pd.concat(frames, ignore_index=True)


def make(periods):
    config = yaml.safe_load(extended_suite.CONFIG.read_text())
    sources = [p["run"] for p in periods.values()]
    if [{"suite": s.suite, "artifact": s.path.name} for s in sources] != config["sources"]:
        raise ValueError("Extended view source identities differ from the pinned configuration")
    source = Source(sources, config)
    groups, matrices = {}, []
    expected_matrices = extended_suite.spec(config)["matrices"]
    for period in periods.values():
        found = period.get("catalog")
        found = results.saved_configurations(period["suite"]) if found is None else found
        matrix = period.get("saved_matrix") or results.saved_matrix(period["suite"], found)
        if matrix is not None:
            expected = expected_matrices[period["suite"]]
            if any(matrix["provenance"].get(key) != value for key, value in expected.items()):
                raise ValueError(f"{period['suite']} comparison differs from the frozen spec")
        for path, record in found.items():
            name = record["summary"].get("configuration_id", record["label"])
            if matrix is not None and record["config"].get("precision", {}).get("policy") == "bf16":
                if matrix["paths"].get(name) != path:
                    continue
            signature = json.dumps(recipe(record["config"]), sort_keys=True)
            groups.setdefault((name, signature), []).append((path, record))
        matrices.append(matrix)
    catalog, paths = {}, {}
    for (name, _), records in groups.items():
        policy = records[0][1]["config"].get("precision", {}).get("policy")
        identity = name if policy == "bf16" else f"{name}/{policy}"
        key = "appended/" + identity
        if key in catalog:
            raise ValueError(f"Multiple recipes use the saved configuration identity {identity}")
        run = Run(source, identity, records)
        label = records[0][1]["label"]
        if name.startswith("joint/"):
            label += " · Oct–Dec only"
        catalog[key] = {"label": label, "config": run.run["forecast_config"], "saved_run": run,
                        "summary": {"configuration_id": identity, "source_suite": source.suite}}
        paths[identity] = key
    matrix = None
    if all(m is not None for m in matrices):
        models = set.intersection(*(set(m["provenance"]["configurations"]) for m in matrices))
        scores = extended_suite.summarize(matrices, models)
        matrix = {"provenance": {"configurations": {m: {} for m in sorted(models)}},
                  "scores": scores, "support": pd.concat([m["support"] for m in matrices], ignore_index=True),
                  "paths": {m: paths.get(m) for m in models}}
    return source, catalog, matrix
