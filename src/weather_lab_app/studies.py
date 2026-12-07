"""Read-only views of completed local studies; no inference, installation or publication."""
from functools import lru_cache

import pandas as pd
import yaml

from weather_lab.common import ROOT, read_json, sha256_file
from weather_lab.development import verify_run
from weather_lab.rag_store import Store
from weather_lab_app import results


class JointRun(results.Run):
    def __init__(self, path, parent, source, model, original_model, mapping):
        rec = read_json(path / "run.json")
        manifest = read_json(parent / "manifest.json")
        manifest["protocol"]["forecast"] = source.manifest["protocol"]["forecast"]
        normalized = {**rec, "run_id": model, "label": model, "source_suite": manifest["suite"],
            "source_sha256": {n: results._sha256(parent / n) for n in ("manifest.json", "targets.parquet")},
            "systems": [{"id": "arome-raw"}, {"id": model}]}
        super().__init__(manifest["suite"], path, "saved joint-station study", normalized, manifest,
                         {"metrics_point": pd.DataFrame({"split": ["validation"]})})
        self.parent, self.reference, self.original_model, self.mapping = parent, source, original_model, mapping

    def targets(self):
        return results._parquet(self.parent / "targets.parquet")

    def _mapped(self, frame):
        frame = frame.copy()
        frame["case_id"] = frame.case_id.map(self.mapping).fillna(frame.case_id)
        return frame

    def point_predictions(self, model, variable):
        from weather_lab.saved_results import POINT_COLUMNS

        if model == "arome-raw":
            return self._mapped(results._parquet(self.reference.path / "arome_reference.parquet", POINT_COLUMNS,
                                                (("variable", "==", variable),)))
        frame = self._mapped(results._parquet(self.path / "predictions.parquet", POINT_COLUMNS,
            (("model", "==", self.original_model), ("variable", "==", variable))))
        frame["model"] = model
        return frame

    def issued_reference(self, case_id, variable):
        from weather_lab.saved_results import POINT_COLUMNS

        original = next((old for old, new in self.mapping.items() if new == case_id), case_id)
        return self._mapped(results._parquet(self.reference.path / "arome_reference.parquet",
            (*POINT_COLUMNS, "arome_run", "arome_available_at"),
            (("case_id", "==", original), ("variable", "==", variable))))

    def case_availability(self):
        return self._mapped(super().case_availability())


def verified_joint(run):
    _verify_joint(run.path, run.parent, run.reference.path, run.suite)
    return run


@lru_cache(maxsize=12)
def _verify_joint(path, parent, source, suite):
    verify_run(path)
    Store.verify(source)
    spec = yaml.safe_load((ROOT / "benchmarks/specs" / f"{suite}.yaml").read_text())
    for name in ("manifest", "targets"):
        suffix = "json" if name == "manifest" else "parquet"
        if sha256_file(parent / f"{name}.{suffix}") != spec[f"{name}_sha256"]:
            raise ValueError(f"Joint study {name} differs from its frozen spec")


def joint_catalog(parent, source):
    """Normalize metadata in memory; saved prediction files are never rewritten."""
    manifest = read_json(parent / "manifest.json")
    mapping = {c["case_id"]: manifest["suite"] + c["case_id"][len(source.suite):]
               for c in source.manifest["cases"]}
    catalog = {}
    for path in sorted((parent / "runs").glob("*/run.json")):
        joint = read_json(path)
        baseline = ROOT / joint["independent_run"]
        if sha256_file(baseline / "run.json") != joint["independent_run_sha256"]:
            raise ValueError("Joint study's independent baseline provenance differs")
        old = read_json(baseline / "run.json")
        for grouping, actual, original in (("joint", path.parent, f"joint/{joint['model']}/{joint['setup']}"),
                                           ("separate", baseline, old["systems"][-1]["id"])):
            model = f"{grouping}/{joint['model']}/{joint['setup']}"
            run = JointRun(actual, parent, source, model, original, mapping)
            # Unique selection keys keep this view separate from the baseline's original suite.
            key = str(parent / "views" / grouping / path.parent.name)
            catalog[key] = {"label": model.replace("/", " · "), "config": run.run["forecast_config"],
                "saved_run": run, "summary": {"source_suite": manifest["suite"], "configuration_id": model,
                    "run_json_sha256": sha256_file(actual / "run.json")}}
    return catalog


def joint_matrix(parent, catalog):
    rec = read_json(parent / "comparisons/provenance.json")
    if sha256_file(parent / "comparisons/summary.csv") != rec["summary_sha256"]:
        raise ValueError("Joint summary checksum differs")
    reference = next(iter(catalog.values()))["saved_run"]
    # The support is pinned to the completed original matrix, not recomputed in the UI.
    config = read_json(parent / "plan.json")["config"]
    support_path = ROOT / config["reference_matrix"] / "comparisons/common_support.parquet"
    if sha256_file(support_path) != rec["reference_support_sha256"]:
        raise ValueError("Joint comparison support checksum differs")
    support = reference._mapped(results._parquet(support_path))
    paths = {r["summary"]["configuration_id"]: key for key, r in catalog.items()}
    configurations = {r["summary"]["configuration_id"]: r["summary"] for r in catalog.values()}
    return {"provenance": {"configurations": configurations}, "paths": paths, "support": support,
            "scores": pd.read_csv(parent / "comparisons/summary.csv", dtype={"station": str})}


def available(suite, run):
    studies = {"original": {"label": "Original 2026 Benchmark", "suite": suite, "run": run}}
    config = yaml.safe_load((ROOT / "configs/hourly_matrix_post_benchmark_2026_v1.yaml").read_text())
    source_path = Store().root / "suites" / config["source_artifact"]
    if (source_path / "run.json").is_file():
        try:
            source = results.load_run(source_path)
        except (ValueError, KeyError, OSError) as exc:
            studies["later"] = {"label": "Later-date study · unavailable", "error": str(exc)}
            return studies
        studies["later"] = {"label": "Later dates · 27 Oct–6 Dec · 39 configurations", "suite": source.suite, "run": source}
        parent = ROOT / "runs/joint-stations-post-benchmark-2026-v1"
        if (parent / "comparisons/provenance.json").is_file():
            try:
                catalog = joint_catalog(parent, source)
                if not catalog:
                    raise ValueError("No saved joint forecasts are installed")
                studies["joint"] = {"label": "Joint versus separate stations · same later dates", "suite": read_json(parent / "manifest.json")["suite"],
                    "run": next(iter(catalog.values()))["saved_run"], "catalog": catalog,
                    "saved_matrix": joint_matrix(parent, catalog)}
            except (ValueError, KeyError, OSError) as exc:
                studies["joint"] = {"label": "Joint-station study · unavailable", "error": str(exc)}
    return studies


def build(suite, run, demo):
    import gradio as gr
    from weather_lab_app import benchmark

    saved = available(suite, run)
    selector = gr.Dropdown([(s["label"], key) for key, s in saved.items()], value="original", label="Saved study")
    groups, panels = [], {}
    for key, record in saved.items():
        with gr.Group(visible=key == "original") as group:
            gr.Markdown(f"### {record['label']}\nSeparate saved study; results are never pooled across periods.")
            if "error" in record:
                gr.Markdown(f"Saved study unavailable: {record['error']}")
                panels[key] = None
            else:
                panels[key] = benchmark.build(record["suite"], record["run"], demo,
                    catalog=record.get("catalog"), saved_matrix=record.get("saved_matrix"),
                    autoload=key == "original", namespace="-" + key)
            groups.append(group)
    selector.input(lambda key: [gr.update(visible=key == value) for value in saved],
                   selector, groups, queue=False, show_progress="hidden")
    if len(saved) == 1:
        gr.Markdown("Later-date and joint studies are not installed here. This viewer only reads local saved artifacts.")
    return selector, panels
