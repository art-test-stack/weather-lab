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
        manifest = source.manifest
        normalized = {**rec, "run_id": model, "label": model, "source_suite": manifest["suite"],
            "source_sha256": {n: results._sha256(source.path / n) for n in ("manifest.json", "targets.parquet")},
            "systems": [{"id": "arome-raw"}, {"id": model}]}
        super().__init__(manifest["suite"], path, "saved joint-station study", normalized, manifest,
                         {"metrics_point": pd.DataFrame({"split": ["validation"]})})
        self.parent, self.reference, self.original_model, self.mapping = parent, source, original_model, mapping

    def targets(self):
        return self.reference.targets()

    def _mapped(self, frame):
        frame = frame.copy()
        frame["case_id"] = frame.case_id.map(lambda value: self.mapping.get(value, value))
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

        return self._mapped(results._parquet(self.reference.path / "arome_reference.parquet",
            (*POINT_COLUMNS, "arome_run", "arome_available_at"),
            (("case_id", "==", case_id), ("variable", "==", variable))))

    def case_availability(self):
        return self._mapped(super().case_availability())


def verified_joint(run):
    _verify_joint(run.path, run.parent, run.reference.path, run.suite)
    return run


@lru_cache(maxsize=12)
def _verify_joint(path, parent, source, suite):
    verify_run(path)
    Store.verify(source)
    joint_suite = read_json(parent / "manifest.json")["suite"]
    spec = yaml.safe_load((ROOT / "benchmarks/specs" / f"{joint_suite}.yaml").read_text())
    for name in ("manifest", "targets"):
        suffix = "json" if name == "manifest" else "parquet"
        if sha256_file(parent / f"{name}.{suffix}") != spec[f"{name}_sha256"]:
            raise ValueError(f"Joint study {name} differs from its frozen spec")


def joint_catalog(parent, source):
    """Normalize metadata in memory; saved prediction files are never rewritten."""
    manifest = read_json(parent / "manifest.json")
    mapping = {manifest["suite"] + c["case_id"][len(source.suite):]: c["case_id"]
               for c in source.manifest["cases"]}
    catalog = {}
    for path in sorted((parent / "runs").glob("*/run.json")):
        joint = read_json(path)
        baseline = ROOT / joint["independent_run"]
        if sha256_file(baseline / "run.json") != joint["independent_run_sha256"]:
            raise ValueError("Joint study's independent baseline provenance differs")
        model = f"joint/{joint['model']}/{joint['setup']}"
        run = JointRun(path.parent, parent, source, model, model, mapping)
        key = str(path.parent)
        catalog[key] = {"label": f"{joint['model']} · joint stations · {joint['setup']}", "config": run.run["forecast_config"],
            "saved_run": run, "summary": {"source_suite": source.suite, "configuration_id": model,
                "run_json_sha256": sha256_file(path)}}
    return catalog


def joint_matrix(parent, catalog):
    rec = read_json(parent / "comparisons/provenance.json")
    if sha256_file(parent / "comparisons/summary.csv") != rec["summary_sha256"]:
        raise ValueError("Joint summary checksum differs")
    # The support is pinned to the completed original matrix, not recomputed in the UI.
    config = read_json(parent / "plan.json")["config"]
    support_path = ROOT / config["reference_matrix"] / "comparisons/common_support.parquet"
    if sha256_file(support_path) != rec["reference_support_sha256"]:
        raise ValueError("Joint comparison support checksum differs")
    support = results._parquet(support_path)
    paths = {r["summary"]["configuration_id"]: key for key, r in catalog.items()}
    configurations = {r["summary"]["configuration_id"]: r["summary"] for r in catalog.values()}
    scores = pd.read_csv(parent / "comparisons/summary.csv", dtype={"station": str})
    return {"provenance": {"configurations": configurations}, "paths": paths, "support": support,
            "scores": scores[scores.model.isin(configurations)]}


def available(suite, run):
    studies = {"original": {"label": "Jan–Oct 2026", "suite": suite, "run": run}}
    config = yaml.safe_load((ROOT / "configs/hourly_matrix_post_benchmark_2026_v1.yaml").read_text())
    source_path = Store().root / "suites" / config["source_artifact"]
    if (source_path / "run.json").is_file():
        try:
            source = results.load_run(source_path)
        except (ValueError, KeyError, OSError) as exc:
            studies["later"] = {"label": "Later-date study · unavailable", "error": str(exc)}
            return studies
        catalog = results.saved_configurations(source.suite)
        studies["later"] = {"label": "27 Oct–6 Dec 2026", "suite": source.suite, "run": source, "catalog": catalog}
        parent = ROOT / "runs/joint-stations-post-benchmark-2026-v1"
        if (parent / "comparisons/provenance.json").is_file():
            try:
                joint = joint_catalog(parent, source)
                if not joint:
                    raise ValueError("No saved joint forecasts are installed")
                matrix = results.saved_matrix(source.suite, catalog)
                extra = joint_matrix(parent, joint)
                if matrix is None:
                    raise ValueError("Later-date frozen comparison is not installed")
                combined = {**matrix, "provenance": {**matrix["provenance"], "configurations": {
                    **matrix["provenance"]["configurations"], **extra["provenance"]["configurations"]}},
                    "paths": {**matrix["paths"], **extra["paths"]},
                    "scores": pd.concat([matrix["scores"], extra["scores"]], ignore_index=True)}
                studies["later"].update(catalog={**catalog, **joint}, saved_matrix=combined)
            except (ValueError, KeyError, OSError) as exc:
                studies["later"]["notice"] = f"Joint forecasts unavailable: {exc}"
    return studies


def build(suite, run, demo):
    import gradio as gr
    from weather_lab_app import benchmark, extended

    saved = available(suite, run)
    usable = {key: p for key, p in saved.items() if "error" not in p}
    for period in saved.values():
        if period.get("error"):
            gr.Markdown(f"Recent results unavailable: {period['error']}. Previous results remain available.")
    if len(usable) < 2:
        return benchmark.build(suite, run, demo)
    try:
        source, catalog, matrix = extended.make(usable)
    except (ValueError, KeyError, OSError) as exc:
        gr.Markdown(f"Recent results unavailable: {exc}. Showing the original Benchmark.")
        return benchmark.build(suite, run, demo)
    gr.Markdown("Original January–October forecasts **plus** the saved October–December continuation. "
                "Joint-station configurations have October–December coverage only.")
    return benchmark.build(source.suite, source, demo, catalog=catalog, saved_matrix=matrix)
