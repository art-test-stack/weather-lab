from copy import deepcopy
from importlib.machinery import ModuleSpec

import pytest

from weather_lab import common
from weather_lab.evaluation import frozen as evaluate
from weather_lab.evaluation import matrix
from weather_lab.common import read_json, sha256_file, write_json
from weather_lab.forecast_config import ForecastConfig


def test_source_fingerprint_distinguishes_same_filename(tmp_path, monkeypatch):
    core = tmp_path / "src/weather_lab"
    monkeypatch.setattr(common, "__file__", str(core / "common.py"))
    for directory in ("evaluation", "rag"):
        path = core / directory / "cli.py"
        path.parent.mkdir(parents=True)
        path.write_text(directory)

    def locate(name):
        path = tmp_path / "src" / (name.replace(".", "/") + ".py")
        return ModuleSpec(name, loader=None, origin=str(path)) if path.exists() else None

    monkeypatch.setattr(common, "find_spec", locate)
    modules = ("evaluation.cli", "rag.cli")
    recorded = common.source_fingerprints(*modules)
    assert recorded["code_sha256_version"] == 2
    assert recorded["code_sha256"] == {
        f"src/weather_lab/{name.replace('.', '/')}.py": sha256_file(core / (name.replace(".", "/") + ".py"))
        for name in modules
    }
    assert common.source_fingerprints(*reversed(modules), *modules) == recorded
    with pytest.raises(ValueError, match="missing"):
        common.source_fingerprints("missing")


def test_matrix_execution_plan_requires_source_checkout(tmp_path, monkeypatch):
    (tmp_path / "uv.lock").touch()
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="source checkout"):
        matrix.plan({}, "cpu")


@pytest.fixture
def matrix_recipe(monkeypatch):
    cfg = ForecastConfig.make("Timestral-28M", targets=("t", "pmer"), step_hours=1)
    monkeypatch.setattr(matrix, "configurations", lambda config: [("raw", cfg)])
    monkeypatch.setattr(matrix, "_source_revision", lambda: "f" * 40)
    monkeypatch.setattr(matrix, "environment", lambda: {"torch": "test", "torch_threads": 4})
    monkeypatch.setattr(matrix, "version", lambda _: "test-version")
    monkeypatch.setattr(evaluate, "_timestral_commit", lambda: "test-commit")
    return {"matrix": "matrix", "suite": "suite", "source_artifact": "artifact",
            "saved_catalog": "source", "checkpoints": [cfg.model]}


def test_matrix_resume_checks_versioned_source_and_runtime(tmp_path, monkeypatch, matrix_recipe):
    actual = matrix.plan(matrix_recipe, "cpu")
    assert actual["code_sha256_version"] == 2
    assert actual["code_revision"] == "f" * 40
    assert actual["code_sha256"]["src/weather_lab/evaluation/catalog.py"] == sha256_file(
        common.ROOT / "src/weather_lab/evaluation/catalog.py"
    )
    assert all(path.startswith("src/") for path in actual["code_sha256"])
    assert "src/weather_lab/rag/evaluate.py" not in actual["code_sha256"]
    assert actual["runtime"]["timestral"] == "test-commit"

    frozen = tmp_path / "matrix_plan.json"
    monkeypatch.setattr(matrix, "completed", lambda *_: pytest.fail("Reached execution with a mismatched plan"))
    for key, path in (("runtime", "torch_threads"), ("code_sha256", "src/weather_lab/evaluation/matrix.py"),
                      ("checkpoints", "Timestral-28M"), ("configurations", "raw")):
        modified = deepcopy(actual)
        modified[key][path] = "changed"
        write_json(frozen, modified)
        before = frozen.read_bytes()
        with pytest.raises(ValueError, match="identical source, runtime and settings"):
            matrix.run(matrix_recipe, tmp_path)
        assert frozen.read_bytes() == before

    legacy = {key: value for key, value in actual.items() if key != "code_sha256_version"}
    legacy["code_sha256"] = {"local_benchmark.py": "a" * 64}
    write_json(frozen, legacy)
    with pytest.raises(ValueError, match="matching historical source checkout and runtime"):
        matrix.run(matrix_recipe, tmp_path)
    assert read_json(frozen) == legacy

    write_json(frozen, actual)
    before = frozen.read_bytes()

    class ExecutionReached(Exception):
        pass

    def stop_after_validation(*_, **kwargs):
        assert kwargs["plan_sha256"]
        raise ExecutionReached

    monkeypatch.setattr(matrix, "completed", stop_after_validation)
    with pytest.raises(ExecutionReached):
        matrix.run(matrix_recipe, tmp_path)
    assert frozen.read_bytes() == before


def test_matrix_wont_adopt_saved_runs_without_a_plan(tmp_path):
    write_json(tmp_path / "runs/r1/run.json", {})
    with pytest.raises(ValueError, match="without their original matrix plan"):
        matrix.run({}, tmp_path)
    assert not (tmp_path / "matrix_plan.json").exists()


def test_matrix_resume_rejects_same_config_from_another_plan(tmp_path, matrix_recipe):
    setup, cfg = matrix.configurations(matrix_recipe)[0]
    path = tmp_path / "runs/foreign"
    write_json(path / "run.json", {"source_suite": matrix_recipe["suite"], "forecast_config": cfg.as_dict(),
                                 "matrix_plan_sha256": "foreign", "files_sha256": {}})
    assert matrix.completed(tmp_path, matrix_recipe, [(setup, cfg)]) == {setup: path}
    with pytest.raises(ValueError, match="does not belong"):
        matrix.completed(tmp_path, matrix_recipe, [(setup, cfg)], plan_sha256="expected")
