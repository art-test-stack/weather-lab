"""Joint-station inference with existing checkpoints, adapters and numerical scorer."""
from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
import fcntl
import json
import tempfile
import time

import numpy as np
import pandas as pd
import yaml

from weather_lab import development, models
from weather_lab.arome_inputs import AromeInputs
from weather_lab.common import ROOT, environment, git_revision, now_utc, read_json, sha256_file, sha256_text, write_json
from weather_lab.forecast import ForecastBatch, QUANTILE_LEVELS, qcol
from weather_lab.forecast_config import build_adapter
from weather_lab.hourly_benchmark import inputs
from weather_lab.predcache import make_key
from weather_lab.prospective import configuration
from weather_lab.rag_store import Store
from weather_lab.scoring import score
from weather_lab.suite import cases_from_manifest

CONFIG = ROOT / "configs/joint_stations_post_benchmark_2026_v1.yaml"
STATIONS = ("07149", "07630")
VARIABLES = ("t", "pmer")
KEYS = ["case_id", "variable", "lead_h"]


def joint_inputs(obs, issued, cases, cfg, stations=STATIONS):
    """Four unique native channels; every channel retains its own issued vintage."""
    if (set(stations) != set(STATIONS) or len(stations) != 2 or tuple(cfg.targets) != VARIABLES
            or cfg.prediction_target != "weather" or cfg.retrieval_method != "none" or cfg.feature_names):
        raise ValueError("joint experiment supports the declared two stations and raw/AROME direct targets only")
    if len(cases) != 2 or set(cases.station) != set(stations) or cases.station.duplicated().any():
        raise ValueError("one case from each station is required")
    if pd.to_datetime(cases.origin, utc=True).nunique() != 1:
        raise ValueError("joint stations must share one forecast origin")
    singles = []
    for station in stations:
        case = cases[cases.station.eq(station)].iloc[0].copy()
        case.name = case.case_id
        relevant = None if issued is None else issued[issued.station.eq(station)
            & issued.available_at.le(case.origin)
            & issued.valid_time.ge(case.origin - pd.Timedelta(days=cfg.context_days, hours=3))]
        batch = inputs(obs[obs.station.eq(station)], relevant, case, cfg)
        if not np.isfinite(batch.history[0, :, -1]).all():
            raise ValueError(f"latest delayed observation missing at {station}")
        if not np.isfinite(batch.history).any(axis=-1).all():
            raise ValueError(f"observed history entirely missing at {station}")
        singles.append(batch)
    first = singles[0]
    if any(not np.array_equal(b.origins, first.origins) or not np.array_equal(b.future_times, first.future_times)
           for b in singles[1:]):
        raise ValueError("joint station time axes differ")
    channels = [f"{station}/{variable}" for station in stations for variable in cfg.targets]
    named = None
    if cfg.conditioning == "archived":
        if any(b.arome_inputs is None for b in singles):
            raise ValueError("joint AROME conditioning requires named vintage provenance")
        named = AromeInputs(**{f.name: tuple(channels) if f.name == "fields" else
            np.concatenate([getattr(b.arome_inputs, f.name) for b in singles], axis=1) for f in fields(AromeInputs)})
        runs = named.future_run[np.isfinite(named.future)]
        if len(np.unique(runs)) != 1:
            raise ValueError("joint AROME horizon must use one issued run across both stations")
    elif cfg.conditioning != "none":
        raise ValueError("unsupported joint conditioning")
    # The first real station anchors calendar metadata only; exported targets keep
    # both real station IDs and their original physical-variable names.
    group = first.cases[["case_id", "station", "origin"]].copy()
    group["case_id"] = "joint/" + "+".join(stations) + "/" + pd.Timestamp(group.iloc[0].origin).isoformat()
    batch = replace(first, cases=group, variables=channels,
        history=np.concatenate([b.history for b in singles], axis=1),
        arome=None if named is None else named.future, arome_inputs=named,
        arome_history=None, arome_history_run=None, arome_history_lead_h=None)
    return batch, singles


def station_frames(result, singles, suite):
    """Use the ordinary exporter after decoding native channels into station targets."""
    frames = []
    expected = [f"{b.cases.iloc[0].station}/{v}" for b in singles for v in b.variables]
    if result.variables != expected:
        raise ValueError("joint output channel order differs from its declared stations")
    offset = 0
    for single in singles:
        sl = slice(offset, offset + len(single.variables))
        output = ForecastBatch(result.model, result.revision, result.output, single.variables,
            result.point[:, sl], quantiles=None if result.quantiles is None else result.quantiles[:, sl],
            quantile_levels=result.quantile_levels,
            members=None if result.members is None else result.members[:, sl], info=result.info)
        output.validate(single)
        frames.append(output.to_frame(single, suite))
        offset = sl.stop
    return pd.concat(frames, ignore_index=True)


def run(config, out, device="mps", smoke=False):
    import torch

    if (tuple(config["stations"]) != STATIONS or tuple(config["variables"]) != VARIABLES
            or config["setups"] != ["raw", "arome"] or config["observation_delay_hours"] != 3
            or config["models"] != ["Timestral-28M", "Timestral-209M", "t0-gamma"]):
        raise ValueError("joint protocol differs from its declared stations, targets, setups or checkpoints")
    if device != "mps" or not torch.backends.mps.is_available():
        raise ValueError("this comparison requires the original MPS backend; no CPU fallback")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run(config, out, device, smoke)


def _run(config, out, device, smoke):
    source = Store().get("suites", config["source_artifact"])
    reference = ROOT / config["reference_matrix"]
    comparison = read_json(reference / "comparisons/provenance.json")
    if comparison["source_artifact"] != source.name:
        raise ValueError("independent reference matrix uses another dataset")
    manifest = read_json(source / "manifest.json")
    original_cases = cases_from_manifest(manifest)
    mapping = {cid: config["suite"] + cid[len(manifest["suite"]):] for cid in original_cases.case_id}
    cases = original_cases.copy()
    cases["source_case_id"], cases["case_id"] = cases.case_id, cases.case_id.map(mapping)
    group_ok = cases.groupby("origin").apply(lambda g: len(g) == 2 and set(g.station) == set(STATIONS)
                                             and g.eligible.all()).to_dict()
    cases["source_eligible"] = cases.eligible
    cases["eligible"] = cases.origin.map(group_ok)
    cases.loc[~cases.eligible, "reason"] = "joint station counterpart missing or ineligible"
    targets = pd.read_parquet(source / "targets.parquet")
    targets["case_id"] = targets.case_id.map(mapping)
    obs = pd.read_parquet(source / "observation_windows.parquet")
    issued = pd.read_parquet(source / "arome_station_extract.parquet")
    checkpoints = {m: {k: getattr(models.CHECKPOINTS[m], k) for k in ("repo", "revision", "sha256")}
                   for m in config["models"]}
    code = {n: sha256_file(Path(__file__).with_name(n)) for n in (
        "joint_stations.py", "forecast.py", "forecast_config.py", "t0_adapter.py", "features.py",
        "development.py", "hourly_benchmark.py", "arome_inputs.py", "precision.py", "models.py", "scoring.py")}
    plan = {"config": config, "device": device, "batch_size": 8, "smoke": smoke,
            "checkpoints": checkpoints, "code_sha256": code, "runtime": environment(),
            "reference_provenance_sha256": sha256_file(reference / "comparisons/provenance.json")}
    frozen = out / "plan.json"
    if frozen.exists() and read_json(frozen) != plan:
        raise ValueError("joint experiment plan is frozen; choose a new version for changed inputs or code")
    if not frozen.exists():
        write_json(frozen, plan)
        protocol = {"joint_station_version": 1, **config, "builder_sha256": code["joint_stations.py"]}
        derived = {**{k: v for k, v in manifest.items() if k not in ("created_at", "protocol_sha256")},
            "source_created_at": manifest.get("created_at"), "suite": config["suite"], "label": config["label"],
            "protocol": protocol, "protocol_sha256": sha256_text(json.dumps(protocol, sort_keys=True)),
            "cases": json.loads(cases.to_json(orient="records", date_format="iso")),
            "n_cases": len(cases), "n_eligible": int(cases.eligible.sum())}
        write_json(out / "manifest.json", derived)
        targets.to_parquet(out / "targets.parquet", index=False)
    if not smoke:
        canonical = ROOT / config["manifest"]
        derived = read_json(out / "manifest.json")
        spec_path = ROOT / "benchmarks/specs" / (canonical.stem + ".yaml")
        if spec_path.exists():
            spec = yaml.safe_load(spec_path.read_text())
            if (sha256_file(out / "manifest.json") != spec["manifest_sha256"]
                    or sha256_file(out / "targets.parquet") != spec["targets_sha256"]):
                raise ValueError("joint manifest/targets differ from the committed frozen spec")
        if canonical.exists() and read_json(canonical) != derived:
            raise ValueError("joint manifest is frozen; change the suite version")
        if not canonical.exists():
            write_json(canonical, derived)
    setup_paths = []
    number = 0
    for model in config["models"]:
        models.prefetch(models.CHECKPOINTS[model], allow_download=False)
        for setup, reference_setup in (("raw", "raw"), ("arome", "archived-arome")):
            number += 1
            directory = out / "runs" / f"{model}-{setup}"
            if (directory / "run.json").exists():
                development.verify_run(directory)
                setup_paths.append(directory)
                print(f"[{number}/6] Reused {model}/{setup}", flush=True)
                continue
            ref = comparison["configurations"][f"{model}/{reference_setup}"]
            path = reference / "runs" / ref["run_id"]
            if sha256_file(path / "run.json") != ref["run_json_sha256"]:
                raise ValueError("independent reference provenance differs")
            record = read_json(path / "run.json")
            if record["checkpoint"] != checkpoints[model]:
                raise ValueError("independent checkpoint differs from the joint checkpoint")
            cfg = configuration(record["forecast_config"])
            if cfg.context_days != config["context_days"] or cfg.horizon_h != config["horizon_h"] or cfg.precision != config["precision"]:
                raise ValueError("joint parameters differ from the independent reference")
            channels = tuple(f"{s}/{v}" for s in STATIONS for v in VARIABLES)
            native = replace(cfg, targets=channels)
            model_id = f"joint/{model}/{setup}"
            adapter = build_adapter(native, model_id, arome_fields=list(channels) if setup == "arome" else [])
            adapter.device = device
            pending, predictions, availability, info, fingerprints = [], [], [], {}, {}
            started = time.monotonic()
            started_at = now_utc()
            def flush():
                if not pending:
                    return
                outputs = development.predict_cases(adapter, [p[0] for p in pending], batch_size=8)
                for (batch, singles), (result, reason) in zip(pending, outputs):
                    for j, single in enumerate(singles):
                        expected = len(single.variables) * cfg.horizon_h
                        predicted_count = (0 if result is None else int(np.isfinite(
                            result.point[0, j * 2:j * 2 + 2, :][:, batch.lead_hours[0] > 0]).sum()))
                        status = ("failed" if result is None else "available" if predicted_count == expected
                                  else "partial" if predicted_count else "unavailable")
                        availability.append({"case_id": single.cases.iloc[0].case_id, "station": single.cases.iloc[0].station,
                            "origin": str(single.cases.iloc[0].origin), "status": status, "reason": reason,
                            "expected": expected, "predicted": predicted_count})
                    if result is not None:
                        predictions.append(station_frames(result, singles, config["suite"]))
                        details = {"channels": batch.variables,
                            "decision_cutoff": str(batch.cases.iloc[0].origin),
                            "history_cutoff": str(pd.Timestamp(batch.origins[0], tz="UTC")),
                            "station_case_ids": {str(s.cases.iloc[0].station): str(s.cases.iloc[0].case_id) for s in singles}}
                        if batch.arome_inputs is not None:
                            details["issued_runs"] = [str(x) for x in np.unique(batch.arome_inputs.future_run)]
                            details["issued_availability"] = [str(x) for x in np.unique(batch.arome_inputs.future_available_at)]
                        info[batch.cases.iloc[0].case_id] = {**result.info, "joint_inputs": details}
                pending.clear()
            successes = 0
            groups = list(cases.groupby("origin", sort=True))
            print(f"[{number}/6] {model}/{setup}: joint 4-channel forecast on {device}", flush=True)
            for i, (origin, group) in enumerate(groups, 1):
                try:
                    if not group.eligible.all() or len(group) != 2:
                        raise ValueError("joint counterpart missing or ineligible")
                    batch, singles = joint_inputs(obs, issued, group, cfg)
                    context, known, *_ = adapter.build_inputs(batch)
                    fingerprints[batch.cases.iloc[0].case_id] = make_key(
                        {"config": native.as_dict(), "checkpoint": checkpoints[model], "origin": str(origin)},
                        {"context": context, "known": known, "origins": batch.origins, "future_times": batch.future_times})
                    pending.append((batch, singles))
                    successes += 1
                except (ValueError, KeyError) as exc:
                    for row in group.itertuples():
                        availability.append({"case_id": row.case_id, "station": row.station, "origin": str(origin),
                            "status": "unavailable", "reason": str(exc)})
                if len(pending) == 8: flush()
                if i % 40 == 0:
                    print(f"  {model}/{setup}: {i}/{len(groups)} hourly origins", flush=True)
                if smoke and successes == 8: break
            flush()
            if not predictions:
                failures = out / "failures"
                failures.mkdir(exist_ok=True)
                pd.DataFrame(availability).to_csv(failures / f"{model}-{setup}.csv", index=False)
                raise ValueError("no joint predictions succeeded; inspect the saved failures before continuing")
            predicted = pd.concat(predictions, ignore_index=True)
            skeleton = targets.merge(cases[["case_id", "station", "origin"]], on="case_id")
            skeleton = skeleton.assign(suite=config["suite"], model=model_id, model_revision=models.CHECKPOINTS[model].revision,
                output_type="quantiles", point=np.nan)
            for q in QUANTILE_LEVELS: skeleton[qcol(q)] = np.nan
            missing = ~pd.MultiIndex.from_frame(skeleton[KEYS]).isin(pd.MultiIndex.from_frame(predicted[KEYS]))
            predicted = pd.concat([predicted, skeleton[missing].drop(columns="observed")], ignore_index=True)
            for name in ("point", *[qcol(q) for q in QUANTILE_LEVELS]): predicted[name] = predicted[name].astype(np.float32)
            directory.parent.mkdir(parents=True, exist_ok=True)
            temp_root = ROOT / ".tmp/codex/joint-stations"
            temp_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
                stage = Path(tmp) / "run"
                stage.mkdir()
                predicted.to_parquet(stage / "predictions.parquet", index=False)
                pd.DataFrame(availability).to_csv(stage / "case_availability.csv", index=False)
                write_json(stage / "run.json", {"suite": config["suite"], "source_suite": config["suite"],
                    "source_artifact": source.name, "joint_station_experiment": True, "model": model, "setup": setup,
                    "forecast_config": native.as_dict(), "base_forecast_config": cfg.as_dict(),
                    "checkpoint": checkpoints[model], "channels": list(channels), "case_info": info,
                    "input_sha256": fingerprints, "code_revision": git_revision(), "code_sha256": code,
                    "started_at": started_at, "finished_at": now_utc(),
                    "elapsed_s": round(time.monotonic() - started, 3), "independent_run": str(path.relative_to(ROOT)),
                    "independent_run_sha256": ref["run_json_sha256"],
                    "files_sha256": {p.name: sha256_file(p) for p in stage.iterdir()}})
                stage.rename(directory)
            setup_paths.append(directory)
            print(f"  Saved {model}/{setup}: {len(info)} joint origins", flush=True)
    models.MODELS.release()
    if not smoke:
        compare(config, out, source, cases, targets, setup_paths, mapping)
    return setup_paths


def compare(config, out, source, cases, targets, paths, mapping):
    """Original scorer; all joint/separate systems share the original matrix's pairs."""
    reference = ROOT / config["reference_matrix"]
    original_support = pd.read_parquet(reference / "comparisons/common_support.parquet")
    original_support["case_id"] = original_support.case_id.map(mapping)
    allowed = pd.MultiIndex.from_frame(original_support[KEYS])
    frames = []
    for path in paths:
        rec = read_json(path / "run.json")
        development.verify_run(path)
        joint = pd.read_parquet(path / "predictions.parquet")
        base = ROOT / rec["independent_run"]
        old = read_json(base / "run.json")
        if sha256_file(base / "predictions.parquet") != old["files_sha256"]["predictions.parquet"]:
            raise ValueError("independent saved predictions differ")
        independent = pd.read_parquet(base / "predictions.parquet")
        independent = independent[independent.model.eq(old["systems"][-1]["id"])].copy()
        independent["case_id"] = independent.case_id.map(mapping)
        independent["model"] = f"separate/{rec['model']}/{rec['setup']}"
        independent["suite"] = config["suite"]
        frames.extend([joint, independent])
    for name in ("predictions.parquet", "arome_reference.parquet"):
        reference_rows = pd.read_parquet(source / name)
        reference_rows["case_id"] = reference_rows.case_id.map(mapping)
        frames.append(reference_rows)
    predictions = pd.concat(frames, ignore_index=True)
    predictions = predictions[pd.MultiIndex.from_frame(predictions[KEYS]).isin(allowed)]
    destination = out / "comparisons"
    destination.mkdir(exist_ok=True)
    tables = score(predictions, targets, cases, {}, [6, 24, 48])
    for name, table in tables.items(): table.to_csv(destination / f"{name}.csv", index=False)
    global_rows = tables["metrics_point"]
    global_rows = global_rows[global_rows.station.eq("ALL") & global_rows.season.eq("ALL") & global_rows.lead_h.isna()].copy()
    global_rows["grouping"] = global_rows.model.str.split("/").str[0]
    global_rows.to_csv(destination / "summary.csv", index=False)
    def paired_rows(group):
        rows = global_rows[global_rows.grouping.eq(group)].copy()
        rows["checkpoint"] = rows.model.str.split("/").str[1]
        rows["setup"] = rows.model.str.split("/").str[2]
        return rows[["split", "variable", "checkpoint", "setup", "mae", "rmse", "n"]]
    paired = paired_rows("joint").merge(paired_rows("separate"),
        on=["split", "variable", "checkpoint", "setup"], suffixes=("_joint", "_separate"), validate="one_to_one")
    if not paired.n_joint.eq(paired.n_separate).all():
        raise ValueError("joint and separate scores do not share identical support")
    paired["joint_mae_improvement"] = paired.mae_separate - paired.mae_joint
    paired.to_csv(destination / "paired_improvements.csv", index=False)
    write_json(destination / "provenance.json", {"suite": config["suite"], "source_artifact": source.name,
        "reference_support_sha256": sha256_file(reference / "comparisons/common_support.parquet"),
        "scorer_sha256": sha256_file(Path(__file__).with_name("scoring.py")),
        "summary_sha256": sha256_file(destination / "summary.csv"),
        "scope": "Same historical source; original matrix support intersected across all joint/separate setups; per variable",
        "claim": "Exploratory historical replay, no training or held-out claim"})
    print("Saved joint-versus-separate comparison:", destination / "summary.csv", flush=True)


def parser(sub):
    root = sub.add_parser("joint-stations", help="local four-channel Paris/Toulouse experiment; original checkpoints and scorer")
    root.add_argument("--config", default=str(CONFIG))
    root.add_argument("--out", default="runs/joint-stations-post-benchmark-2026-v1")
    root.add_argument("--smoke", action="store_true", help="eight eligible real origins per setup, separate output required")
    root.set_defaults(func=lambda args: run(yaml.safe_load(Path(args.config).read_text()), Path(args.out), smoke=args.smoke))
