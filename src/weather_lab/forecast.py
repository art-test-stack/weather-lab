"""Ordinary exploratory forecast execution and cache policy."""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd

from weather_lab.contracts import QUANTILE_LEVELS
from weather_lab.data.inputs import STATS, exploratory_inputs


def _registry() -> dict:
    from weather_lab.models.registry import CHECKPOINTS as REGISTRY

    return {name: ck for name, ck in REGISTRY.items() if ck.family == "timestral"}


CHECKPOINTS = {k: (c.repo, c.revision, c.mb) for k, c in _registry().items()}   # (repo, revision, MB)
_EXPLORE_SEMAPHORE = threading.Semaphore(1)  # cap concurrent inference requests
AROME_LABELS = {None: "", "archived": " +AROME archived history", "substituted_observations": " +AROME observed history",
                "missing": " +AROME forecast only"}


def exploratory_forecast(obs: pd.DataFrame, case: pd.Series, variables: list[str], size: str, context_days: int,
                         calendar: bool, arome_mode: str | None = None, arome_df: pd.DataFrame | None = None,
                         horizon_steps: int = 16, step_hours: int = 3, allow_download: bool = False,
                         device: str = "cpu", use_cache: bool = True,
                         lookup_only: bool = False, features: list[str] | dict | None = None,
                         aux_df: pd.DataFrame | None = None,
                         station_coords: dict | None = None,
                         prediction_target: str = "weather") -> tuple[pd.DataFrame | None, dict]:
    """One-off Timestral run on a single case, OUTSIDE the frozen benchmark (never saved to runs/).

    Returns (prediction rows, info) where info says whether the prediction cache was hit. The model is
    loaded only on a cache miss. `lookup_only` returns (None, info) on a miss without computing (used to
    avoid requesting a ZeroGPU slot for a cached result). `features`: group names (default parameters)
    or {group: parameters}; built by the shared pipeline (`weather_lab.features`), missing data raise.
    """
    import torch

    from weather_lab import features as feats
    from weather_lab.storage import predictions as predcache
    from weather_lab.models.cache import offline, prefetch
    from weather_lab.forecast_config import ForecastConfig, _FROM_MODE, build_adapter

    from weather_lab.models.registry import CHECKPOINTS as REGISTRY

    ck = REGISTRY[size]
    if prediction_target not in ("weather", "arome_error"):
        raise ValueError(f"unknown prediction target {prediction_target!r}")
    correction = prediction_target == "arome_error"
    spec = feats.normalize(features or [])
    needs = {dep for name in spec for dep in feats.GROUPS[name].needs}
    batch = exploratory_inputs(obs, case, variables, context_days, arome_mode, arome_df,
                               horizon_steps=horizon_steps, step_hours=step_hours,
                               aux_df=aux_df if "aux_history" in needs else None,
                               station_coords=station_coords, arome_history="arome_history" in needs,
                               arome_baseline=correction)
    horizon_h = horizon_steps * step_hours
    flabel = "".join(" +" + n + ("*" if feats.non_default({n: p}) else "") for n, p in spec.items())
    method_label = " +AROME error correction" if correction else ""
    cfg = ForecastConfig.make(ck.name, _FROM_MODE[arome_mode], spec, context_days=context_days,
                              horizon_h=horizon_h, calendar=calendar, targets=tuple(variables),
                              step_hours=step_hours, prediction_target=prediction_target)
    model = build_adapter(cfg, f"exploratory {size} ctx{context_days}d h{horizon_h}{' +cal' if calendar else ''}"
                          f"{AROME_LABELS[arome_mode]}{flabel}{method_label} [{device}]",
                          arome=arome_mode, arome_fields=["t", "pmer"], batch_size=1, device=device)
    native = model.build_inputs(batch)
    ctx, known = native[:2]
    if ck.family == "t0":
        past, feat_report = None, native[2]
    else:
        past, _, feat_report = model.feature_rows(batch)
    for row, share in (feat_report.get("observed_fraction") or {}).items():
        if share == 0:      # an empty covariate row is masked but not neutral: never run it silently
            raise ValueError(f"feature row '{row}' has no observed value in the {context_days}-day context before "
                             "this forecast time")
    payload = {"adapter": model.kind, "adapter_version": model.ADAPTER_VERSION,
               "preprocessing": model.PREPROCESSING_VERSION, "checkpoint": ck.repo, "revision": ck.revision,
               "variables": variables, "station": case["station"], "origin": str(case["origin"]),
               "horizon_steps": horizon_steps, "step_hours": step_hours, "context_steps": ctx.shape[-1],
               "calendar": calendar, "arome_mode": arome_mode, "arome_run": case.get("arome_run") if arome_mode else None,
               "quantile_levels": list(QUANTILE_LEVELS), "device": device, "dtype": "float32",
               "torch": torch.__version__, "stochastic": "none (deterministic forward pass)"}
    if ck.family == "t0":
        payload.update(inference_options=model.options, runtime="tfc-t0==0.6.0")
    if spec:     # feature definitions (name, version, role, rows, parameters); actual values/masks hashed below
        payload["features"] = feats.definition(spec)
        payload["arome_history_runs"] = sorted({str(r) for r in np.ravel(batch.arome_history_run)
                                                if not np.isnat(r)}) if "arome_history" in needs else None
    arrays = {"context": ctx, "known_covariates": known, **({"past_covariates": past} if spec else {})}
    error_history = {}
    if correction:
        payload.update(prediction_target=prediction_target, residual_version=1,
                       residual_history="latest qualifying archived forecast", forecast_lead_input=True,
                       arome_run=case.get("arome_run"),
                       residual_source_runs=batch.arome_history_run.astype(str).tolist())
        arrays["arome_baseline"] = batch.arome
        for j, name in enumerate(variables):
            times = batch.history_times()[0, np.isfinite(ctx[0, j])]
            error_history[name] = {"observed_steps": len(times), "total_steps": ctx.shape[-1],
                                   "first": str(times[0]), "last": str(times[-1])}
    key = predcache.make_key(payload, arrays)

    def compute() -> pd.DataFrame:
        if not offline():
            prefetch(ck, allow_download=allow_download)  # PermissionError if not cached and not allowed
        with _EXPLORE_SEMAPHORE:
            STATS["inference"] += 1
            fb = model.predict(batch)
        fb.validate(batch)
        return fb.to_frame(batch, "exploratory (outside frozen benchmark)",
                           arome_baseline=batch.arome if correction else None)

    settings = {"checkpoint": ck.name, "revision": ck.revision, "context_days": context_days,
                "context_steps": int(ctx.shape[-1]), "horizon_steps": horizon_steps, "step_hours": step_hours,
                "calendar": calendar, "arome_mode": arome_mode, "device": device, "features": list(spec),
                "feature_definitions": feats.definition(spec) if spec else [], "feature_inputs": feat_report}
    if correction:
        settings.update(prediction_target=prediction_target, residual_version=1,
                        forecast_lead_input=True, error_history=error_history)
    if lookup_only:
        frame = predcache.lookup(key)
    elif use_cache:
        frame, hit = predcache.get_or_compute(key, payload, compute)
    else:
        frame, hit = compute(), False
    if lookup_only:
        hit = frame is not None
    if frame is not None:
        frame = frame.assign(model=model.id)   # the key fixes the content; the display id follows this request
    return frame, {"cache_hit": hit, "key": key[:16], "model": model.id, "settings": settings}
