"""Calendar and causal case inputs shared by ordinary and retrieved forecasts."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from weather_lab.common import ts
from weather_lab.contracts import CaseBatch
from weather_lab.data.arome_inputs import build_arome_inputs, build_frozen_arome_inputs, choose_arome


def calendar_features(times: np.ndarray) -> np.ndarray:
    """(N, T) datetime64 -> (N, 4, T): sin/cos hour-of-day, sin/cos day-of-year. Known in advance."""
    t = pd.DatetimeIndex(times.ravel())
    hour = (t.hour + t.minute / 60).to_numpy().reshape(times.shape)
    doy = (t.dayofyear - 1).to_numpy().reshape(times.shape)
    a, b = 2 * np.pi * hour / 24, 2 * np.pi * doy / 365.25
    return np.stack([np.sin(a), np.cos(a), np.sin(b), np.cos(b)], axis=1).astype(np.float32)


AROME_RUN_HOURS = 51          # SP1 0.025 deg runs used by the AROME suites (manifest `arome.max_lead_h`)


def arome_coverage_steps(rows: np.ndarray) -> int:
    """Leading forecast steps for which every AROME field (rows (F, H)) has a value."""
    ok = np.isfinite(rows).all(axis=0)
    return int(ok.argmin()) if not ok.all() else int(ok.size)


STATS = {"inputs_built": 0, "inference": 0}   # exploratory input constructions / model forward runs (process)


def hourly_inputs(obs: pd.DataFrame, cases: pd.DataFrame, variables: list[str], context_hours: int,
                  horizon_hours: int, delay: int, *,
                  missing_error: str = "insufficient causal hourly observation context") -> CaseBatch:
    """One station's delayed hourly inputs; preserve the caller's case metadata and never read targets."""
    end = ts(cases.iloc[0].origin) - pd.Timedelta(hours=delay)
    past = pd.date_range(end=end, periods=context_hours, freq="h")
    future = pd.date_range(end + pd.Timedelta(hours=1), periods=horizon_hours + delay, freq="h")
    history = obs.set_index("time").reindex(past)[variables].to_numpy(np.float32).T
    if (np.isfinite(history).mean(axis=-1) < 0.8).any() or not np.isfinite(history[:, -1]).all():
        raise ValueError(missing_error)
    return CaseBatch(cases, variables, history[None],
                     np.array([end.tz_localize(None)], dtype="datetime64[ns]"),
                     future.tz_localize(None).to_numpy(dtype="datetime64[ns]")[None], 1)


def exploratory_inputs(obs: pd.DataFrame, case: pd.Series, variables: list[str], context_days: int,
                       arome_mode: str | None = None, arome_df: pd.DataFrame | None = None,
                       arome_fields: tuple[str, ...] = ("t", "pmer"), horizon_steps: int = 16,
                       step_hours: int = 3, aux_df: pd.DataFrame | None = None,
                       station_coords: dict | None = None, arome_history: bool = False,
                       arome_baseline: bool = False) -> CaseBatch:
    """A one-case batch from saved files: observations <= origin, and (optionally) issued + archived AROME
    from the station extract with the same rules as the benchmark (`arome_inputs.build_frozen_arome_inputs`).

    `arome_history=True` adds the archived AROME history without the issued forecast (for features that
    need past AROME errors when AROME is not a conditioning input); it never falls back to observations.
    """
    STATS["inputs_built"] += 1
    origin = pd.Timestamp(case["origin"])
    step = pd.Timedelta(hours=step_hours)
    t_ctx = context_days * 24 // step_hours
    axis = pd.date_range(origin - (t_ctx - 1) * step, origin, freq=step)
    hist = obs.set_index("time").reindex(axis)[variables]          # strictly <= origin
    if hist.notna().mean().min() < 0.5:
        raise ValueError(f"the installed observations cover too little of the {context_days}-day context before "
                         "this forecast time (more than half missing); choose a shorter context")
    cases = pd.DataFrame([{"case_id": case.name, "station": case["station"], "origin": origin,
                           "arome_run": case.get("arome_run")}])
    origins = np.array([origin.to_datetime64()]).astype("datetime64[ns]")
    future = origins[:, None] + (np.arange(1, horizon_steps + 1) * np.timedelta64(step_hours, "h"))[None]
    arome_arr, hist_args = None, {}
    if arome_mode or arome_baseline:
        if arome_df is None or not isinstance(case.get("arome_run"), str):
            raise ValueError("this forecast has no saved AROME run, so AROME conditioning is unavailable")
        arome_arr, hist_args = build_frozen_arome_inputs(arome_df, cases, origins, variables, list(arome_fields), horizon_steps,
                                            step_hours, t_ctx)
        rows = arome_arr[0, [variables.index(f) for f in arome_fields if f in variables]]
        covered = arome_coverage_steps(rows)
        if covered < horizon_steps:   # never pad: the issued run simply ends there
            raise ValueError(f"AROME run {str(case['arome_run'])[:16].replace('T', ' ')} UTC covers only "
                             f"{covered * step_hours} h after this forecast time (run length "
                             f"{AROME_RUN_HOURS} h); request at most {covered * step_hours} h, or choose "
                             "'No AROME input' for a longer Timestral-only forecast")
    elif arome_history:
        if arome_df is None:
            raise ValueError("no archived AROME forecasts are installed for this experiment")
        from weather_lab.data import arome as arome_mod

        hist_times = origins[:, None] + (np.arange(-(t_ctx - 1), 1) * np.timedelta64(step_hours, "h"))[None]
        vals, runs, leads = arome_mod.archived_history(arome_df, cases["station"].to_numpy(), origins, hist_times,
                                                       variables)
        hist_args = {"arome_history": vals, "arome_history_run": runs, "arome_history_lead_h": leads}
    aux_args = {}
    if aux_df is not None:
        from weather_lab.features import AUX_VARIABLES

        a = aux_df[aux_df["station"] == case["station"]].set_index("time").reindex(axis)[AUX_VARIABLES]
        aux_args = {"aux_history": a.to_numpy(dtype=np.float32).T[None], "aux_variables": list(AUX_VARIABLES)}
    return CaseBatch(cases, variables, hist.to_numpy(dtype=np.float32).T[None], origins, future, step_hours,
                     arome_arr, **hist_args, **aux_args, station_coords=station_coords)


def make_batch(obs, issued, case, variables, context_hours, horizon_hours, delay, product):
    """Inputs only: observations end at decision minus delay; one issued run covers the horizon."""
    origin = ts(case["origin"])
    cases = pd.DataFrame([{"case_id": case.name, "station": case["station"], "origin": origin}])
    batch = hourly_inputs(obs[obs.station.eq(case["station"])], cases, variables,
                          context_hours, horizon_hours, delay)
    future = pd.to_datetime(batch.future_times[0], utc=True)
    _, provenance = choose_arome(issued, case["station"], origin, future, variables, product)
    cases = cases.assign(arome_run=provenance["run"], arome_product=product)
    named = build_arome_inputs(issued[issued["product"].eq(product)], cases, batch.origins,
                               batch.history_times(), batch.future_times, variables)
    batch = replace(batch, cases=cases, arome=named.future, arome_inputs=named)
    return batch, provenance
