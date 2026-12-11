"""Inputs, forecast results and the shared adapter contract."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from weather_lab.common import unit_of


@dataclass
class AromeInputs:
    fields: tuple[str, ...]
    history: np.ndarray                 # (N, F, T), NaN when no qualifying forecast exists
    future: np.ndarray                  # (N, F, H), from the case's issued run only
    history_run: np.ndarray             # per-field source runs, NaT for missing values
    history_available_at: np.ndarray
    future_run: np.ndarray
    future_available_at: np.ndarray

    def validate(self, origins, history_times, future_times, decision_origins=None) -> None:
        decisions = origins if decision_origins is None else decision_origins
        assert len(set(self.fields)) == len(self.fields), "duplicate AROME input fields"
        assert (history_times <= origins[:, None]).all(), "AROME history extends past the origin"
        assert (future_times > origins[:, None]).all(), "AROME future times must follow the origin"
        for values, runs, available, times, past in (
            (self.history, self.history_run, self.history_available_at, history_times, True),
            (self.future, self.future_run, self.future_available_at, future_times, False),
        ):
            shape = (len(origins), len(self.fields), times.shape[1])
            assert values.shape == runs.shape == available.shape == shape, "named AROME input shape"
            assert not np.isinf(values).any(), "infinite AROME input"
            has = np.isfinite(values)
            valid = np.broadcast_to(times[:, None, :], shape)
            origin = np.broadcast_to(decisions[:, None, None], shape)
            assert (~np.isnat(runs[has]) & ~np.isnat(available[has])).all(), "AROME input without provenance"
            assert (runs[has] <= available[has]).all(), "AROME input published before its run"
            assert (available[has] <= origin[has]).all(), "AROME input unavailable at the origin"
            assert (runs[has] < valid[has]).all(), "AROME input is not a forecast ahead of its valid time"
            if past:
                assert (available[has] <= valid[has]).all(), "AROME history published after its valid time"

    def subset(self, sl) -> "AromeInputs":
        return AromeInputs(self.fields, self.history[sl], self.future[sl], self.history_run[sl],
                           self.history_available_at[sl], self.future_run[sl], self.future_available_at[sl])


OutputType = Literal["point", "quantiles", "ensemble"]
# Timestral's 21 levels; empirical-quantile climatology uses the same grid so pinball losses compare.
QUANTILE_LEVELS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                                      0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)


@dataclass
class CaseBatch:
    """Inputs available at each case's origin.

    history:      (N, V, T) observations at times <= origin (NaN = missing), V = `variables`.
    history_times:(T,) offsets in steps relative to origin (-(T-1) ... 0) -> absolute via `origins`.
    future_times: (N, H) valid times.
    arome:        optional (N, V, H) issued AROME forecasts at the valid times (NaN where the
                  variable is not provided), from runs available at the origin.
    arome_history:optional (N, V, T) ARCHIVED AROME forecasts at the history times (NaN where no
                  qualifying archived forecast exists; never filled with observations), with
                  provenance `arome_history_run` (N, T) init times (NaT if none) and
                  `arome_history_lead_h` (N, T) leads. Each value comes from the most recent run that
                  was in the archive both before the origin and before the value's own valid time.
    aux_history:  optional (N, F, T) auxiliary observations (`aux_variables`, e.g. dew point, cloud
                  cover) at the same history times (<= origin); context-enrichment inputs only.
    station_coords: optional {station: (lat, lon)} for astronomical features.
    arome_inputs: optional named fields, independent of targets; source runs and availability per field.
    origins: model-axis anchors (history ends here). cases.origin retains the decision time;
             delayed replay generates bridge steps which are excluded from exported leads.
    """

    cases: pd.DataFrame
    variables: list[str]
    history: np.ndarray
    origins: np.ndarray
    future_times: np.ndarray
    step_hours: int
    arome: np.ndarray | None = None
    arome_history: np.ndarray | None = None
    arome_history_run: np.ndarray | None = None
    arome_history_lead_h: np.ndarray | None = None
    aux_history: np.ndarray | None = None
    aux_variables: list[str] | None = None
    station_coords: dict | None = None
    arome_inputs: AromeInputs | None = None

    def __post_init__(self) -> None:
        n, v, t = self.history.shape
        assert v == len(self.variables), "history variable axis mismatch"
        assert len(self.cases) == n == len(self.origins) == len(self.future_times)
        step = np.timedelta64(self.step_hours, "h")
        # Future targets strictly after the origin; history ends at the origin.
        assert (self.future_times[:, 0] == self.origins + step).all(), "first lead must be origin + 1 step"
        assert (self.origins <= self.decision_origins).all(), "history ends after the decision time"
        if self.arome is not None:
            assert self.arome.shape == (n, v, self.future_times.shape[1])
        if self.arome_history is not None:
            assert self.arome_history.shape == (n, v, t)
            # claimed vintage: run init + lead must equal the history valid time
            times = self.history_times()
            has = ~np.isnat(self.arome_history_run)
            implied = self.arome_history_run + (np.nan_to_num(self.arome_history_lead_h) * 3600).astype(
                "timedelta64[s]")
            assert (implied[has] == times[has]).all(), "archived AROME provenance does not match valid times"
            no_run = np.broadcast_to(~has[:, None, :], self.arome_history.shape)
            assert np.isnan(self.arome_history[no_run]).all(), "historical AROME value without a source run"
        if self.aux_history is not None:
            assert self.aux_history.shape == (n, len(self.aux_variables or []), t), "aux history shape"
        if self.arome_inputs is not None:
            self.arome_inputs.validate(self.origins, self.history_times(), self.future_times,
                                       self.decision_origins)

    def subset(self, sl) -> "CaseBatch":
        pick = (lambda a: None if a is None else a[sl])
        return CaseBatch(self.cases.iloc[sl], self.variables, self.history[sl], self.origins[sl],
                         self.future_times[sl], self.step_hours, pick(self.arome), pick(self.arome_history),
                         pick(self.arome_history_run), pick(self.arome_history_lead_h), pick(self.aux_history),
                         self.aux_variables, self.station_coords,
                         None if self.arome_inputs is None else self.arome_inputs.subset(sl))

    @property
    def horizon(self) -> int:
        return self.future_times.shape[1]

    @property
    def decision_origins(self) -> np.ndarray:
        return (self.cases["origin"].to_numpy(dtype="datetime64[ns]")
                if "origin" in self.cases else self.origins)

    @property
    def lead_hours(self) -> np.ndarray:
        return ((self.future_times - self.decision_origins[:, None]) / np.timedelta64(1, "h")).astype(int)

    def history_times(self, length: int | None = None) -> np.ndarray:
        """(N, T) absolute times of the last `length` history steps."""
        t = self.history.shape[-1] if length is None else length
        offsets = np.arange(-(t - 1), 1) * np.timedelta64(self.step_hours, "h")
        return self.origins[:, None] + offsets[None, :]


@dataclass
class ForecastBatch:
    model: str
    revision: str
    output: OutputType
    variables: list[str]
    point: np.ndarray                                   # (N, V, H)
    quantiles: np.ndarray | None = None                 # (N, V, H, Q)
    quantile_levels: tuple[float, ...] | None = None
    members: np.ndarray | None = None                   # (N, V, H, M)
    info: dict = field(default_factory=dict)

    def validate(self, batch: CaseBatch) -> None:
        n, h = len(batch.cases), batch.horizon
        expect = (n, len(self.variables), h)
        if self.point.shape != expect:
            raise ValueError(f"{self.model}: point shape {self.point.shape} != {expect}")
        if not set(self.variables) <= set(batch.variables):
            raise ValueError(f"{self.model}: unknown variables {self.variables}")
        if self.output == "quantiles":
            if self.quantiles is None or self.quantiles.shape != expect + (len(self.quantile_levels),):
                raise ValueError(f"{self.model}: quantiles shape mismatch")
            if tuple(round(q, 6) for q in self.quantile_levels) != QUANTILE_LEVELS:
                # Pinball and coverage are compared on one grid. Never relabel or invent levels: an adapter
                # whose native levels differ must map them explicitly and record how (info["quantile_mapping"]).
                raise ValueError(f"{self.model}: quantile levels {self.quantile_levels} differ from the benchmark "
                                 "grid; map them explicitly in the adapter")
            q = self.quantiles[np.isfinite(self.quantiles).all(-1)]
            if len(q) and (np.diff(q, axis=-1) < -1e-6).any():
                raise ValueError(f"{self.model}: crossing quantiles")
        if self.output == "ensemble" and (self.members is None or self.members.shape[:3] != expect):
            raise ValueError(f"{self.model}: members shape mismatch")
        # Physical sanity in benchmark units (°C, hPa, m/s): catches unit slips at the boundary.
        bounds = {"t": (-60, 60), "pmer": (850, 1100), "u": (-80, 80), "v": (-80, 80)}
        for i, var in enumerate(self.variables):
            vals = self.point[:, i]
            lo, hi = bounds[var]
            bad = np.isfinite(vals) & ((vals < lo) | (vals > hi))
            if bad.any():
                raise ValueError(f"{self.model}: {var} outside [{lo}, {hi}] {unit_of(var)}: {vals[bad][:3]}")

    def to_frame(self, batch: CaseBatch, suite: str, *, arome_baseline: np.ndarray | None = None) -> pd.DataFrame:
        """One row per positive lead; optional baseline records errors of already-restored weather forecasts."""
        n, v, h = self.point.shape
        idx_c, idx_v, idx_h = np.meshgrid(np.arange(n), np.arange(v), np.arange(h), indexing="ij")
        idx_c, idx_v, idx_h = idx_c.ravel(), idx_v.ravel(), idx_h.ravel()
        cases = batch.cases.reset_index(drop=True)
        df = pd.DataFrame({
            "suite": suite,
            "case_id": cases["case_id"].to_numpy()[idx_c],
            "station": cases["station"].to_numpy()[idx_c],
            "origin": pd.to_datetime(batch.decision_origins[idx_c], utc=True),
            "valid_time": pd.to_datetime(batch.future_times[idx_c, idx_h], utc=True),
            "lead_h": batch.lead_hours[idx_c, idx_h],
            "variable": np.array(self.variables)[idx_v],
            "model": self.model,
            "model_revision": self.revision,
            "output_type": self.output,
            "point": self.point[idx_c, idx_v, idx_h],
        })
        df["unit"] = df["variable"].map(unit_of)
        if self.quantiles is not None:
            q = self.quantiles[idx_c, idx_v, idx_h]
            for k, level in enumerate(self.quantile_levels):
                df[qcol(level)] = q[:, k]
        if self.members is not None:
            df["members"] = list(self.members[idx_c, idx_v, idx_h])
        if arome_baseline is not None:
            if arome_baseline.shape != self.point.shape:
                raise ValueError("AROME export baseline must match the forecast shape")
            df["arome_baseline"] = arome_baseline[idx_c, idx_v, idx_h]
            df["predicted_error"] = df["point"] - df["arome_baseline"]
        for col in ("arome_run", "arome_available_at"):
            if col in cases:
                df[col] = cases[col].to_numpy()[idx_c]
        return df.loc[df["lead_h"] > 0].reset_index(drop=True)


def qcol(level: float) -> str:
    return f"q{level:.2f}"


class Adapter:
    """Base class: subclasses set the class attributes and implement `predict`.

    Contract (also docs/adding_a_model.md): `predict(CaseBatch) -> ForecastBatch` with point forecasts
    (N, V, H) in benchmark units and, for probabilistic systems, quantiles on `QUANTILE_LEVELS`. An
    adapter declares the inputs it consumes in `inputs`; `family` names its entry in
    `weather_lab.models.registry.FAMILIES` (capabilities), so an impossible input setup is reported as
    unsupported rather than run. Preprocessing is the adapter's own business.
    """

    kind: str = ""
    family: str | None = None
    output: OutputType = "point"
    inputs: frozenset[str] = frozenset({"history"})
    revision: str = "n/a"

    def __init__(self, id: str, variables: list[str], **params) -> None:
        self.id = id
        self.variables = list(variables)
        self.params = params

    def fit(self, fit_obs: pd.DataFrame) -> None:  # noqa: B027 - optional hook
        """Fit on fitting-period observations only (no-op for most adapters)."""

    def predict(self, batch: CaseBatch) -> ForecastBatch:
        raise NotImplementedError

    def describe(self) -> dict:
        return {"id": self.id, "kind": self.kind, "output": self.output, "inputs": sorted(self.inputs),
                "variables": self.variables, "revision": self.revision, "params": self.params}
