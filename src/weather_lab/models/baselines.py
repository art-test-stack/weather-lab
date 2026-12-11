"""Reference forecasts: persistence, 24 h seasonal naive and empirical-quantile climatology."""

from __future__ import annotations

import numpy as np
import pandas as pd

from weather_lab.contracts import QUANTILE_LEVELS, Adapter, CaseBatch, ForecastBatch


class Persistence(Adapter):
    """Last available observation at or before the origin, repeated at every lead."""

    kind = "persistence"

    def predict(self, batch: CaseBatch) -> ForecastBatch:
        idx = [batch.variables.index(v) for v in self.variables]
        hist = batch.history[:, idx]
        finite = np.isfinite(hist)
        # index of last finite value along time; -1 if none
        last = np.where(finite.any(-1), hist.shape[-1] - 1 - np.argmax(finite[..., ::-1], axis=-1), -1)
        vals = np.take_along_axis(hist, np.maximum(last, 0)[..., None], axis=-1)[..., 0]
        vals = np.where(last >= 0, vals, np.nan)
        point = np.repeat(vals[..., None], batch.horizon, axis=-1)
        return ForecastBatch(self.id, "n/a", "point", self.variables, point)


class SeasonalNaive(Adapter):
    """Repeat the last observed 24 h profile: value at valid_time - 24 h * ceil(lead / 24 h).

    Only observations at or before the origin are used; a missing source value stays missing.
    """

    kind = "seasonal_naive"

    def predict(self, batch: CaseBatch) -> ForecastBatch:
        idx = [batch.variables.index(v) for v in self.variables]
        hist = batch.history[:, idx]
        period = 24 // batch.step_hours
        k = np.arange(1, batch.horizon + 1)
        back = period * np.ceil(k / period).astype(int)
        src = hist.shape[-1] - 1 + k - back          # <= T-1, i.e. at or before the origin
        if src.min() < 0:
            raise ValueError("history too short for seasonal naive")
        return ForecastBatch(self.id, "n/a", "point", self.variables, hist[..., src])


class Climatology(Adapter):
    """Empirical quantiles of fitting-period observations.

    Grouping: station x variable x UTC hour slot x day-of-year window (+/- `window_days`,
    circular, no further smoothing). If fewer than `min_samples` finite values fall in the
    window it is widened to 2x, then the forecast is missing. Point forecast = median.
    """

    kind = "climatology"
    output = "quantiles"

    def __init__(self, id: str, variables: list[str], window_days: int = 15, min_samples: int = 20, **p):
        super().__init__(id, variables, window_days=window_days, min_samples=min_samples, **p)
        self.window, self.min_samples = window_days, min_samples
        self.table: dict[tuple[str, str], np.ndarray] = {}   # -> (366, 24, Q) NaN where unfitted
        self.fit_period: tuple[str, str] | None = None

    def fit(self, fit_obs: pd.DataFrame) -> None:
        self.fit_period = (str(fit_obs["time"].min()), str(fit_obs["time"].max()))
        levels = np.array(QUANTILE_LEVELS)
        for station, g in fit_obs.groupby("station"):
            doy = g["time"].dt.dayofyear.to_numpy()
            hour = g["time"].dt.hour.to_numpy()
            for var in self.variables:
                vals = g[var].to_numpy(dtype=float)
                table = np.full((367, 24, len(levels)), np.nan)
                for hr in np.unique(hour):
                    sel = (hour == hr) & np.isfinite(vals)
                    v_h, d_h = vals[sel], doy[sel]
                    for d in range(1, 367):
                        dist = np.abs(d_h - d)
                        dist = np.minimum(dist, 366 - dist)
                        for w in (self.window, 2 * self.window):
                            sample = v_h[dist <= w]
                            if len(sample) >= self.min_samples:
                                table[d, hr] = np.quantile(sample, levels)
                                break
                self.table[(station, var)] = table

    def predict(self, batch: CaseBatch) -> ForecastBatch:
        if not self.table:
            raise RuntimeError("climatology not fitted")
        n, h = len(batch.cases), batch.horizon
        q = np.full((n, len(self.variables), h, len(QUANTILE_LEVELS)), np.nan)
        times = pd.DatetimeIndex(batch.future_times.ravel())
        doy = times.dayofyear.to_numpy().reshape(n, h)
        hour = times.hour.to_numpy().reshape(n, h)
        for i, station in enumerate(batch.cases["station"].to_numpy()):
            for j, var in enumerate(self.variables):
                table = self.table.get((station, var))
                if table is not None:
                    q[i, j] = table[doy[i], hour[i]]
        point = q[..., QUANTILE_LEVELS.index(0.5)]
        return ForecastBatch(self.id, f"fit {self.fit_period[0][:10]}..{self.fit_period[1][:10]}", "quantiles",
                             self.variables, point, q, QUANTILE_LEVELS)


class AromeRaw(Adapter):
    """Issued AROME point forecasts at the nearest grid point. Deterministic: no quantiles."""

    kind = "arome"
    output = "point"
    inputs = frozenset({"arome"})

    def __init__(self, id: str, variables: list[str], fields: list[str], revision: str = "AROME 0.025 SP1", **p):
        super().__init__(id, [v for v in variables if v in fields], **p)
        self.revision = revision

    def predict(self, batch: CaseBatch) -> ForecastBatch:
        if batch.arome is None:
            raise ValueError("arome adapter needs issued AROME forecasts in the batch")
        idx = [batch.variables.index(v) for v in self.variables]
        return ForecastBatch(self.id, self.revision, "point", self.variables, batch.arome[:, idx].copy())


class AromeBiasCorrected(Adapter):
    """Issued AROME + a shrunk mean of its recent errors at the same run lead (deterministic, point only).

    For a target valid time with run lead l (valid − run init), the past residuals are
    observation(r + l) − AROME(r, r + l) for earlier runs r available at the origin, with r + l at or
    before the origin (so the verifying observation was available) and r within `window_days`.
    Correction = sum(residuals) / (n + shrink_k): 0 with no residuals (then exactly raw AROME), and
    the plain mean as n grows. `window_days` and `shrink_k` are fixed in the config, not tuned.
    """

    kind = "arome_biascorr"
    output = "point"
    inputs = frozenset({"arome", "history"})

    def __init__(self, id: str, variables: list[str], fields: list[str], window_days: int = 7, shrink_k: float = 5.0,
                 revision: str = "AROME 0.025 SP1 + lead bias correction", **p):
        super().__init__(id, [v for v in variables if v in fields], window_days=window_days, shrink_k=shrink_k, **p)
        self.window_days, self.shrink_k, self.revision = window_days, float(shrink_k), revision
        self.table: pd.DataFrame | None = None

    def attach_arome(self, arome_df: pd.DataFrame) -> None:
        self.table = arome_df

    def predict(self, batch: CaseBatch) -> ForecastBatch:
        if batch.arome is None or self.table is None:
            raise ValueError("arome_biascorr needs issued AROME forecasts and the AROME table")
        a = self.table
        avail = a.groupby("run")["available_at"].max()
        vals = a.set_index(["station", "run", "variable", "valid_time"])["value"]
        idx = [batch.variables.index(v) for v in self.variables]
        out = batch.arome[:, idx].copy()
        step = np.timedelta64(batch.step_hours, "h")
        n_used = np.zeros(out.shape, dtype=np.int16)
        for i, c in enumerate(batch.cases.itertuples()):
            origin = pd.Timestamp(batch.decision_origins[i], tz="UTC")
            run0 = pd.Timestamp(c.arome_run)
            hist_t = pd.DatetimeIndex(batch.history_times()[i], tz="UTC")
            hist_pos = {t: k for k, t in enumerate(hist_t)}
            past_runs = [r for r in avail.index if avail[r] <= origin and r < run0
                         and r >= origin - pd.Timedelta(days=self.window_days)]
            for jj, var in enumerate(self.variables):
                j = batch.variables.index(var)
                for k in range(out.shape[-1]):
                    lead = pd.Timestamp(batch.future_times[i, k], tz="UTC") - run0
                    res = []
                    for r in past_runs:
                        v = r + lead
                        if v > origin or v not in hist_pos:
                            continue
                        f = vals.get((c.station, r, var, v))
                        o = batch.history[i, j, hist_pos[v]]
                        if f is not None and np.isfinite(o):
                            res.append(o - f)
                    out[i, jj, k] += sum(res) / (len(res) + self.shrink_k) if res else 0.0
                    n_used[i, jj, k] = len(res)
        return ForecastBatch(self.id, self.revision, "point", self.variables, out,
                             info={"residuals_per_value_median": float(np.median(n_used)),
                                   "share_without_residuals": round(float((n_used == 0).mean()), 4)})


def arome_comparisons(obs: pd.DataFrame, case: pd.Series, variables: list[str],
                      horizon_h: int, step_hours: int, archive: pd.DataFrame | None,
                      observation_delay_h: int = 0) -> dict[str, pd.DataFrame]:
    """Deterministic exploratory references from one issued run, never model inputs or cached predictions."""
    from weather_lab.data.arome_inputs import build_arome_inputs

    fields = [v for v in variables if v in ("t", "pmer")]
    if archive is None or not fields or not isinstance(case.get("arome_run"), str):
        return {}
    station = obs[obs.station.eq(case["station"])] if "station" in obs else obs
    origin = pd.Timestamp(case["origin"])
    cases = pd.DataFrame([{"case_id": case.name, "station": case["station"], "origin": origin,
                           "arome_run": case["arome_run"]}])
    # Missing observations can limit the correction, but must not hide an available raw forecast.
    end = origin - pd.Timedelta(hours=observation_delay_h)
    history_times = pd.date_range(end=end, periods=7 * 24 // step_hours, freq=f"{step_hours}h")
    history = station.set_index("time").reindex(history_times)[fields].to_numpy(np.float32).T[None]
    anchors = np.array([end.to_datetime64()], dtype="datetime64[ns]")
    future = anchors[:, None] + np.arange(1, (horizon_h + observation_delay_h) // step_hours + 1)[None] * np.timedelta64(step_hours, "h")
    batch = CaseBatch(cases, fields, history, anchors, future, step_hours)
    named = build_arome_inputs(archive, batch.cases, batch.origins, batch.history_times(),
                               batch.future_times, fields)
    batch.arome = named.future
    if not np.isfinite(batch.arome).any():
        return {}
    raw = AromeRaw("arome-raw", fields, fields)
    corrected = AromeBiasCorrected("arome-biascorr", fields, fields)
    corrected.attach_arome(archive)
    out = {}
    for adapter in (raw, corrected):
        result = adapter.predict(batch)
        result.validate(batch)
        frame = result.to_frame(batch, "exploratory comparison (outside frozen benchmark)")
        frame = frame[frame.lead_h.gt(0) & frame.lead_h.le(horizon_h)].copy()
        frame["arome_run"] = case["arome_run"]
        selected = archive[archive.station.eq(case["station"]) & archive.run.eq(pd.Timestamp(case["arome_run"])) & archive.available_at.le(origin)]
        frame["arome_available_at"] = selected.available_at.max()
        out[adapter.id] = frame
    return out
