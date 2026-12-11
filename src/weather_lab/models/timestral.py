"""Native Timestral adapter and explicit checkpoint preparation."""
from __future__ import annotations

import time

import numpy as np

from weather_lab.contracts import Adapter, CaseBatch, ForecastBatch
from weather_lab.data.inputs import calendar_features
from weather_lab.models.arome_error import error_inputs


def load_timestral(checkpoint: str, revision: str, device: str = "cpu") -> tuple[object, dict]:
    """Shared loaded model for this checkpoint revision/device (see `weather_lab.models.cache.ModelCache`)."""
    from weather_lab.models.cache import MODELS
    from weather_lab.models.registry import resolve

    item = MODELS.get(resolve(checkpoint, revision), device)
    return item.forecaster, item.info


def ensure_checkpoint(size: str, allow_download: bool) -> bool:
    """Make the pinned checkpoint available locally (no GPU needed). Returns True if it was downloaded."""
    from weather_lab.models.registry import CHECKPOINTS as REGISTRY
    from weather_lab.models.cache import prefetch

    return prefetch(REGISTRY[size], allow_download=allow_download)["downloaded"]


class Timestral(Adapter):
    """Timestral zero-shot inference: no local fine-tuning, no calibration.

    targets  : variables forecast jointly per station (stations are independent batch items).
    prediction_target: "weather" forecasts observations; "arome_error" forecasts obs − archived
               AROME, then adds the issued AROME baseline to every predicted quantile.
    calendar : add known-future cyclic hour-of-day / day-of-year covariates.
    arome    : adds one known-future covariate row per AROME field (t, pmer). Over the horizon the
               row holds the issued forecast of the run available at the origin. Over the context
               (history) it holds, depending on the mode:
               - "archived": archived AROME forecasts from earlier runs (available before the origin
                 and before each value's valid time); NaN where none exists. No substitution.
               - "missing": NaN everywhere (future-only covariate).
               - "substituted_observations" (alias "observations", the v1 behaviour): the station's
                 own observations stand in for AROME. This is NOT an AROME value.
    """

    AROME_MODES = ("archived", "missing", "substituted_observations", "observations")
    ADAPTER_VERSION = 1          # bump when predict()/build_inputs() change outputs
    PREPROCESSING_VERSION = 1    # bump when the input construction (context, covariates) changes

    kind = "timestral"
    family = "timestral"
    output = "quantiles"

    def __init__(self, id: str, variables: list[str], targets: list[str], checkpoint: str, revision: str,
                 context_days: int = 30, calendar: bool = False, arome: str | None = None,
                 arome_fields: list[str] | None = None, batch_size: int = 32, device: str = "cpu",
                 features: list[str] | dict | None = None, prediction_target: str = "weather", precision: str = "native", **p):
        from weather_lab import features as feats

        if prediction_target not in ("weather", "arome_error"):
            raise ValueError(f"unknown prediction target {prediction_target!r}")
        from weather_lab.models import precision as precision_module
        self.precision = precision
        if precision != "native":
            p["precision"] = precision_module.describe(precision)
        self.prediction_target = prediction_target
        self.feature_spec = feats.normalize(features or [])     # {group: complete parameters}
        self.features = list(self.feature_spec)
        changed = feats.non_default(self.feature_spec)
        extra = {"features": self.features, "feature_versions": {f: feats.GROUPS[f].version for f in self.features},
                 **({"feature_params": changed} if changed else {})} if self.features else {}
        if prediction_target == "arome_error":
            extra.update(prediction_target=prediction_target, residual_version=1,
                         residual_history="latest qualifying archived forecast", forecast_lead_input=True)
        super().__init__(id, targets, calendar=calendar, arome=arome, context_days=context_days,
                         checkpoint=checkpoint, **extra, **p)
        self.checkpoint, self.revision = checkpoint, revision
        self.context_days, self.calendar, self.arome_mode = context_days, calendar, arome
        self.arome_fields = [f for f in (arome_fields or []) if f in targets]
        self.batch_size, self.device = batch_size, device
        needs = {dep for name in self.features for dep in feats.GROUPS[name].needs}
        inputs = {"history"} | ({"calendar"} if calendar else set()) | ({"arome"} if arome else set()) \
            | ({"features"} if self.features else set()) | ({"arome"} if "arome_history" in needs else set())
        if prediction_target == "arome_error":
            inputs.add("arome")
        self.inputs = frozenset(inputs)
        if arome is not None and arome not in self.AROME_MODES:
            raise ValueError(f"arome mode {arome!r}")

    def context_steps(self, step_hours: int) -> int:
        return self.context_days * 24 // step_hours

    def arome_history_rows(self, batch: CaseBatch, j: int, t_ctx: int) -> np.ndarray:
        """(N, t_ctx) historical segment of the AROME covariate row for batch variable `j`."""
        n = len(batch.cases)
        if self.arome_mode == "archived":
            if batch.arome_inputs is not None:
                field = batch.arome_inputs.fields.index(batch.variables[j])
                return batch.arome_inputs.history[:, field, -t_ctx:]
            if batch.arome_history is None:
                raise ValueError(f"{self.id} needs archived historical AROME in the batch")
            return batch.arome_history[:, j, -t_ctx:]
        if self.arome_mode in ("substituted_observations", "observations"):
            return batch.history[:, j, -t_ctx:]
        return np.full((n, t_ctx), np.nan)

    def error_inputs(self, batch: CaseBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Residual history, issued baseline and lead row; original observation inputs stay intact."""
        return error_inputs(batch, self.variables, self.context_steps(batch.step_hours))

    def build_inputs(self, batch: CaseBatch) -> tuple[np.ndarray, np.ndarray | None]:
        """(context (N, V, T), known covariates (N, C, T + H) or None) exactly as passed to Timestral."""
        t_ctx = self.context_steps(batch.step_hours)
        if batch.history.shape[-1] < t_ctx:
            raise ValueError(f"batch history {batch.history.shape[-1]} < context {t_ctx}")
        idx = [batch.variables.index(v) for v in self.variables]
        ctx = batch.history[:, idx, -t_ctx:].astype(np.float32)
        if self.prediction_target == "arome_error":
            ctx, _, leads = self.error_inputs(batch)
        known_rows = []
        if self.calendar:
            times = np.concatenate([batch.history_times(t_ctx), batch.future_times], axis=1)
            known_rows.append(calendar_features(times))
        if self.arome_mode:
            if batch.arome is None:
                raise ValueError(f"{self.id} needs issued AROME forecasts")
            for f in self.arome_fields:
                j = batch.variables.index(f)
                past = self.arome_history_rows(batch, j, t_ctx)
                known_rows.append(np.concatenate([past, batch.arome[:, j]], axis=1)[:, None].astype(np.float32))
        if self.features:
            _, known_feat, _ = self.feature_rows(batch)
            if known_feat is not None:
                known_rows.append(known_feat)
        if self.prediction_target == "arome_error":
            known_rows.append(leads)
        return ctx, (np.concatenate(known_rows, axis=1) if known_rows else None)

    def feature_rows(self, batch: CaseBatch) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
        """(past covariates (N, Cp, T) | None, known feature rows (N, Ck, T + H) | None, report)."""
        from weather_lab import features as feats

        if not self.features:
            return None, None, {}
        return feats.build(self.feature_spec, batch, self.context_steps(batch.step_hours))

    def predict(self, batch: CaseBatch) -> ForecastBatch:
        import torch

        from weather_lab.models.cache import MODELS
        from weather_lab.models.registry import resolve

        ctx, known = self.build_inputs(batch)
        item = MODELS.get(resolve(self.checkpoint, self.revision), self.device)
        fc, load_info = item.forecaster, item.info
        t_ctx = self.context_steps(batch.step_hours)
        idx = [batch.variables.index(v) for v in self.variables]
        past, _, feat_report = self.feature_rows(batch)
        h = batch.horizon
        out = np.full((len(ctx), len(idx), h, len(fc.quantile_levels)), np.nan, dtype=np.float32)
        t0 = time.perf_counter()
        from weather_lab.models import precision as precision_module
        with item.lock, torch.inference_mode(), precision_module.inference(self.precision, self.device) as precision_guard:
            # Inputs are per call; precision contexts never mutate the cached model.
            for s in range(0, len(ctx), self.batch_size):
                sl = slice(s, s + self.batch_size)
                res = fc.forecast(ctx[sl], prediction_length=h,
                                  known_covariates=None if known is None else known[sl],
                                  past_covariates=None if past is None else past[sl],
                                  clip_nonnegative=False)  # temperatures and wind components can be negative
                out[sl] = res.quantiles.float().cpu().numpy()
        residual_info = {}
        if self.prediction_target == "arome_error":
            _, baseline, _ = self.error_inputs(batch)
            out += baseline[..., None]
            residual_info = {"prediction_target": "arome_error", "residual_version": 1,
                             "residual_observed_steps": np.isfinite(ctx).sum(axis=-1).tolist(),
                             "forecast_lead_input": True}
        elapsed = time.perf_counter() - t0
        levels = tuple(float(x) for x in fc.quantile_levels)
        point = out[..., levels.index(0.5)]
        return ForecastBatch(self.id, f"{self.checkpoint}@{self.revision[:12]}", "quantiles", self.variables,
                             point, out, levels,
                             info={**load_info, "predict_s": round(elapsed, 3), "n_cases": len(ctx),
                                   "batch_size": self.batch_size, "context_steps": t_ctx,
                                   "known_covariate_rows": 0 if known is None else known.shape[1],
                                   "past_covariate_rows": 0 if past is None else past.shape[1],
                                   **residual_info,
                                   **({"precision": precision_module.describe(self.precision),
                                       "narrowed_fp64_ops": precision_guard.narrowed_fp64_ops} if precision_guard else {}),
                                   **({"feature_inputs": feat_report} if feat_report else {})})

    def latency_probe(self, batch: CaseBatch, repeats: int = 5) -> dict:
        """Warm single-case latency (median of `repeats`) on the first case of `batch`."""
        one = batch.subset(slice(0, 1))
        self.predict(one)  # warm-up
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            self.predict(one)
            times.append(time.perf_counter() - t0)
        return {"warm_single_case_ms_median": round(1000 * float(np.median(times)), 2), "repeats": repeats}
