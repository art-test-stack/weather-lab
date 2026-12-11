"""Historical growing-corpus replay; retrieval and parent scaling stay unchanged.

Publication times are replay assumptions, never evidence of live availability.
Only the existing retrieval masks can admit a window, strictly after verification.
"""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from weather_lab.common import ROOT, git_revision, read_json, source_fingerprints, write_json
from weather_lab.data.inputs import hourly_inputs
from weather_lab.data.archive import issued_forecasts, observations
from weather_lab.rag.arome_error import INDEX_SOURCES, ErrorIndex, vector
from weather_lab.data.inputs import make_batch
from weather_lab.rag.index import Index, METHODS, embedding, load_index
from weather_lab.storage.artifacts import Store

POLICY = "growing-historical-replay-v1"
DESTINATION = ROOT / "data/evidence/growing-rag"


def build(obs, issued, parent_path, *, destination=None):
    """Extend the immutable parent from versioned historical station and issued-run tables."""
    code_provenance = source_fingerprints('rag.growing', *INDEX_SOURCES)
    parent = load_index(Path(parent_path))
    destination = destination or Store(root=DESTINATION)
    if not destination.local_only:
        raise ValueError("growing historical indexes must be stored locally")
    kind = parent.meta.get("kind", "weather")
    if kind not in ("weather", "arome_error"):
        raise ValueError("unsupported parent index")
    t, h, delay = (parent.meta[k] for k in ("context_hours", "horizon_hours", "observation_delay_hours"))
    variables = parent.meta["variables"]
    obs = observations(obs, variables)
    issued = issued_forecasts(issued)
    if parent.meta["retrieval"].get("stride_hours") != 1:
        raise ValueError("growing replay supports the saved hourly retrieval indexes only")
    indexed = set(zip(parent.windows.station, parent.windows.origin))
    payload, windows, vectors, exclusions = [], [], {m: [] for m in METHODS}, []
    for station, measured in obs.groupby("station", sort=True):
        measured = measured.sort_values("time")
        table = measured.set_index("time")
        forecasts = issued[issued.station.eq(station)]
        first = max(pd.Timestamp("2026-01-01", tz="UTC"), measured.time.min() + pd.Timedelta(hours=t + delay - 1))
        last = measured.time.max() - pd.Timedelta(hours=h - delay)
        for origin in pd.date_range(first, last, freq="h"):
            stored_origin = origin - pd.Timedelta(hours=delay) if kind == "weather" else origin
            if (station, stored_origin) in indexed:
                continue
            case = pd.Series({"station": station, "origin": origin}, name=f"{station}/{origin.isoformat()}")
            try:
                past = measured[measured.time.le(origin - pd.Timedelta(hours=delay))]
                if kind == "weather":
                    batch = hourly_inputs(past, pd.DataFrame([{"case_id": case.name, **case.to_dict()}]),
                                          variables, t, h - delay, delay)
                    vintage = None
                else:
                    relevant = forecasts[forecasts.available_at.le(origin) & forecasts.run.le(origin)]
                    batch, vintage = make_batch(past, relevant, case, variables, t, h - delay, delay, parent.meta["product"])
                future = pd.to_datetime(batch.future_times[0], utc=True)
                truth = table.reindex(future)[variables].to_numpy(np.float32).T
                if not np.isfinite(truth).all():
                    raise ValueError("continuation is not fully measured and qualified")
                available = future[-1] + pd.Timedelta(hours=delay)
                row = {"station": station, "origin": stored_origin, "payload_end": future[-1],
                       "available_at": available}
                if kind == "weather":
                    block = np.concatenate([batch.history[0], truth], axis=1)
                    if not np.isfinite(block).all():
                        raise ValueError("weather memory requires complete measured context")
                    queries = {m: embedding(batch.history[0, :, -parent.meta["query_hours"]:], parent.scale, m) for m in METHODS}
                else:
                    queries = {m: vector(batch, parent.scale, parent.meta["query_hours"],
                        parent.meta["forecast_query_hours"], delay, m) for m in METHODS}
                    errors = truth - batch.arome[0]
                    block = np.concatenate([batch.history[0] - batch.arome_inputs.history[0], errors], axis=1)
                    row.update(run=pd.Timestamp(vintage["run"]), forecast_available_at=pd.Timestamp(vintage["available_at"]))
                    for j, variable in enumerate(variables):
                        scored = errors[j, delay:]
                        row[f"mae_{variable}"], row[f"bias_{variable}"] = float(abs(scored).mean()), float(scored.mean())
                if block.shape != parent.payload.shape[1:]:
                    raise ValueError("candidate payload differs from the parent protocol")
                payload.append(block)
                windows.append(row)
                for method in METHODS:
                    vectors[method].append(queries[method])
            except ValueError as exc:
                exclusions.append({"station": station, "origin": str(origin), "reason": str(exc)})
    sources = sorted(set(obs.observation_version) | set(issued.forecast_version))
    temp = ROOT / ".tmp/codex/growing-rag"
    temp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp) as tmp:
        out = Path(tmp)
        pd.DataFrame(windows, columns=list(parent.windows.columns)).to_parquet(out / "windows.parquet", index=False)
        np.save(out / "payload.npy", np.stack(payload).astype(np.float32) if payload else
                np.empty((0, *parent.payload.shape[1:]), np.float32), allow_pickle=False)
        for method in METHODS:
            np.save(out / f"vectors-{method}.npy", np.stack(vectors[method]).astype(np.float32) if vectors[method] else
                    np.empty((0, parent.vectors[method].shape[1]), np.float32), allow_pickle=False)
        write_json(out / "index.json", {"version": 1, "policy": POLICY, "parent_index": parent.ident,
            "new_windows": len(windows), "source_records": sources, "exclusions": exclusions,
            "observation_availability": f"Historical assumption: validity plus {delay} hours; original revisions unavailable",
            "forecast_availability": "Retained named-run source evidence or explicitly labelled source assumptions",
            "code_revision": git_revision(), **code_provenance})
        return destination.put("indexes", out)


class GrowingIndex:
    """Local-only extension using the parent's exact retrieval implementations."""
    def __init__(self, path, parent):
        path = Path(path)
        self.ident = Store.verify(path)["id"]
        metadata = read_json(path / "index.json")
        if metadata.get("version") != 1 or metadata.get("policy") != POLICY or metadata.get("parent_index") != parent.ident:
            raise ValueError("growing index policy or parent identity differs")
        extra = pd.read_parquet(path / "windows.parquet")
        for name in ("origin", "payload_end", "available_at", "run", "forecast_available_at"):
            if name in extra:
                extra[name] = pd.to_datetime(extra[name], utc=True)
        blocks = np.load(path / "payload.npy", mmap_mode="r", allow_pickle=False)
        additions = {m: np.load(path / f"vectors-{m}.npy", mmap_mode="r", allow_pickle=False) for m in METHODS}
        if (len(extra) != metadata["new_windows"] or blocks.shape != (len(extra), *parent.payload.shape[1:])
                or any(a.shape != (len(extra), parent.vectors[m].shape[1]) or not np.isfinite(a).all() for m, a in additions.items())):
            raise ValueError("invalid growing index arrays")
        delay = pd.Timedelta(hours=parent.meta["observation_delay_hours"])
        if not (extra.available_at == extra.payload_end + delay).all():
            raise ValueError("growing memory was available before its verification delay")
        kind = parent.meta.get("kind", "weather")
        horizon = pd.Timedelta(hours=parent.meta["horizon_hours"])
        expected_end = extra.origin + horizon - (delay if kind == "arome_error" else pd.Timedelta(0))
        if not extra.payload_end.eq(expected_end).all():
            raise ValueError("growing memory continuation differs from parent horizon")
        if kind == "weather" and not np.isfinite(blocks).all():
            raise ValueError("weather continuations must be measured, never filled")
        if kind == "arome_error" and not ((extra.run < extra.origin) & (extra.forecast_available_at <= extra.origin)).all():
            raise ValueError("error memory has no eligible issued vintage")
        self.windows = pd.concat([parent.windows, extra], ignore_index=True)
        if self.windows.duplicated(["station", "origin"]).any():
            raise ValueError("duplicate growing memory cases")
        self.payload = np.concatenate([parent.payload, blocks])
        self.vectors = {m: np.concatenate([parent.vectors[m], additions[m]]) for m in METHODS}
        self.scale = parent.scale.copy()
        self.meta = {**parent.meta, "policy": POLICY, "parent_index": parent.ident, "growing_evidence": metadata}
        if metadata.get("evaluation_archive_id"):
            self.meta["archive_id"] = metadata["evaluation_archive_id"]

    def retrieve(self, batch, method="shape", k=5):
        implementation = ErrorIndex.retrieve if self.meta.get("kind") == "arome_error" else Index.retrieve
        return implementation(self, batch, method, k)
