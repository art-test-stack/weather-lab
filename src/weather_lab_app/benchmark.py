"""Saved-only Benchmark controls; edits never read predictions or apply a result."""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path

from weather_lab_app import zerogpu

import gradio as gr
import pandas as pd

from weather_lab.common import sha256_file
from weather_lab.saved_results import annual_temperature, calendar, horizon, matched, matrix_overview, one_forecast, window_mae
from weather_lab_app import plots, results
from weather_lab_app.labels import model_style
from weather_lab_app.results import station_label

KEYS = ("period", "cohort", "model", "target", "conditioning", "features", "rag", "selected",
        "variable", "station", "split", "lead_mode", "spread", "inspect_station", "origin",
        "calendar_clock", "calendar_lead", "calendar_spread")
_LOCK = threading.Lock()


def draft(*values):
    return copy.deepcopy(dict(zip(KEYS, values)))


def weather_only(c):
    return (c["conditioning"] == "none" and c["prediction_target"] == "weather"
            and not any(f["name"] == "resid" for f in c["features"]))


def matching(catalog, d):
    """Filter recorded configurations, never manufacture combinations from controls."""
    out = []
    for path, record in catalog.items():
        if record.get("period", "original") != d.get("period", "original"):
            continue
        c = record["config"]
        feature_keys = [f["name"] for f in c["features"]] + (["calendar"] if c["calendar"] else [])
        if d["cohort"] == "weather" and not weather_only(c):
            continue
        if any(d[key] != "ALL" and d[key] != value for key, value in (
            ("model", c["model"]), ("target", c["prediction_target"]), ("conditioning", c["conditioning"]),
            ("rag", c.get("retrieval_method", "none")))):
            continue
        if d["features"] == "none" and feature_keys:
            continue
        if d["features"] not in ("ALL", "none") and d["features"] not in feature_keys:
            continue
        out.append((record["label"], path))
    return out


def defaults(catalog, split):
    wanted = ["Timestral-209M/raw", "Timestral-209M/archived-arome",
              "Timestral-209M/residual-prediction", "t0-gamma/residual-prediction"]
    selected = [next(p for p, r in catalog.items() if r["summary"].get("configuration_id") == name)
                for name in wanted if any(r["summary"].get("configuration_id") == name for r in catalog.values())]
    return dict(period="original", cohort="arome", model="ALL", target="ALL", conditioning="ALL", features="ALL", rag="ALL",
                selected=selected or list(catalog)[:4], variable="t", station="ALL", split=split,
                lead_mode="at", spread=True, inspect_station="07149", origin="",
                calendar_clock="valid_time", calendar_lead="all", calendar_spread=False)


def feedback(d, applied, guard):
    pending = applied is None or d != applied["draft"]
    text = "Changes pending — click Run saved comparison. Displayed results are unchanged." if pending else "Showing the applied saved comparison."
    if not d["selected"]:
        text += " Select at least one saved configuration."
    return text, gr.update(interactive=bool(d["selected"]) and not guard["busy"],
                           value="Reading saved results…" if guard["busy"] else "Run saved comparison")


def begin(*values):
    *vals, applied, guard = values
    with _LOCK:
        if guard["busy"]:
            raise gr.Error("A saved comparison is already being read in this session")
        guard["busy"] = True
    return {"draft": draft(*vals), "previous": applied}, gr.update(interactive=False), "Reading saved results…"


def data_key(d):
    return d.get("period", "original"), tuple(d["selected"]), d["cohort"], d["variable"], d["station"], d["split"]


def _source(run):
    hashes = run.run["source_sha256"]
    return run.run["source_suite"], hashes["manifest.json"], hashes["targets.parquet"]


def saved_run(path, catalog):
    run = catalog[path].get("saved_run")
    if run is not None:
        from weather_lab_app.studies import verified_joint
        return verified_joint(run)
    return results.verified_run(Path(path))


def _read_horizon(request, catalog):
    """Explicit saved-only worker. Presentation-only Runs reuse the applied row losses."""
    d, previous = request["draft"], request["previous"]
    try:
        allowed = {p for _, p in matching(catalog, d)}
        if not d["selected"] or not set(d["selected"]) <= allowed:
            raise ValueError("Select configurations present in this saved cohort and filter selection")
        if previous and data_key(d) == data_key(previous["draft"]):
            return {**previous, "draft": d}, "Applied presentation settings to the same saved predictions."
        runs, frames, names, styles, provenance = [], {}, {}, {}, []
        for number, path in enumerate(d["selected"]):
            record = catalog[path]
            run = saved_run(path, catalog)
            if run.run["forecast_config"] != record["config"]:
                raise ValueError("Saved discovery configuration differs from run provenance")
            if run.run["source_suite"] != record["summary"]["source_suite"]:
                raise ValueError("Saved discovery suite differs from run provenance")
            digest = record["summary"].get("run_json_sha256")
            if digest and sha256_file(run.path / "run.json") != digest:
                raise ValueError("Saved discovery run checksum differs")
            if runs and _source(run) != _source(runs[0]):
                raise ValueError("Saved configurations belong to different suites or source case/target sets")
            runs.append(run)
            frames[path] = run.point_predictions(run.models[-1], d["variable"])
            names[path] = record["label"]
            base = model_style(run.models[-1])
            if record["config"]["model"].startswith("Timestral-"):
                base = model_style("timestral-209m-mv-cal" + ("-arome-archived" if not weather_only(record["config"]) else ""))
            styles[path] = (base[0], ["solid", "dash", "dot", "dashdot"][number % 4], base[2])
            counts = sorted({info["n_cases"] for info in run.run.get("case_info", {}).values() if "n_cases" in info})
            provenance.append({"Configuration": record["label"], "Run": run.run["run_id"],
                               "Checkpoint revision": run.run["checkpoint"]["revision"],
                               "Windows per model call (recorded)": str(counts) if counts else "not recorded",
                               "Saved configuration": json.dumps(record["config"], sort_keys=True),
                               "Run SHA-256": sha256_file(run.path / "run.json")})
        source, reference = runs[0], None
        if d["cohort"] == "arome":
            reference = next((r for r in runs if "arome-raw" in r.models), None)
            if reference is None:
                refpath = next((p for p, r in catalog.items() if not weather_only(r["config"])), None)
                if refpath is None:
                    raise ValueError("Saved AROME reference is unavailable; select broader weather-only coverage")
                reference = saved_run(refpath, catalog)
            if _source(reference) != _source(source):
                raise ValueError("AROME reference belongs to a different source case/target set")
            frames["arome-raw"] = reference.point_predictions("arome-raw", d["variable"])
            names["arome-raw"] = "AROME · fixed issued run"
            styles["arome-raw"] = model_style("arome-raw")
        targets, cases = source.targets(), source.cases()
        rows, support = matched(frames, targets, cases, d["variable"], d["station"], d["split"])
        temperature = frames if d["variable"] == "t" else {
            path: run.point_predictions(run.models[-1], "t") for path, run in zip(d["selected"], runs)}
        if d["variable"] != "t" and reference is not None:
            temperature["arome-raw"] = reference.point_predictions("arome-raw", "t")
        leaderboard, annual_support = annual_temperature(temperature, targets, cases, d["station"], d["split"])
        window_result = read_windows(reference, source, catalog, d, frames, targets, cases)
        return {"draft": d, "rows": rows, "support": support, "names": names, "styles": styles,
                "leaderboard": leaderboard, "annual_support": annual_support,
                "window_errors": window_result,
                "frames": frames, "targets": targets, "cases": cases,
                "reference_run": reference, "source_run": source,
                "provenance": pd.DataFrame(provenance)}, "Read saved predictions and targets; no inference, downloads or frozen-score writes."
    except Exception as exc:
        return None, f"Saved comparison unavailable: {type(exc).__name__}: {exc}. Displayed results are unchanged."


def read_windows(reference, source, catalog, d, frames, targets, cases):
    """Read each selected system's complete windows without intersecting their coverage."""
    predictions = dict(frames)
    try:
        if reference is None:
            path = next((p for p, r in catalog.items() if not weather_only(r["config"])), None)
            if path is None:
                raise ValueError("No saved AROME reference is installed")
            reference = saved_run(path, catalog)
        if _source(reference) != _source(source):
            raise ValueError("Saved AROME reference belongs to different source cases/targets")
        if "arome-raw" not in predictions:
            predictions["arome-raw"] = reference.point_predictions("arome-raw", d["variable"])
        reference_note = f"AROME reference: `{reference.run['run_id']}`; fixed saved issued runs, no later forecast updates."
    except Exception as exc:
        reference_note = f"AROME reference unavailable: {type(exc).__name__}: {exc}."
    try:
        tables, support = [], {}
        for model, points in predictions.items():
            table, support[model] = window_mae(points, targets, cases, d["variable"], d["station"], d["split"])
            tables.append(table.assign(model=model))
        return {"table": pd.concat(tables, ignore_index=True), "support": support, "reference_note": reference_note,
                "corrected": [p for p in d["selected"] if catalog[p]["config"]["prediction_target"] == "arome_error"]}
    except Exception as exc:
        return {"error": f"Forecast window diagnostic unavailable: {type(exc).__name__}: {exc}"}


def read_saved(request, catalog):
    result, message = _read_horizon(request, catalog)
    if result is None or not result["draft"]["origin"]:
        return result, message
    d, previous = result["draft"], request["previous"]
    if (previous and data_key(d) == data_key(previous["draft"])
            and d["origin"] == previous["draft"]["origin"]
            and d["inspect_station"] == previous["draft"]["inspect_station"]):
        return result, message
    try:
        case = result["cases"].set_index("case_id").loc[d["origin"]]
        if case.station != d["inspect_station"]:
            raise ValueError("Forecast origin does not belong to the selected inspector station")
        refpath = next((p for p, r in catalog.items() if not weather_only(r["config"])), None)
        ref = result["reference_run"] or (saved_run(refpath, catalog) if refpath else None)
        reference = None
        if ref is not None:
            if _source(ref) != _source(result["source_run"]):
                raise ValueError("Inspector AROME reference belongs to different source cases/targets")
            reference = ref.issued_reference(d["origin"], d["variable"])
        inspection = one_forecast(result["frames"], result["targets"], result["cases"],
                                  d["origin"], d["variable"], reference)
        availability = []
        for path in d["selected"]:
            saved = saved_run(path, catalog).case_availability()
            saved = saved[saved.case_id.eq(d["origin"])]
            availability.append({"Configuration": result["names"][path],
                                 "Status": saved.status.iloc[0] if len(saved) else "not recorded",
                                 "Reason": saved.reason.iloc[0] if len(saved) else "No saved case availability record"})
        result["inspection"] = inspection
        result["case_availability"] = pd.DataFrame(availability)
        result["inspection_error"] = ""
    except (ValueError, KeyError) as exc:
        result["inspection"] = None
        result["inspection_error"] = f"Forecast inspector unavailable: {exc}"
    return result, message


def apply(result, *values):
    *vals, previous, message = values
    if result is None:
        return previous, message, False
    if result["draft"] != draft(*vals):
        return previous, "Settings changed while reading. Click Run saved comparison to apply the current selection.", False
    return result, message, True


def support_text(applied):
    s, d = applied["support"], applied["draft"]
    cohort = "AROME-supported coverage (AROME required on every matched pair)" if d["cohort"] == "arome" else "Broader weather-only coverage (separate comparison)"
    return (f"**{cohort} · {'Temperature (°C)' if d['variable'] == 't' else 'Pressure (hPa)'}**\n\n"
            f"Eligible origins: {s['candidate_origin_start']} – {s['candidate_origin_end']}. "
            f"Matched origins: {s['origin_start']} – {s['origin_end']}; target valid times: {s['valid_start']} – {s['valid_end']} (UTC). "
            f"Stations: {', '.join(station_label(st) for st in s['stations']) or 'none'}. "
            f"**{s['windows']:,} matched windows · {s['observed_pairs']:,} observed pairs** over leads 1–48 h. "
            f"Scheduled windows: {s['scheduled_windows']:,}; eligible: {s['eligible_windows']:,}. "
            f"Excluded pairs: {s['excluded_pairs']:,} / {s['candidate_pairs']:,}, including {s['missing_target_pairs']:,} missing targets. "
            "Per-system exclusions below overlap and must not be added together.\n\n"
            "Each matched (window, lead) pair has equal weight. At lead h uses h only; Through lead h uses leads 1…h. "
            "Spread is ±1 population SD of absolute errors across windows at each lead (ddof=0), shown only for At lead. "
            "It is not a confidence interval. Overlapping hourly windows share observations and are dependent. "
            "Development replay, inspected configurations; no held-out validation or calibrated uncertainty claim.")


def render(applied, changed=True):
    if not changed or applied is None:
        return tuple(gr.skip() for _ in range(23))
    d = applied["draft"]
    table = horizon(applied["rows"], cumulative=d["lead_mode"] == "through")
    fig = plots.metric_by_lead(table, "mae", d["variable"], list(applied["names"]),
                               cumulative=d["lead_mode"] == "through", spread=d["spread"],
                               names=applied["names"], styles=applied["styles"])
    fig.update_xaxes(range=[1, 48], tickvals=[1, 6, 12, 18, 24, 30, 36, 42, 48])
    exclusions = pd.DataFrame(applied["support"]["exclusions"])
    exclusions["model"] = exclusions.model.map(applied["names"])
    table["model"] = table.model.map(applied["names"])
    return (support_text(applied), fig, table.drop(columns=["ci95_low", "ci95_high", "n_blocks"]), exclusions,
            applied["provenance"], *render_inspection(applied), *render_calendar(applied), *render_leaderboard(applied),
            *render_windows(applied),
            applied.get("matrix_note", gr.skip()),
            gr.update(value=overview_selection(applied["matrix"], d), visible=True) if applied.get("matrix")
            else gr.update(value=pd.DataFrame(), visible=False))


def render_windows(applied):
    saved = applied["window_errors"]
    if "error" in saved:
        return saved["error"], plots._empty(saved["error"]), pd.DataFrame(), plots._empty(saved["error"]), plots._empty(saved["error"])
    table = saved["table"].copy()
    names = {**applied["names"], "arome-raw": "AROME · fixed issued run"}
    complete = table[table.complete]
    counts = "\n".join(
        f"- **{names[model]}**: {s['complete_windows']:,} complete windows · {s['complete_windows'] * 48:,} observed pairs; "
        f"{s['incomplete_windows']:,} incomplete eligible windows; "
        f"{s['scheduled_windows'] - s['eligible_windows']:,} ineligible windows excluded."
        for model, s in saved["support"].items())
    note = ("Each model has one line: the equal-weight mean of available selected locations' complete 48-hour MAEs at each forecast origin. "
            "Each location's MAE uses all 48 absolute errors at leads 1–48 h. "
            "Missing or incomplete locations are excluded from that origin's mean; hover shows the contributing location count, which can vary. "
            "Consecutive hourly origins remain separate even when they share an issued AROME run. "
            f"Plotted origins: {complete.origin.min()} – {complete.origin.max()} UTC. "
            f"Stations: {', '.join(station_label(st) for st in complete.station.unique()) or 'none'}. "
            "Each system uses its own observed support and the applied station, split and variable; "
            "calendar lead/grouping controls do not restrict it. Coverage can differ between systems; this plot is not a ranking. "
            "Lines connect consecutive complete saved windows, including across missing origins; "
            "connecting segments do not represent scores at missing origins. "
            "Incomplete windows remain in the table with available-pair counts. "
            "Overlapping windows are dependent; no confidence intervals. "
            f"{saved['reference_note']}\n\n{counts}")
    fig = plots.forecast_windows(table, applied["draft"]["variable"], names=names, styles=applied["styles"])
    gains = plots.correction_gains(table, saved["corrected"], applied["draft"]["variable"],
                                  names=names, styles=applied["styles"])
    table["model"] = table.model.map(names)
    detail = table.rename(columns={"model": "Configuration", "case_id": "Saved window", "station": "Station", "origin": "Origin (UTC)",
                                   "mae": "48-hour MAE", "n": "Available pairs / 48", "complete": "Complete"})
    return note, fig, detail, *gains


def render_leaderboard(applied):
    table, s = applied["leaderboard"].copy(), applied["annual_support"]
    cohort = "AROME-supported" if applied["draft"]["cohort"] == "arome" else "broader weather-only"
    note = (f"**Temperature MAE · 2026 forecast origins (UTC) · {cohort}.** "
            "Selected configurations, equal weight per matched (window, lead) pair over leads 1–48 h. "
            f"Matched origins: {s['origin_start']} – {s['origin_end']}; valid times: {s['valid_start']} – {s['valid_end']}. "
            f"Stations: {', '.join(station_label(st) for st in s['stations']) or 'none'}. "
            f"**{s['windows']:,} windows · {s['observed_pairs']:,} identical observed pairs** per system. "
            f"{s['excluded_pairs']:,} excluded / {s['candidate_pairs']:,} candidate pairs "
            f"({s['missing_target_pairs']:,} missing targets). "
            "Available saved coverage only; this is not a complete-year or held-out validation score.")
    fig = plots.comparison_bars(table, "mae", "t", "arome-raw", names=applied["names"], styles=applied["styles"])
    table["model"] = table.model.map(applied["names"])
    table = table.rename(columns={"model": "Configuration", "mae": "Temperature MAE (°C)",
                                  "n": "Observed pairs", "n_cases": "Windows"})
    return note, fig, table.round(4)


def render_inspection(applied):
    inspection = applied.get("inspection")
    if inspection is None:
        return applied.get("inspection_error", "Select a station and origin, then Run saved comparison."), plots._empty("No saved forecast selected"), pd.DataFrame()
    curves, obs, case, errors, support = inspection
    names = {**applied["names"], "arome-raw": "AROME · fixed issued run"}
    fig = plots.forecast_figure(curves, obs, case, applied["draft"]["variable"], list(names), None,
                                context_hours=0, error_mode="signed", error_rows=errors,
                                names=names, styles=applied["styles"])
    fig.update_xaxes(range=[case.origin, case.origin + pd.Timedelta(hours=48)])
    ar = curves[curves.model.eq("arome-raw") & curves.point.notna()]
    issue = (f"AROME initialization: {ar.arome_run.iloc[0]}; assumed available: {ar.arome_available_at.iloc[0]}. "
             f"Available AROME issue-relative leads: {ar.arome_lead_h.min():g}–{ar.arome_lead_h.max():g} h. "
             if len(ar) and "arome_run" in ar else "AROME issued-run forecast unavailable at this origin. ")
    note = (f"**{station_label(case.station)} · origin {case.origin} UTC · 48-hour saved forecast.** " + issue
            + f"Signed errors (forecast − observation) use {support['observed_pairs']} identical observed pairs. "
            "Upper curves retain available forecasts and gaps; no confidence or forecast bands are drawn. "
            "AROME is a single saved issue, never updated after the origin. Archive release/revision timestamps are unavailable; availability assumes a 3-hour delay.")
    if applied["draft"]["cohort"] == "weather":
        note += " AROME is context only in this broader weather-only inspector; its errors are not included."
    table = curves.merge(obs.rename(columns={"time": "valid_time"}), on="valid_time", how="left")
    table = table.merge(errors[["model", "lead_h", "err"]], on=["model", "lead_h"], how="left")
    table["model"] = table.model.map(names)
    table = table.merge(applied["case_availability"], left_on="model", right_on="Configuration", how="left")
    columns = ["model", "lead_h", "valid_time", "point", "observed", "err", "Status", "Reason"]
    columns += [c for c in ("arome_run", "arome_available_at", "arome_lead_h") if c in table]
    return note, fig, table[columns]


def origin_choices(cases, station):
    return [(f"{c.origin:%Y-%m-%d %H:%M} UTC", c.case_id)
            for c in cases[cases.station.eq(station)].sort_values("origin").itertuples()]


def render_calendar(applied):
    d, support = applied["draft"], applied["support"]
    lead = None if d["calendar_lead"] == "all" else int(d["calendar_lead"])
    start, end = support["candidate_origin_start"], support["candidate_origin_end"]
    if d["calendar_clock"] == "valid_time":
        start += pd.Timedelta(hours=lead or 1)
        end += pd.Timedelta(hours=lead or 48)
    tables = calendar(applied["rows"], d["calendar_clock"], lead, start, end)
    audit = pd.DataFrame(support["lead_support"])
    if lead is not None:
        audit = audit[audit.lead_h.eq(lead)]
    expected, observed, pairs = (int(audit[c].sum()) for c in ("candidate_pairs", "observed_target_pairs", "matched_pairs"))
    sel = applied["rows"] if lead is None else applied["rows"][applied["rows"].lead_h.eq(lead)]
    clock = "target valid time" if d["calendar_clock"] == "valid_time" else "forecast origin"
    note = (f"**Calendar grouped by {clock} in UTC · {'all leads 1–48 h' if lead is None else f'lead {lead} h only'}.** "
            f"{sel.case_id.nunique():,} windows · {pairs:,} matched observed pairs; {expected - pairs:,} excluded pairs, "
            f"including {expected - observed:,} missing targets and {observed - pairs:,} observed pairs without every selected prediction. "
            f"Matched {clock}: {sel[d['calendar_clock']].min()} – {sel[d['calendar_clock']].max()}. "
            "Stations and coverage cohort are those shown above.\n\n"
            "Daily MAE, monthly MAE and the hour-of-day profile each give every matched (window, lead) pair equal weight within the bucket. "
            "Monthly MAE is computed from pairs, not from daily means. With all 48 leads, windows with more observed pairs receive more weight. "
            "Spread in each bucket is ±1 population SD of those same absolute errors (ddof=0); monthly SD appears in the table. "
            "These are descriptive spreads, not confidence intervals; overlapping windows are dependent. Empty buckets remain gaps.")
    daily = plots.calendar_errors(tables["day"], d["variable"], "day", d["calendar_clock"],
                                   d["calendar_spread"], applied["names"], applied["styles"])
    hourly = plots.calendar_errors(tables["hour"], d["variable"], "hour", d["calendar_clock"],
                                    True, applied["names"], applied["styles"])
    for table in tables.values():
        table["model"] = table.model.map(applied["names"])
    detail = pd.concat([table.assign(period=period) for period, table in tables.items()], ignore_index=True)
    monthly = tables["month"].rename(columns={"bucket": "Month (UTC)", "mae": "MAE", "spread": "Population SD of absolute errors",
                                               "n": "Observed pairs", "n_cases": "Windows"})
    return note, daily, monthly.round(4), hourly, detail


def overview(suite, catalog, run, saved=None):
    """Prepare the fixed matrix selector from verified frozen aggregates, once at build time."""
    saved = saved if saved is not None else results.saved_matrix(suite, catalog)
    if saved is None:
        raise ValueError("No frozen all-configuration comparison is installed locally or on the mounted bucket")
    configurations = saved["provenance"]["configurations"]
    models = [*configurations, "arome-raw", "persistence"]
    cases = run.cases()
    table, support = matrix_overview(saved["scores"], saved["support"], cases, models, run.splits[-1])
    scheduled = cases[cases.split.eq(run.splits[-1])]
    names = {m: m.replace("/", " · ").replace("-prediction", " prediction") for m in configurations}
    names.update({"arome-raw": "AROME · reference", "persistence": "Persistence · reference"})
    table["model"] = table.model.map(names)
    table = table.rename(columns={"model": "Configuration", "t_mae": "Temperature MAE (°C)",
                                  "pmer_mae": "Pressure MAE (hPa)", "t_pairs": "Temperature pairs", "pmer_pairs": "Pressure pairs"})
    table = table[["Configuration", "Temperature MAE (°C)", "Pressure MAE (hPa)", "Temperature pairs", "Pressure pairs"]]
    routes = {names[m]: path for m, path in saved["paths"].items()}
    note = (f"**{len(configurations)} saved configurations + AROME and persistence · frozen 2026 matrix · "
            f"split `{run.splits[-1]}` · all stations · leads 1–48 h.** "
            "Temperature and pressure are separate comparisons, each on identical observed pairs across every matrix system. "
            "These fixed scores do not change with the plot filters. Selected-subset plots below may have broader support.\n\n")
    for variable, label in (("t", "Temperature"), ("pmer", "Pressure")):
        s = support[variable]
        note += (f"{label}: **{s['pairs']:,} pairs · {s['windows']:,} windows**; "
                 f"origins {s['origin_start']} – {s['origin_end']}; valid times {s['valid_start']} – {s['valid_end']} UTC; "
                 f"stations {', '.join(station_label(st) for st in s['stations'])}; "
                 f"{len(scheduled) * 48 - s['pairs']:,} scheduled pairs outside frozen common support.\n\n")
    note += ("Click a configuration row to add/remove it from the pending plot selection, then **Run saved comparison**. "
             "AROME is required in the AROME-supported cohort; persistence is a table-only reference. "
             "Older standalone replays remain in the sidebar selector. Development replay; overlapping windows are dependent, no held-out validation claim.")
    return {"table": table, "routes": routes, "note": note}


def overview_selection(matrix, d):
    if matrix is None:
        return gr.skip()
    table = matrix["table"].copy()
    table.insert(0, "Plot", table.Configuration.map(matrix["routes"]).isin(d["selected"]))
    return table.style.format({"Temperature MAE (°C)": "{:.4f}", "Pressure MAE (hPa)": "{:.4f}"}, na_rep="Unavailable")


def build(suite, run, demo, *, catalog=None, saved_matrix=None, autoload=True, periods=None):
    catalog = results.saved_configurations(suite) if catalog is None else catalog
    gr.Markdown("## Compare saved configurations\nSaved predictions and targets only. Change settings, then click **Run saved comparison**.")
    if not catalog:
        gr.Markdown("No saved hourly 48-hour configurations found locally or on the mounted bucket. "
                    "After explicitly publishing or installing results, restart the app to discover them. This panel never downloads results.")
        return None
    periods = periods or {"original": {"label": "Saved period", "suite": suite, "run": run, "saved_matrix": saved_matrix}}
    cases = {key: p["run"].cases() for key, p in periods.items() if "error" not in p}
    matrices, notes, initial = {}, {}, {}
    for key, record in periods.items():
        subset = {path: r for path, r in catalog.items() if r.get("period", "original") == key}
        if "error" in record:
            notes[key] = f"Saved period unavailable: {record['error']}"
            continue
        current = record["run"]
        d = defaults(subset, current.splits[-1])
        d["period"] = key
        d["inspect_station"] = current.stations()[0]["id"]
        origins = origin_choices(cases[key], d["inspect_station"])
        d["origin"] = origins[max(0, len(origins) - 49)][1] if origins else ""
        availability = current.case_availability()
        if {"arome_48h_available", "verified_targets"} <= set(availability):
            supported = set(availability.loc[availability.arome_48h_available & availability.verified_targets.ge(96), "case_id"])
            d["origin"] = next((value for _, value in reversed(origins) if value in supported), d["origin"])
        initial[key] = d
        try:
            matrices[key] = overview(record["suite"], subset, current, record.get("saved_matrix"))
            notes[key] = matrices[key]["note"]
        except Exception as exc:
            matrices[key] = None
            notes[key] = f"All-configuration table unavailable: {exc}. Saved subset comparisons remain available below."
        if record.get("notice"):
            notes[key] += "\n\n" + record["notice"]
    default_period = "later" if initial.get("later", {}).get("selected") else "original"
    d0 = initial[default_period]
    matrix = matrices.get(default_period)
    origins = origin_choices(cases[default_period], d0["inspect_station"])
    gr.Markdown("### All saved matrix configurations · temperature and pressure")
    matrix_note = gr.Markdown(notes[default_period])
    matrix_table = gr.Dataframe(overview_selection(matrix, d0) if matrix else pd.DataFrame(), interactive=False,
        visible=matrix is not None, label="Click rows to choose configurations for the plots below", elem_id="matrix-selector",
        datatype=["bool", "str", "number", "number", "number", "number"], max_height=500, wrap=True, show_search="filter")
    status = gr.Markdown()
    applied, guard = gr.State(None), gr.State({"busy": autoload})
    request, pending, changed = gr.State(None), gr.State(None), gr.State(True)
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=290, elem_id="benchmark-config"):
            period = gr.Dropdown([(p["label"], key) for key, p in periods.items()], value=default_period,
                                 label="Period", visible=len(periods) > 1)
            cohort = gr.Radio([("AROME-supported", "arome"), ("Broader weather-only", "weather")], value=d0["cohort"], label="Coverage cohort")
            variable = gr.Radio([("Temperature · °C", "t"), ("Pressure · hPa", "pmer")], value="t", label="Prediction variable")
            with gr.Accordion("Filter saved configurations", open=False):
                model = gr.Dropdown(["ALL"] + sorted({r["config"]["model"] for r in catalog.values()}), value="ALL", label="Model")
                target = gr.Dropdown([("All", "ALL"), ("Direct weather", "weather"), ("AROME residual", "arome_error")], value="ALL", label="Prediction target")
                conditioning = gr.Dropdown(["ALL"] + sorted({r["config"]["conditioning"] for r in catalog.values()}), value="ALL", label="AROME conditioning")
                features = gr.Dropdown(["ALL", "none", "calendar"] + sorted({f["name"] for r in catalog.values() for f in r["config"]["features"]}), value="ALL", label="Feature / calendar inputs")
                rag = gr.Dropdown(["ALL"] + sorted({r["config"].get("retrieval_method", "none") for r in catalog.values()}), value="ALL", label="RAG")
            selected = gr.Dropdown(matching(catalog, d0), value=d0["selected"], multiselect=True, label="Saved configurations to compare")
            station = gr.Dropdown([("All stations", "ALL")] + [(station_label(s["id"]), s["id"]) for s in run.stations()], value="ALL", label="Station")
            split = gr.Dropdown(run.splits, value=d0["split"], label="Saved split", visible=len(run.splits) > 1)
            lead_mode = gr.Radio([("At lead", "at"), ("Through lead", "through")], value="at", label="Horizon aggregation")
            spread = gr.Checkbox(True, label="±1 SD bars (At lead only)")
            inspect_station = gr.Dropdown([(station_label(s["id"]), s["id"]) for s in run.stations()], value=d0["inspect_station"], label="Inspect station")
            origin = gr.Dropdown(origins, value=d0["origin"], label="Forecast origin to inspect (UTC)")
            calendar_clock = gr.Radio([("Target valid time", "valid_time"), ("Forecast origin", "origin")], value="valid_time", label="Calendar grouping (UTC)")
            calendar_lead = gr.Dropdown([("All 48 leads", "all")] + [(f"Lead {h} h", str(h)) for h in range(1, 49)], value="all", label="Calendar lead selection")
            calendar_spread = gr.Checkbox(False, label="Daily ±1 SD bars")
            button = gr.Button("Run saved comparison", variant="primary", interactive=bool(d0["selected"]) and not autoload)
        with gr.Column(scale=3, min_width=500, elem_id="benchmark-results"):
            message = gr.Markdown()
            gr.Markdown("### 2026 temperature leaderboard")
            leaderboard_note, leaderboard_plot = gr.Markdown(), gr.Plot(show_label=False)
            leaderboard_table = gr.Dataframe(interactive=False, label="Selected configurations · matched temperature pairs")
            gr.Markdown("### Error versus forecast horizon")
            scope, figure = gr.Markdown(), gr.Plot(show_label=False)
            with gr.Accordion("Matched support, saved configuration and provenance", open=False):
                table = gr.Dataframe(interactive=False, label="Horizon MAE and descriptive spread")
                exclusions = gr.Dataframe(interactive=False, label="Exclusions (overlapping counts)")
                provenance = gr.Dataframe(interactive=False, label="Original saved provenance")
            gr.Markdown("### Hour-of-day MAE")
            calendar_note, hourly_plot = gr.Markdown(), gr.Plot(show_label=False)
            gr.Markdown("### Error over the calendar")
            daily_plot = gr.Plot(show_label=False)
            monthly_table = gr.Dataframe(interactive=False, label="Monthly MAE and population SD (same units as the selected variable)")
            with gr.Accordion("Calendar pairs, window counts and spread", open=False):
                calendar_table = gr.Dataframe(interactive=False)
            gr.Markdown("### Error per 48-hour forecast window")
            window_note, window_plot = gr.Markdown(), gr.Plot(show_label=False)
            gr.Markdown("### Signed AROME correction gain\n"
                        "AROME MAE − corrected MAE, paired on the same complete 48-hour windows and observations, "
                        "then averaged equally across matched locations at each origin. "
                        "Positive improves AROME; zero means no improvement; negative degrades AROME. "
                        "Each selected residual-prediction model uses its own matched locations.")
            signed_gain_plot = gr.Plot(show_label=False)
            gr.Markdown("### Absolute AROME correction gain\n"
                        "Absolute value of the signed gain at each origin; magnitude includes both improvements and degradations.")
            absolute_gain_plot = gr.Plot(show_label=False)
            with gr.Accordion("Model windows and incomplete coverage", open=False):
                window_table = gr.Dataframe(interactive=False)
            gr.Markdown("### Inspect one saved forecast")
            inspection_note, inspection_plot = gr.Markdown(), gr.Plot(show_label=False)
            with gr.Accordion("Saved forecast values, signed errors and availability", open=False):
                inspection_table = gr.Dataframe(interactive=False)
    controls = [period, cohort, model, target, conditioning, features, rag, selected, variable, station, split, lead_mode, spread,
                inspect_station, origin, calendar_clock, calendar_lead, calendar_spread]
    outputs = [scope, figure, table, exclusions, provenance, inspection_note, inspection_plot, inspection_table,
               calendar_note, daily_plot, monthly_table, hourly_plot, calendar_table,
               leaderboard_note, leaderboard_plot, leaderboard_table, window_note, window_plot, window_table,
               signed_gain_plot, absolute_gain_plot, matrix_note, matrix_table]

    def edit(*values):
        *vals, current, busy = values
        d = draft(*vals)
        choices = matching(catalog, d)
        d["selected"] = [p for p in d["selected"] if p in {p for _, p in choices}]
        origins = origin_choices(cases[d["period"]], d["inspect_station"]) if d["period"] in cases else []
        if d["origin"] not in {v for _, v in origins}:
            d["origin"] = origins[max(0, len(origins) - 49)][1] if origins else ""
        displayed = current["draft"]["period"] if current else default_period
        table_update = overview_selection(matrices.get(displayed), d) if displayed == d["period"] else gr.skip()
        return (gr.update(choices=choices, value=d["selected"]), gr.update(choices=origins, value=d["origin"]),
                *feedback(d, current, busy), table_update)

    def change_period(*values):
        *vals, current, busy = values
        d = draft(*vals)
        start = initial.get(d["period"])
        if start:
            d.update(selected=start["selected"], origin=start["origin"], split=start["split"])
        else:
            d.update(selected=[], origin="")
        updates = list(edit(*[d[k] for k in KEYS], current, busy))
        if not start:
            updates[2] = notes[d["period"]] + ". Displayed results are unchanged."
        return (*updates, gr.update(choices=periods[d["period"]]["run"].splits, value=d["split"]) if start else gr.skip())

    def choose(evt: gr.SelectData, *values):
        *vals, current, busy = values
        d = draft(*vals)
        matrix = matrices.get(d["period"])
        displayed = current["draft"]["period"] if current else default_period
        if displayed != d["period"]:
            return gr.skip(), gr.skip(), "Period change pending — click Run saved comparison.", feedback(d, current, busy)[1], gr.skip()
        # Route by the row's stable label, including after client-side filtering or sorting.
        name = evt.row_value[1] if evt.row_value and len(evt.row_value) > 1 else None
        path = matrix["routes"].get(name) if matrix else None
        allowed = {p for _, p in matching(catalog, d)}
        if path is None or path not in allowed:
            reason = ("This reference or unavailable run cannot be selected here." if path is None else
                      "This configuration is excluded by the current cohort or saved-configuration filters. Adjust those first.")
            return gr.skip(), gr.skip(), reason + " " + feedback(d, current, busy)[0], feedback(d, current, busy)[1], overview_selection(matrix, d)
        d["selected"] = [p for p in d["selected"] if p != path] if path in d["selected"] else [*d["selected"], path]
        return edit(*[d[k] for k in KEYS], current, busy)

    def worker(captured):
        result, message = read_saved(captured, catalog)
        if result is not None:
            key = result["draft"]["period"]
            result.update(matrix=matrices.get(key), matrix_note=notes[key])
        elif periods[captured["draft"]["period"]].get("error"):
            message = notes[captured["draft"]["period"]]
        return result, message

    def finish(*values):
        *vals, current, busy = values
        with _LOCK:
            busy["busy"] = False
        return feedback(draft(*vals), current, busy)

    for control in controls[1:]:
        control.input(edit, controls + [applied, guard], [selected, origin, status, button, matrix_table], queue=False, show_progress="hidden")
    period.input(change_period, controls + [applied, guard], [selected, origin, status, button, matrix_table, split],
                 queue=False, show_progress="hidden")
    matrix_table.select(choose, controls + [applied, guard], [selected, origin, status, button, matrix_table],
                        queue=False, show_progress="hidden")
    (button.click(begin, controls + [applied, guard], [request, button, message], trigger_mode="once", queue=False)
     .success(worker, request, [pending, message], concurrency_limit=1)
     .then(apply, [pending] + controls + [applied, message], [applied, message, changed])
     .then(render, [applied, changed], outputs)
     .then(finish, controls + [applied, guard], [status, button], queue=False))
    if autoload:
        (demo.load(lambda: worker({"draft": d0, "previous": None}), None, [pending, message])
         .then(apply, [pending] + controls + [applied, message], [applied, message, changed])
         .then(render, [applied, changed], outputs)
         .then(finish, controls + [applied, guard], [status, button], queue=False))
    else:
        status.value = "Choose saved configurations and an origin, then click Run saved comparison."
    return {"draft": controls, "applied": applied, "run": button, "render": outputs, "submission": guard,
            "captured_request": request, "catalog": catalog, "matrix": matrix_table, "matrix_data": matrix,
            "period": period, "change_period": change_period, "worker": worker, "initial": initial}
