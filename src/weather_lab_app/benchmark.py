"""Saved-only Benchmark controls; edits never read predictions or apply a result."""
from __future__ import annotations

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from weather_lab_app import zerogpu

import gradio as gr
import pandas as pd

from weather_lab.evaluation.saved_results import KEYS as PAIR_KEYS
from weather_lab.evaluation.saved_results import (
    annual_temperature, calendar, horizon, mae_summary, matched, matrix_overview, one_forecast, release_errors,
    summarize_windows,
)
from weather_lab_app import benchmark_sources, plots, results
from weather_lab_app.labels import MODEL_RELEASE_DATES, model_style, unit
from weather_lab_app.results import station_label

KEYS = ("cohort", "model", "target", "conditioning", "features", "rag", "selected",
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
        c = record["config"]
        feature_keys = [f["name"] for f in c["features"]] + (["calendar"] if c["calendar"] else [])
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
    return dict(cohort="arome", model="ALL", target="ALL", conditioning="ALL", features="ALL", rag="ALL",
                selected=selected or list(catalog)[:4], variable="t", station="ALL", split=split,
                lead_mode="at", spread=True, inspect_station="07149", origin="",
                calendar_clock="valid_time", calendar_lead="all", calendar_spread=False)


def feedback(d, applied, guard):
    pending = applied is None or d != applied["draft"]
    text = "Changes pending — click Run saved comparison. Displayed results are unchanged." if pending else "Showing the applied saved comparison."
    if guard["busy"]:
        text = "Reading saved results…"
    if not d["selected"]:
        text += " Select at least one saved configuration."
    return text, gr.update(interactive=bool(d["selected"]) and not guard["busy"],
                           value="Reading saved results…" if guard["busy"] else "Run saved comparison")


def begin(*values, initial=False):
    *vals, applied, guard = values
    with _LOCK:
        if initial and (guard.get("started") or guard["busy"]):
            # Stop the success chain without overwriting an in-flight request.
            raise gr.Error("The saved comparison has already been started.", visible=False, print_exception=False)
        if guard["busy"]:
            raise gr.Error("A saved comparison is already being read in this session")
        guard["busy"] = True
        guard["started"] = True
    loading = "Reading saved results…"
    return {"draft": draft(*vals), "previous": applied}, gr.update(interactive=False), loading, loading


def data_key(d):
    return tuple(d["selected"]), d["cohort"], d["variable"], d["station"], d["split"]


def _read_horizon(request, catalog, sources):
    """Resolve and score the chosen verified saved parts on a shared case grid."""
    d, previous = request["draft"], request["previous"]
    try:
        allowed = {p for _, p in matching(catalog, d)}
        if not d["selected"] or not set(d["selected"]) <= allowed:
            raise ValueError("Select configurations present in the current filters")
        if previous and data_key(d) == data_key(previous["draft"]):
            return {**previous, "draft": d}, "Applied presentation settings to the same saved predictions."
        frames, names, styles, availability, releases = {}, {}, {}, {}, {}
        temperature = {}
        loaded = {suite: [] for suite in sources}
        provenance, missing = [], []
        variable = d["variable"]
        cases = pd.concat([source.cases() for source in sources.values()], ignore_index=True)
        targets = pd.concat([source.targets() for source in sources.values()], ignore_index=True)
        for number, key in enumerate(d["selected"]):
            record = catalog[key]
            config = record["config"]
            names[key] = record["label"]
            releases[key] = MODEL_RELEASE_DATES[config["model"]]
            points, coverage, versions = [], [], set()
            temperature_parts = []
            base = model_style("timestral-209m-mv-cal" + ("-arome-archived" if not weather_only(config) else ""))
            for suite, (path, discovery) in record["parts"].items():
                try:
                    part = benchmark_sources.verify_part(sources[suite], path, discovery)
                except (OSError, RuntimeError) as exc:
                    missing.append(f"{record['label']} / {suite}: {exc}")
                    continue
                loaded[suite].append(part)
                receipt = part.run
                versions.add((receipt["adapter_version"], receipt["preprocessing_version"]))
                points.append(part.point_predictions(part.models[-1], variable))
                if variable != "t":
                    temperature_parts.append(part.point_predictions(part.models[-1], "t"))
                coverage.append(part.case_availability())
                if not config["model"].startswith("Timestral-"):
                    base = model_style(part.models[-1])
                provenance.append({"Configuration": names[key], "Source suite": suite, "Run": receipt["run_id"],
                                   "Checkpoint revision": receipt["checkpoint"]["revision"],
                                   "Recorded configuration": json.dumps(receipt["forecast_config"], sort_keys=True),
                                   "Run SHA-256": discovery["summary"]["run_json_sha256"]})
            if len(versions) > 1:
                raise ValueError(f"Adapter or preprocessing version differs for {names[key]}")
            frames[key] = pd.concat(points, ignore_index=True) if points else targets.iloc[:0].assign(point=0.)
            if variable != "t":
                temperature[key] = (pd.concat(temperature_parts, ignore_index=True) if temperature_parts else
                                    targets.iloc[:0].assign(point=0.))
            availability[key] = pd.concat(coverage, ignore_index=True) if coverage else pd.DataFrame(
                columns=["case_id", "status", "reason"])
            styles[key] = (base[0], ["solid", "dash", "dot", "dashdot"][number % 4], base[2])
            if frames[key].duplicated(PAIR_KEYS).any() or not frames[key].case_id.isin(cases.case_id).all():
                raise ValueError(f"Saved prediction keys differ from the source cases for {names[key]}")

        reference_parts, temperature_reference = [], []
        for suite, source in sources.items():
            try:
                reference_parts.append(benchmark_sources.read_reference(source, loaded[suite], catalog, variable))
                if variable != "t" and d["cohort"] == "arome":
                    temperature_reference.append(benchmark_sources.read_reference(source, loaded[suite], catalog, "t"))
            except (OSError, RuntimeError) as exc:
                missing.append(f"AROME / {suite}: {exc}")
        reference = (pd.concat(reference_parts, ignore_index=True) if reference_parts else
                     pd.DataFrame(columns=benchmark_sources.AROME_COLUMNS))
        names["arome-raw"] = "AROME · fixed issued run"
        styles["arome-raw"] = model_style("arome-raw")
        common = {**frames, "arome-raw": reference} if d["cohort"] == "arome" else frames
        args = (targets, cases, variable, d["station"], d["split"])
        rows, support = matched(common, *args)
        if variable == "t":
            leaderboard, annual_support = mae_summary(rows, common), support
        else:
            if d["cohort"] == "arome":
                temperature["arome-raw"] = (pd.concat(temperature_reference, ignore_index=True) if temperature_reference else
                                            pd.DataFrame(columns=benchmark_sources.AROME_COLUMNS))
            leaderboard, annual_support = annual_temperature(temperature, targets, cases, d["station"], d["split"])
        releases_table = []
        windows, window_support = [], {}
        raw_rows, raw_support = matched({"arome-raw": reference}, *args)
        if d["cohort"] == "arome":
            raw_pairs = pd.MultiIndex.from_frame(raw_rows[PAIR_KEYS])
        for key, frame in frames.items():
            model_rows, model_support = matched({key: frame}, *args)
            selected = model_rows
            if d["cohort"] == "arome":
                model_pairs = pd.MultiIndex.from_frame(model_rows[PAIR_KEYS])
                selected = model_rows[model_pairs.isin(raw_pairs)]
            releases_table.append((names[key], releases[key], *release_errors(selected, releases[key])))
            if d["cohort"] == "arome":
                selected_ref = raw_rows[raw_pairs.isin(model_pairs)]
                releases_table.append((f"AROME raw paired with {names[key]}", releases[key],
                                       *release_errors(selected_ref, releases[key])))
            table, window_support[key] = summarize_windows(model_rows, model_support, cases, d["station"], d["split"])
            windows.append(table.assign(model=key))
        table, window_support["arome-raw"] = summarize_windows(raw_rows, raw_support, cases, d["station"], d["split"])
        windows.append(table.assign(model="arome-raw"))
        message = "Loaded saved forecasts and observations."
        if missing:
            message += "\n\nUnavailable artifacts (coverage is shown as gaps):\n" + "\n".join(f"- {m}" for m in missing)
        return {"draft": d, "rows": rows, "support": support, "names": names, "styles": styles,
                "missing_artifacts": missing,
                "frames": frames, "targets": targets, "cases": cases, "reference": reference,
                "leaderboard": leaderboard, "annual_support": annual_support,
                "releases": releases,
                "checkpoint_names": {key: catalog[key]["config"]["model"] for key in frames},
                "release_table": releases_table, "availability": availability, "provenance": pd.DataFrame(provenance),
                "window_errors": {"table": pd.concat(windows, ignore_index=True), "support": window_support,
                    "corrected": [p for p in d["selected"] if catalog[p]["config"]["prediction_target"] == "arome_error"]},
                }, message
    except Exception as exc:
        return None, f"Saved comparison unavailable: {type(exc).__name__}: {exc}. Displayed results are unchanged."


def read_saved(request, catalog, sources):
    result, message = _read_horizon(request, catalog, sources)
    if result is None or not result["draft"]["origin"]:
        return result, message
    d = result["draft"]
    try:
        case = result["cases"].set_index("case_id").loc[d["origin"]]
        if case.station != d["inspect_station"]:
            raise ValueError("Forecast origin does not belong to the selected inspector station")
        reference = result["reference"]
        frames = result["frames"]
        if d["cohort"] == "arome":
            frames = {**frames, "arome-raw": reference}
        result["inspection"] = one_forecast(frames, result["targets"], result["cases"], d["origin"],
                                             d["variable"], reference if not reference.empty else None)
        availability = []
        for key, frame in result["availability"].items():
            saved = frame[frame.case_id.eq(d["origin"])]
            availability.append({"Configuration": result["names"][key],
                                 "Status": saved.status.iloc[0] if len(saved) else "unavailable",
                                 "Reason": saved.reason.iloc[0] if len(saved) else "No saved forecast for this origin"})
        result["case_availability"] = pd.DataFrame(availability)
    except (ValueError, KeyError) as exc:
        result["inspection"] = None
        result["inspection_error"] = f"Saved forecast unavailable: {exc}"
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
    cohort = "AROME-supported coverage (AROME required on every matched pair)" if d["cohort"] == "arome" else "Available saved coverage"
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
            applied["provenance"], *render_inspection(applied), *render_calendar(applied), *render_release(applied),
            *render_windows(applied), *render_leaderboard(applied))


def render_leaderboard(applied):
    table, s = applied["leaderboard"].copy(), applied["annual_support"]
    cohort = "AROME-supported" if applied["draft"]["cohort"] == "arome" else "available saved coverage"
    note = (f"**Temperature MAE · 2026 forecast origins (UTC) · {cohort}.** "
            "Each matched window and lead has equal weight over leads 1–48 h. "
            f"Matched origins: {s['origin_start']} – {s['origin_end']}; valid times: {s['valid_start']} – {s['valid_end']}. "
            f"**{s['windows']:,} windows · {s['observed_pairs']:,} identical observed pairs** per system. "
            "Available saved coverage only.")
    fig = plots.comparison_bars(table, "mae", "t", "arome-raw", names=applied["names"], styles=applied["styles"])
    table["model"] = table.model.map(applied["names"])
    return note, fig, table.rename(columns={"model": "Configuration", "mae": "Temperature MAE (°C)",
                                            "n": "Observed pairs", "n_cases": "Windows"}).round(4)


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
            "Missing windows appear as gaps. "
            "Incomplete windows remain in the table with available-pair counts. "
            "Overlapping windows are dependent; no confidence intervals. "
            f"\n\n{counts}")
    fig = plots.forecast_windows(table, applied["draft"]["variable"], names=names, styles=applied["styles"])
    gains = plots.correction_gains(table, saved["corrected"], applied["draft"]["variable"],
                                  names=names, styles=applied["styles"])
    for chart in (fig, *gains):
        plots.mark_model_releases(chart, applied["releases"], applied["checkpoint_names"])
    table["model"] = table.model.map(names)
    detail = table.rename(columns={"model": "Configuration", "case_id": "Saved window", "station": "Station", "origin": "Origin (UTC)",
                                   "mae": "48-hour MAE", "n": "Available pairs / 48", "complete": "Complete"})
    return note, fig, detail, *gains


def render_release(applied):
    variable = applied["draft"]["variable"]
    units = unit(variable)
    columns = ["Configuration", "Model release date", f"MAE before release ({units})",
               f"MAE after release ({units})", f"RMSE before release ({units})", f"RMSE after release ({units})",
               "Observed pairs before release", "Observed pairs after release"]
    cohort = ("Each model and its AROME row use exactly the same observed pairs." if applied["draft"]["cohort"] == "arome"
              else "Each configuration uses its own available observed pairs.")
    note = (f"{cohort} Before means a UTC forecast origin earlier than the public release day. "
            "After includes the release day. These public dates do not establish training-data cutoffs. "
            "An empty bucket has zero pairs and no score.")
    table = pd.DataFrame(applied["release_table"], columns=columns)
    # Round after promotion so JSON does not expose the binary32 approximation.
    return note, table.astype(dict.fromkeys(columns[2:6], "float64")).round(4)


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
    if applied["draft"]["cohort"] == "available":
        note += " AROME appears for reference. Errors shown use the selected configurations."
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
    d = applied["draft"]
    lead = None if d["calendar_lead"] == "all" else int(d["calendar_lead"])
    models = list(d["selected"])
    if d["cohort"] == "arome":
        models.append("arome-raw")
    tables = calendar(applied["rows"], d["calendar_clock"], lead,
                      start="2026-01-01T00:00Z", end="2026-12-31T23:59Z", models=models)
    clock = "target valid time" if d["calendar_clock"] == "valid_time" else "forecast origin"
    note = (f"**Calendar grouped by {clock} in UTC · {'all leads 1–48 h' if lead is None else f'lead {lead} h only'}.** "
            "All curves use the same observed pairs, matched by station, forecast origin, lead and variable. "
            "The hover and tables show the common pair count in each bucket. Each pair has equal weight. "
            "Buckets with zero common pairs appear as gaps.")
    daily = plots.calendar_errors(tables["day"], d["variable"], "day", d["calendar_clock"],
                                   d["calendar_spread"], applied["names"], applied["styles"])
    plots.mark_model_releases(daily, applied["releases"], applied["checkpoint_names"])
    hourly = plots.calendar_errors(tables["hour"], d["variable"], "hour", d["calendar_clock"],
                                    True, applied["names"], applied["styles"])
    for table in tables.values():
        table["model"] = table.model.map(applied["names"])
    detail = pd.concat([table.assign(period=period) for period, table in tables.items()], ignore_index=True)
    detail = detail.rename(columns={"n": "Common observed pairs"})
    monthly = tables["month"].rename(columns={"bucket": "Month (UTC)", "mae": "MAE", "spread": "Population SD of absolute errors",
                                                "n": "Common observed pairs", "n_cases": "Windows"})
    return note, daily, monthly.round(4), hourly, detail


def matrix_routes(configs, suite, catalog):
    keys = {record["parts"][suite][1]["summary"]["run_json_sha256"]: key
            for key, record in catalog.items() if suite in record["parts"]}
    return {name: keys.get(record["run_json_sha256"]) for name, record in configs.items()}


def frozen_matrix(run, catalog, continuation, december):
    historic = {}
    for record in catalog.values():
        if run.suite in record["parts"]:
            path, discovery = record["parts"][run.suite]
            if (path / "run.json").is_file():
                historic[str(path)] = discovery
    saved = results.saved_matrix(run.suite, historic)
    if saved is None:
        raise ValueError("No frozen all-configuration comparison is installed locally or on the mounted bucket")
    configs = saved["provenance"]["configurations"]
    models = [*configs, "arome-raw", "persistence"]
    split = run.splits[-1]
    table, support = matrix_overview(saved["scores"], saved["support"], run.cases(), models, split)
    routes = matrix_routes(configs, run.suite, catalog)
    segment_support = [support]
    coverage = "Frozen historical matrix"
    if continuation is not None:
        try:
            receipt, late_scores, late_support = benchmark_sources.continuation_matrix(continuation)
            if (None in routes.values()
                    or matrix_routes(receipt["configurations"], continuation.suite, catalog) != routes):
                raise ValueError("matrix rows refer to different saved configurations")
            late, late_audit = matrix_overview(late_scores, late_support, continuation.cases(), models, split)
            if table.isna().any().any() or late.isna().any().any():
                raise ValueError("a frozen matrix is missing common-support scores")
            for variable in ("t", "pmer"):
                mae, pairs = f"{variable}_mae", f"{variable}_pairs"
                total = table[pairs] + late[pairs]
                table[mae] = (table[mae] * table[pairs] + late[mae] * late[pairs]) / total
                table[pairs] = total
            segment_support.append(late_audit)
            coverage = "Combined historical and continuation matrices"
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            coverage += f" · continuation summary unavailable ({exc})"
    names = {m: m.replace("/", " · ").replace("-prediction", " prediction") for m in configs}
    names.update({"arome-raw": "AROME · reference", "persistence": "Persistence · reference"})
    table["model"] = table.model.map(names)
    table = table.rename(columns={"model": "Configuration", "t_mae": "Temperature MAE (°C)",
                                  "pmer_mae": "Pressure MAE (hPa)", "t_pairs": "Temperature pairs",
                                  "pmer_pairs": "Pressure pairs"})
    note = (f"**{len(configs)} saved configurations + AROME and persistence · split `{split}` "
            f"· all stations · leads 1–48 h.** {coverage}. "
            "The summary weights each frozen MAE by its common observed pair count, separately for each variable.")
    for variable, label in (("t", "Temperature"), ("pmer", "Pressure")):
        pieces = [segment[variable] for segment in segment_support]
        spans = "; ".join(f"{p['origin_start']:%d %b}–{p['origin_end']:%d %b} UTC" for p in pieces)
        note += (f"\n\n{label}: **{sum(p['pairs'] for p in pieces):,} common pairs · "
                 f"{sum(p['windows'] for p in pieces):,} windows**. Forecast origins {spans}.")
    if december is not None:
        week_count = sum(december.suite in record["parts"] for record in catalog.values())
        note += (f"\n\nThe week-of-7-December replay has {week_count} saved configurations. "
                 "Its cases are available in the comparison below and outside the all-configuration matrix support.")
    note += "\n\nClick a configuration row to add or remove it from the plot selection, then **Run saved comparison**."
    return {"note": note, "routes": {names[name]: key for name, key in routes.items()},
            "table": table[["Configuration", "Temperature MAE (°C)", "Pressure MAE (hPa)",
                            "Temperature pairs", "Pressure pairs"]]}


def matrix_selection(matrix, d):
    if matrix is None:
        return gr.skip()
    table = matrix["table"].copy()
    table.insert(0, "Plot", table.Configuration.map(matrix["routes"]).isin(d["selected"]))
    return table.style.format({"Temperature MAE (°C)": "{:.4f}", "Pressure MAE (hPa)": "{:.4f}"}, na_rep="Unavailable")


def build(sources, tab):
    gr.Markdown("## Compare saved configurations\nSaved predictions and targets only. "
                "Change settings, then click **Run saved comparison**.")
    catalog, warnings = benchmark_sources.catalogue(sources)
    for warning in warnings:
        gr.Markdown(f"Saved catalogue entry unavailable: {warning}")
    if not catalog:
        gr.Markdown("No compatible saved 2026 configurations found.")
        return None
    cases = pd.concat([source.cases() for source in sources.values()], ignore_index=True)
    stations = next(iter(sources.values())).stations()
    gr.Markdown(f"{len(catalog)} saved configurations · forecast origins "
                f"{cases.origin.min():%Y-%m-%d} through {cases.origin.max():%Y-%m-%d} UTC.")
    d0 = defaults(catalog, "validation")
    matrix = None
    historical = sources.get(benchmark_sources.HISTORICAL)
    if historical:
        gr.Markdown("### All saved matrix configurations · temperature and pressure")
        try:
            late, week = benchmark_sources.EVIDENCE_SUITES
            matrix = frozen_matrix(historical, catalog, sources.get(late), sources.get(week))
            gr.Markdown(matrix["note"])
        except (ValueError, KeyError, OSError) as exc:
            gr.Markdown(f"Frozen matrix unavailable: {exc}")
    matrix_table = gr.Dataframe(matrix_selection(matrix, d0) if matrix else pd.DataFrame(), interactive=False,
        visible=matrix is not None, label="All-configuration matrix scores", elem_id="matrix-overview",
        datatype=["bool", "str", "number", "number", "number", "number"], max_height=500, wrap=True, show_search="filter")
    d0["inspect_station"] = stations[0]["id"]
    origins = origin_choices(cases, d0["inspect_station"])
    d0["origin"] = origins[max(0, len(origins) - 49)][1] if origins else ""
    if historical:
        availability = historical.case_availability()
        if {"arome_48h_available", "verified_targets"} <= set(availability):
            available = set(availability.loc[
                availability.arome_48h_available & availability.verified_targets.ge(96), "case_id"])
            d0["origin"] = next((value for _, value in reversed(origins) if value in available), d0["origin"])
    status = gr.Markdown("The default saved comparison loads when you open this tab.")
    applied, guard = gr.State(None), gr.State({"busy": False})
    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=290, elem_id="benchmark-config"):
            cohort = gr.Radio([("Available saved coverage", "available"), ("Pair with issued AROME", "arome")], value=d0["cohort"], label="Coverage cohort")
            variable = gr.Radio([("Temperature · °C", "t"), ("Pressure · hPa", "pmer")], value="t", label="Prediction variable")
            with gr.Accordion("Filter saved configurations", open=False):
                model = gr.Dropdown(["ALL"] + sorted({r["config"]["model"] for r in catalog.values()}), value="ALL", label="Model")
                target = gr.Dropdown([("All", "ALL"), ("Direct weather", "weather"), ("AROME residual", "arome_error")], value="ALL", label="Prediction target")
                conditioning = gr.Dropdown(["ALL"] + sorted({r["config"]["conditioning"] for r in catalog.values()}), value="ALL", label="AROME conditioning")
                features = gr.Dropdown(["ALL", "none", "calendar"] + sorted({f["name"] for r in catalog.values() for f in r["config"]["features"]}), value="ALL", label="Feature / calendar inputs")
                rag = gr.Dropdown(["ALL"] + sorted({r["config"].get("retrieval_method", "none") for r in catalog.values()}), value="ALL", label="RAG")
            selected = gr.Dropdown(matching(catalog, d0), value=d0["selected"], multiselect=True, label="Saved configurations to compare")
            station = gr.Dropdown([("All stations", "ALL")] + [(station_label(s["id"]), s["id"]) for s in stations], value="ALL", label="Station")
            split = gr.Dropdown(["validation"], value=d0["split"], label="Saved split", visible=False)
            lead_mode = gr.Radio([("At lead", "at"), ("Through lead", "through")], value="at", label="Horizon aggregation")
            spread = gr.Checkbox(True, label="±1 SD bars (At lead only)")
            inspect_station = gr.Dropdown([(station_label(s["id"]), s["id"]) for s in stations], value=d0["inspect_station"], label="Inspect station")
            origin = gr.Dropdown(origins, value=d0["origin"], label="Forecast origin to inspect (UTC)")
            calendar_clock = gr.Radio([("Target valid time", "valid_time"), ("Forecast origin", "origin")], value="valid_time", label="Calendar grouping (UTC)")
            calendar_lead = gr.Dropdown([("All 48 leads", "all")] + [(f"Lead {h} h", str(h)) for h in range(1, 49)], value="all", label="Calendar lead selection")
            calendar_spread = gr.Checkbox(False, label="Daily ±1 SD bars")
            button = gr.Button("Run saved comparison", variant="primary", interactive=True)
        with gr.Column(scale=3, min_width=500, elem_id="benchmark-results"):
            message = gr.Markdown()
            gr.Markdown("### 2026 temperature leaderboard")
            leaderboard_note, leaderboard_plot = gr.Markdown(), gr.Plot(show_label=False)
            leaderboard_table = gr.Dataframe(interactive=False, label="Selected configurations · matched temperature pairs")
            gr.Markdown("### Error versus forecast horizon")
            scope, figure = gr.Markdown(), gr.Plot(show_label=False)
            with gr.Accordion("Matched support, saved configuration and provenance", open=False):
                table = gr.Dataframe(interactive=False, label="Horizon MAE, RMSE and descriptive spread")
                exclusions = gr.Dataframe(interactive=False, label="Exclusions (overlapping counts)")
                provenance = gr.Dataframe(interactive=False, label="Original saved provenance")
            gr.Markdown("### Hour-of-day MAE")
            calendar_note, hourly_plot = gr.Markdown(), gr.Plot(show_label=False)
            gr.Markdown("### Error over the calendar")
            daily_plot = gr.Plot(show_label=False)
            monthly_table = gr.Dataframe(interactive=False, label="Monthly MAE and population SD (same units as the selected variable)")
            with gr.Accordion("Calendar pairs, window counts and spread", open=False):
                calendar_table = gr.Dataframe(interactive=False)
            gr.Markdown("### Metrics before and after the model's public release")
            release_note = gr.Markdown()
            release_table = gr.Dataframe(interactive=False, label="Metrics by model release date")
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
    controls = [cohort, model, target, conditioning, features, rag, selected, variable, station, split, lead_mode, spread,
                inspect_station, origin, calendar_clock, calendar_lead, calendar_spread]
    outputs = [scope, figure, table, exclusions, provenance, inspection_note, inspection_plot, inspection_table,
               calendar_note, daily_plot, monthly_table, hourly_plot, calendar_table,
               release_note, release_table, window_note, window_plot, window_table,
               signed_gain_plot, absolute_gain_plot, leaderboard_note, leaderboard_plot, leaderboard_table]

    def edit(*values):
        *vals, current, busy = values
        d = draft(*vals)
        choices = matching(catalog, d)
        d["selected"] = [p for p in d["selected"] if p in {p for _, p in choices}]
        origins = origin_choices(cases, d["inspect_station"])
        if d["origin"] not in {v for _, v in origins}:
            d["origin"] = origins[max(0, len(origins) - 49)][1] if origins else ""
        return (gr.update(choices=choices, value=d["selected"]), gr.update(choices=origins, value=d["origin"]),
                *feedback(d, current, busy), matrix_selection(matrix, d))

    def choose(evt: gr.SelectData, *values):
        *vals, current, busy = values
        d = draft(*vals)
        # The stable label survives sorting and filtering on the client.
        name = evt.row_value[1] if evt.row_value and len(evt.row_value) > 1 else None
        key = matrix["routes"].get(name)
        if key not in {p for _, p in matching(catalog, d)}:
            reason = ("This reference or unavailable run cannot be selected here." if key is None else
                      "This configuration is excluded by the current filters. Adjust them to select it.")
            status, button_update = feedback(d, current, busy)
            return gr.skip(), gr.skip(), reason + " " + status, button_update, gr.skip()
        if key in d["selected"]:
            d["selected"].remove(key)
        else:
            d["selected"].append(key)
        return edit(*[d[k] for k in KEYS], current, busy)

    def prefetch_default():
        result, notice = read_saved({"draft": copy.deepcopy(d0), "previous": None}, catalog, sources)
        if result is not None and not (result["missing_artifacts"] or result.get("inspection_error")):
            return result, notice
        return None

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="benchmark-prefetch")
    prefetched = pool.submit(prefetch_default)
    pool.shutdown(wait=False)

    def worker(captured):
        # Await the one startup read so custom comparisons keep the existing serial execution.
        cached = prefetched.result() if prefetched.exception() is None else None
        if cached is not None and captured["draft"] == d0:
            return cached
        return read_saved(captured, catalog, sources)

    def finish(*values):
        *vals, current, busy = values
        with _LOCK:
            busy["busy"] = False
        return feedback(draft(*vals), current, busy)

    edit_inputs = controls + [applied, guard]
    edit_outputs = [selected, origin, status, button, matrix_table]
    for control in controls:
        control.input(edit, edit_inputs, edit_outputs, queue=False, show_progress="hidden")
    if matrix:
        matrix_table.select(choose, edit_inputs, edit_outputs, queue=False, show_progress="hidden")
    def chain(start, request):
        pending, changed = gr.State(None), gr.State(True)
        (start.success(worker, request, [pending, message], concurrency_limit=1, concurrency_id="saved-comparison")
         .then(apply, [pending] + controls + [applied, message], [applied, message, changed])
         .then(render, [applied, changed], outputs)
         .then(finish, controls + [applied, guard], [status, button], queue=False))

    def begin_open(evt: gr.SelectData, *values):
        if not evt.selected:
            raise gr.Error("The Benchmark tab was closed.", visible=False, print_exception=False)
        return begin(*values, initial=True)

    inputs = controls + [applied, guard]
    request, first_request = gr.State(None), gr.State(None)
    chain(button.click(begin, inputs, [request, button, message, status], trigger_mode="once", queue=False), request)
    chain(tab.select(begin_open, inputs, [first_request, button, message, status], trigger_mode="once", queue=False),
          first_request)
    return {"draft": controls, "applied": applied, "run": button, "render": outputs, "submission": guard,
            "captured_request": request, "catalog": catalog}
