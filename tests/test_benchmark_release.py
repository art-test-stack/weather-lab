import numpy as np
import pandas as pd
import plotly.graph_objects as go

from weather_lab.evaluation.saved_results import release_errors
from weather_lab_app.benchmark import render_release
from weather_lab_app.labels import MODEL_RELEASE_DATES
from weather_lab_app.plots import correction_gains, forecast_windows, mark_model_releases


def test_release_metrics_use_each_model_boundary_and_pair_weighted_rmse():
    rows = pd.DataFrame({"origin": pd.to_datetime(["2026-10-12T23:00Z", "2026-10-14T01:00Z",
                                                  "2026-10-15T00:00Z"], utc=True),
                         "err": [-1., 3., -9.]})
    assert release_errors(rows, MODEL_RELEASE_DATES["t0-gamma"]) == (1., 6., 1., np.sqrt(45.), 1, 2)
    assert release_errors(rows, MODEL_RELEASE_DATES["Timestral-209M"]) == (2., 9., np.sqrt(5.), 9., 2, 1)
    before, _, _, _, count, _ = release_errors(rows.iloc[2:], MODEL_RELEASE_DATES["Timestral-209M"])
    assert np.isnan(before) and count == 0


def test_release_markers_group_only_visible_date_series():
    models = {"t0": "t0-gamma", "small": "Timestral-28M", "large": "Timestral-209M", "empty": "t0-gamma"}
    dates = {key: MODEL_RELEASE_DATES[family] for key, family in models.items()}
    fig = go.Figure()
    for key in ("small", "large", "empty"):
        fig.add_scatter(x=["2026-10-14"], y=[None if key == "empty" else 1.], legendgroup=key)
    mark_model_releases(fig, dates, models)
    assert [s.x0 for s in fig.layout.shapes] == ["2026-10-15"]
    assert "Timestral-209M / Timestral-28M" in fig.layout.annotations[0].text
    fig = go.Figure(go.Scatter(x=["2026-10-14"], y=[1.], legendgroup="t0"))
    mark_model_releases(fig, dates, models)
    assert [s.x0 for s in fig.layout.shapes] == ["2026-10-13"]


def test_release_metrics_serialize_pressure_scores_without_float32_tails():
    import gradio as gr

    scores = tuple(np.float32(x) for x in (3.0953, 3.6713, 4.4968, 5.274))
    rows = [("Timestral-209M", "2026-10-15", *scores, 330624, 58995)]
    _, table = render_release({"draft": {"variable": "pmer", "cohort": "available"}, "release_table": rows})
    rendered = gr.Dataframe(interactive=False).postprocess(table)
    assert rendered.data[0][2:] == [3.0953, 3.6713, 4.4968, 5.274, 330624, 58995]


def test_window_plots_show_scores_at_isolated_origins_without_bridging_gaps():
    cases = pd.DataFrame({
        "case_id": ["first", "next", "isolated"],
        "station": "07149",
        "origin": pd.to_datetime(["2026-10-15T00:00Z", "2026-10-15T01:00Z", "2026-10-15T03:00Z"], utc=True),
        "n": 48,
        "complete": True,
    })
    table = pd.concat([cases.assign(model="arome-raw", mae=2.),
                       cases.assign(model="corrected", mae=[1., 1., 3.])])
    windows = forecast_windows(table, "t")
    signed, absolute = correction_gains(table, ["corrected"], "t")
    for fig in (windows, signed, absolute):
        for trace in fig.data:
            assert trace.mode == "lines+markers" and trace.connectgaps is False
            assert np.isnan(trace.y[2])
            assert list(trace.marker.size) == [0, 0, 0, 4]
    assert signed.data[0].y[-1] == -1.
    assert absolute.data[0].y[-1] == 1.
