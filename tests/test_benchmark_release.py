import numpy as np
import pandas as pd
import plotly.graph_objects as go

from weather_lab.evaluation.saved_results import release_errors
from weather_lab_app.labels import MODEL_RELEASE_DATES
from weather_lab_app.plots import mark_model_releases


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
