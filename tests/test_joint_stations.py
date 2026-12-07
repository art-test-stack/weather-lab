from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from weather_lab.common import unit_of
from weather_lab.forecast import ForecastBatch, QUANTILE_LEVELS
from weather_lab.forecast_config import ForecastConfig
from weather_lab.joint_stations import joint_inputs, station_frames, STATIONS

ORIGIN = pd.Timestamp("2026-11-05T03:00Z")


def fixture(conditioned):
    times = pd.date_range(ORIGIN - pd.Timedelta(hours=36), ORIGIN + pd.Timedelta(hours=8), freq="h")
    obs = pd.concat([pd.DataFrame({"station": station, "time": times, "t": j * 10 + np.arange(len(times)),
        "pmer": 990 + j * 20 + np.arange(len(times)) / 10}) for j, station in enumerate(STATIONS)], ignore_index=True)
    cases = pd.DataFrame([{"case_id": f"fixture/{s}", "station": s, "origin": ORIGIN} for s in STATIONS])
    run = ORIGIN - pd.Timedelta(hours=3)
    issued = pd.DataFrame([{"station": station, "run": run, "available_at": ORIGIN,
        "valid_time": run + pd.Timedelta(hours=lead), "variable": variable, "value": value + j,
        "product": "meteofrance_arome_france", "source_kind": "issued_run", "availability_basis": "test-issued"}
        for j, station in enumerate(STATIONS) for lead in range(1, 10)
        for variable, value in [("t", 15.), ("pmer", 1000.)]])
    cfg = ForecastConfig.make("Timestral-28M", "archived" if conditioned else "none", targets=("t", "pmer"),
        context_days=1, horizon_h=2, step_hours=1, calendar=conditioned)
    return obs, issued, cases, cfg


@pytest.mark.parametrize("conditioned", [False, True])
def test_joint_channels_are_ordered_and_future_observations_cannot_enter(conditioned):
    obs, issued, cases, cfg = fixture(conditioned)
    batch, singles = joint_inputs(obs, issued, cases.iloc[::-1], cfg)
    assert batch.variables == ["07149/t", "07149/pmer", "07630/t", "07630/pmer"]
    assert batch.history.shape == (1, 4, 24)
    for j, single in enumerate(singles):
        np.testing.assert_array_equal(batch.history[:, j * 2:j * 2 + 2], single.history)
    mutated = obs.copy()
    mutated.loc[mutated.time.gt(ORIGIN - pd.Timedelta(hours=3)), ["t", "pmer"]] = -9999
    again, _ = joint_inputs(mutated, issued, cases, cfg)
    np.testing.assert_array_equal(batch.history, again.history)
    if conditioned:
        assert batch.arome_inputs.fields == tuple(batch.variables)
        np.testing.assert_array_equal(batch.arome, again.arome)
        assert (batch.arome_inputs.future_available_at <= ORIGIN.to_datetime64()).all()
    else:
        assert batch.arome is None and batch.arome_inputs is None


def test_joint_forecast_exports_each_station_variable_unit_and_excludes_bridge():
    obs, issued, cases, cfg = fixture(False)
    batch, singles = joint_inputs(obs, issued, cases, cfg)
    point = np.broadcast_to(np.array([10., 1000., 20., 1010.], np.float32)[None, :, None], (1, 4, 5)).copy()
    quantiles = point[..., None] + np.array(QUANTILE_LEVELS, np.float32) - .5
    result = ForecastBatch("joint-model", "pinned", "quantiles", batch.variables, point,
        quantiles=quantiles, quantile_levels=QUANTILE_LEVELS)
    result.validate(batch)  # the ordinary batch worker validates before per-station export
    frame = station_frames(result, singles, "joint-fixture")
    assert len(frame) == 8 and set(frame.station) == set(STATIONS)
    assert set(frame.lead_h) == {1, 2} and frame.valid_time.gt(ORIGIN).all()
    assert set(frame.case_id) == set(cases.case_id)
    for station, variable, expected in (("07149", "t", 10.), ("07149", "pmer", 1000.),
                                       ("07630", "t", 20.), ("07630", "pmer", 1010.)):
        rows = frame[frame.station.eq(station) & frame.variable.eq(variable)]
        assert rows.point.eq(expected).all() and rows['q0.50'].eq(expected).all()
        assert rows.unit.eq(unit_of(variable)).all()
    with pytest.raises(ValueError, match="channel order"):
        station_frames(replace(result, variables=result.variables[::-1]), singles, "joint-fixture")
    bad = point.copy()
    bad[:, 1] = 840.
    with pytest.raises(ValueError, match="07149/pmer outside"):
        replace(result, point=bad).validate(batch)


def test_joint_missing_station_or_delayed_endpoint_is_unavailable():
    obs, issued, cases, cfg = fixture(False)
    with pytest.raises(ValueError, match="each station"):
        joint_inputs(obs, issued, cases.iloc[:1], cfg)
    obs.loc[obs.station.eq("07630") & obs.time.eq(ORIGIN - pd.Timedelta(hours=3)), "t"] = np.nan
    with pytest.raises(ValueError, match="observation context|latest delayed observation missing"):
        joint_inputs(obs, issued, cases, cfg)


def test_joint_requires_one_genuine_available_issue_without_stitching():
    obs, issued, cases, cfg = fixture(True)
    late = issued.copy()
    late['available_at'] = ORIGIN + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="single available issued run"):
        joint_inputs(obs, late, cases, cfg)
    mixed = issued.copy()
    mixed.loc[mixed.station.eq("07630"), "run"] -= pd.Timedelta(hours=3)
    with pytest.raises(ValueError, match="one issued run"):
        joint_inputs(obs, mixed, cases, cfg)
