"""Existing model family and checkpoint catalogue."""
from __future__ import annotations

from weather_lab.models.spec import Checkpoint, CheckpointError, Family


TIMESTRAL_QUANTILES = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                       0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)

FAMILIES: dict[str, Family] = {
    "timestral": Family(
        "Timestral", adapter="timestral", past_covariates=True, known_covariates=True,
        missing_values="NaN masked; a covariate row needs observed history to be attended (key validity)",
        native_quantiles=TIMESTRAL_QUANTILES, max_context=None, max_horizon=None,
        runtime="PyTorch (timestral @ a534bdb)", status="integrated",
        checkpoints=("Timestral-5M", "Timestral-28M", "Timestral-209M")),
    "t0": Family(
        "TFC t0", adapter="t0", past_covariates=True, known_covariates=True,
        missing_values="NaN means missing; past rows are jointly forecast native variates",
        native_quantiles=TIMESTRAL_QUANTILES, max_context=None, max_horizon=1024,
        runtime="tfc-t0==0.6.0 (PyTorch)", status="integrated",
        notes="Research adapter; runtime installed, weights require explicit setup and are not in Space preload",
        checkpoints=("t0-gamma",)),
}

CHECKPOINTS: dict[str, Checkpoint] = {c.name: c for c in (  # pinned Hub revisions inspected on 2026-10-24
    Checkpoint("Timestral-5M", "timestral", "mistralai/Timestral-5M", "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f", 21,
               "7ace108c4987e7f2a99a75a445240019d1d31c2117139d1bd05ffdfd25aca738"),
    Checkpoint("Timestral-28M", "timestral", "mistralai/Timestral-28M", "49b26409ac87b5935539a5d8ffe7f397b720db47",
               111, "dfc83c6220937ce5fc6687b35a4df94cd25e28a2cfe6fb92a23dad6301b2015d"),
    Checkpoint("Timestral-209M", "timestral", "mistralai/Timestral-209M",
               "9874d252ab0aae16f7f7c999f98f98d6ad7d8365", 837,
               "1456effb9927e3daa8c7234f10497e3424233869245a9c72b8ecebaf7ad2b7fa"),
    Checkpoint("t0-gamma", "t0", "theforecastingcompany/t0-gamma",
               "e08aee083778f1f32da4974c0a34276776a35c52", 1023,
               "1603e255629be22ea45518b502f16c55d06821c7090a1a851673e779e9c245a6"),
)}


def resolve(name_or_repo: str, revision: str | None = None) -> Checkpoint:
    """A configured name ("Timestral-209M" / "209M") or repo id (+ revision) -> pinned checkpoint."""
    for c in CHECKPOINTS.values():
        if name_or_repo in (c.name, c.size, c.repo):
            if revision not in (None, c.revision):
                if len(revision) != 40:
                    raise CheckpointError(f"{c.repo}: revision {revision!r} is not a full commit sha")
                return Checkpoint(c.name, c.family, c.repo, revision, c.mb, None, c.files)
            return c
    if revision is None or len(revision) != 40:
        raise CheckpointError(f"unknown checkpoint {name_or_repo!r}: give a registered name or a repo with a full "
                              "40-character revision (no moving references in benchmark runs)")
    return Checkpoint(name_or_repo, "unknown", name_or_repo, revision, 0)
