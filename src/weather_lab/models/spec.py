"""Capabilities and immutable checkpoint identity types."""
from __future__ import annotations

from dataclasses import dataclass, field


INFERENCE_FILES = ("config.json", "model.safetensors")


class CheckpointError(RuntimeError):
    """A checkpoint cannot be used as pinned; the message says what to run."""


@dataclass(frozen=True)
class Checkpoint:
    name: str                 # display name, e.g. "Timestral-209M"
    family: str               # key into FAMILIES
    repo: str
    revision: str             # full 40-character commit sha, never a branch or tag
    mb: int
    sha256: str | None = None  # of model.safetensors; verified after download
    files: tuple[str, ...] = INFERENCE_FILES

    @property
    def size(self) -> str:
        return self.name.split("-")[-1]

    @property
    def ident(self) -> str:
        return f"{self.repo}@{self.revision}"


@dataclass(frozen=True)
class Family:
    """Capabilities of a model family. Adapters must not be asked for inputs they cannot take."""

    name: str
    adapter: str | None                 # adapter kind in configs, None while not integrated
    past_covariates: bool
    known_covariates: bool              # future-known covariates (calendar, issued AROME)
    missing_values: str                 # how NaN inputs are handled
    native_quantiles: tuple[float, ...] | None
    max_context: int | None             # steps
    max_horizon: int | None             # steps
    runtime: str
    status: str                         # "integrated" | "planned"
    notes: str = ""
    checkpoints: tuple[str, ...] = field(default_factory=tuple)
