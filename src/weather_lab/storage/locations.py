"""Bucket locations, bootstrap configuration and verified file downloads."""
from __future__ import annotations

import hashlib
import shutil
import time
from pathlib import Path
from typing import Callable

import requests
import yaml

from weather_lab.common import ROOT, sha256_file


DEFAULT_BUCKET = "ai-testack/weather-lab-storage"
BOOTSTRAP_CONFIG = ROOT / "configs" / "bootstrap.yaml"
Progress = Callable[[float, str], None]


class BootstrapError(RuntimeError):
    def __init__(self, step: str, message: str, retryable: bool = True, hint: str = "") -> None:
        super().__init__(f"[{step}] {message}" + (f" — {hint}" if hint else ""))
        self.step, self.message, self.retryable, self.hint = step, message, retryable, hint


def load_bootstrap_config(path: Path = BOOTSTRAP_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


BUCKET_PREFIX = "hf://buckets/"


def resolve_bucket(url: str, mounts: dict[str, str] | None) -> tuple[str, str, Path | None]:
    """`hf://buckets/<owner>/<bucket>/<path>` -> (bucket id, path in bucket, local mounted file or None).

    `mounts` maps a bucket id to the directory where it is attached as a volume (e.g. a Space
    volume at /data). A mounted copy is used only if it exists; it is checksum-verified like a download.
    """
    owner, name, *rest = url[len(BUCKET_PREFIX):].split("/")
    bucket, path = f"{owner}/{name}", "/".join(rest)
    mount = (mounts or {}).get(bucket)
    local = Path(mount) / path if mount and (Path(mount) / path).is_file() else None
    return bucket, path, local


def download(url: str, dest: Path, sha256: str | None, progress: Progress, label: str, lo: float, hi: float,
             mounts: dict[str, str] | None = None) -> Path:
    """Fetch http(s)://, file:// or hf://buckets/ with progress; verify SHA-256; reuse a verified cached copy."""
    if dest.exists() and (sha256 is None or sha256_file(dest) == sha256):
        progress(hi, f"{label}: cached ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    try:
        if url.startswith(BUCKET_PREFIX):
            bucket, path, local = resolve_bucket(url, mounts)
            if local is not None:
                progress(lo, f"{label}: reading mounted bucket file {local}")
                shutil.copyfile(local, tmp)
            else:
                from huggingface_hub import download_bucket_files

                progress(lo, f"{label}: downloading {url}")
                download_bucket_files(bucket, [(path, str(tmp))], raise_on_missing_files=True)
            h.update(tmp.read_bytes())
        elif url.startswith("file://"):
            shutil.copyfile(url[7:], tmp)
            h.update(tmp.read_bytes())
        else:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total, done, last = int(r.headers.get("Content-Length", 0)), 0, 0.0
                with open(tmp, "wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
                        h.update(block)
                        done += len(block)
                        if total and time.time() - last > 1:
                            last = time.time()
                            progress(lo + (hi - lo) * done / total, f"{label}: {done / 1e6:.0f}/{total / 1e6:.0f} MB")
    except Exception as e:  # noqa: BLE001 - network, hub and filesystem errors are all retryable here
        tmp.unlink(missing_ok=True)
        raise BootstrapError(label, f"download failed: {e}", retryable=True) from e
    if sha256 is not None and h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise BootstrapError(label, f"checksum mismatch (got {h.hexdigest()[:12]}, expected {sha256[:12]})",
                             retryable=True, hint="the remote file changed or the transfer was corrupted")
    tmp.rename(dest)
    progress(hi, f"{label}: fetched {dest.stat().st_size / 1e6:.1f} MB, sha256 verified")
    return dest
