"""Publish data snapshots to the Hugging Face Storage Bucket and keep the pin in sync.

`publish_snapshot` (run where the data lives): build -> upload archive + .sha256 -> verify the
remote copy -> rewrite `bootstrap.snapshot` in configs/bootstrap.yaml (new primary; previous
primary and existing fallbacks kept only if they are really in the bucket). An existing snapshot
id is never overwritten with different content. `check_pinned` is a read-only guard for CI.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
import tempfile
from pathlib import Path

from weather_lab.storage.locations import (BOOTSTRAP_CONFIG, BUCKET_PREFIX, DEFAULT_BUCKET, BootstrapError,
                                           Progress, download, load_bootstrap_config, resolve_bucket)
import yaml

from weather_lab.common import ROOT, sha256_file

CACHE = ROOT / "data" / "cache"


SNAPSHOT_GLOBS = ["benchmarks/manifests/*.json", "data/examples/*/*", "data/processed/*.parquet",
                  "data/processed/*.meta.json", "data/evidence/*", "experiments/**/*"]


def build_snapshot(out_dir: Path, snapshot_id: str, log=print) -> dict:
    """Deterministic tar.gz of the local artifacts the app and suites need (no weights, no raw files)."""
    files = sorted({p for g in SNAPSHOT_GLOBS for p in ROOT.glob(g) if p.is_file() and p.name != "README.md"
                    and "/rescored/" not in str(p)})
    index = [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files]
    meta = {"snapshot_id": snapshot_id, "files": index}  # no timestamp: byte-reproducible archive
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{snapshot_id}.tar.gz"
    with open(target, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w") as tar:
        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
        add("index.json", (yaml.safe_dump(meta, sort_keys=False)).encode())
        for p in files:
            add(str(p.relative_to(ROOT)), p.read_bytes())
    digest = sha256_file(target)
    (out_dir / f"{snapshot_id}.tar.gz.sha256").write_text(f"{digest}  {target.name}\n")
    log(f"snapshot {target} ({target.stat().st_size / 1e6:.1f} MB, {len(files)} files) sha256 {digest}")
    return {"id": snapshot_id, "path": str(target), "sha256": digest, "files": len(files),
            "bytes": target.stat().st_size}


def install_snapshot(snap: dict, progress: Progress, lo: float, hi: float) -> dict:
    if not snap.get("url") or not snap.get("sha256"):
        raise BootstrapError("snapshot", "no immutable snapshot location configured", retryable=False,
                             hint="set bootstrap.snapshot.url and .sha256 in configs/bootstrap.yaml (or "
                                  "WEATHER_LAB_SNAPSHOT_URL / WEATHER_LAB_SNAPSHOT_SHA256), or use --mode official")
    archive = download(snap["url"], CACHE / "snapshots" / f"{snap['sha256'][:16]}.tar.gz", snap["sha256"],
                       progress, "snapshot", lo, lo + 0.8 * (hi - lo), mounts=snap.get("mounts"))
    installed = reused = 0
    with tarfile.open(archive, "r:gz") as tar:
        index = yaml.safe_load(tar.extractfile("index.json").read())
        for entry in index["files"]:
            dest = ROOT / entry["path"]
            if not dest.resolve().is_relative_to(ROOT) or ".." in Path(entry["path"]).parts:
                raise BootstrapError("snapshot", f"unsafe member path {entry['path']}", retryable=False)
            if dest.exists() and dest.stat().st_size == entry["bytes"] and sha256_file(dest) == entry["sha256"]:
                reused += 1
                continue
            data = tar.extractfile(entry["path"]).read()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise BootstrapError("snapshot", f"member {entry['path']} fails its index checksum", retryable=False)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            installed += 1
    progress(hi, f"snapshot {index['snapshot_id']}: {installed} files installed, {reused} reused")
    return {"snapshot_id": index["snapshot_id"], "installed": installed, "reused": reused}


def _snapshot_label(snap: dict) -> str:
    return snap.get("id") or Path(str(snap.get("url") or "snapshot")).name.removesuffix(".tar.gz")


def install_snapshot_with_fallbacks(snap: dict, progress: Progress, lo: float, hi: float) -> dict:
    """Install the pinned snapshot; if it cannot be fetched or verified, try `snap["fallbacks"]` in order.

    Fallbacks are earlier immutable snapshots, each pinned by its own SHA-256, so a fallback can only
    install a known archive. Only fetch/checksum failures (retryable errors raised before anything is
    written) move on to the next candidate; a configuration error or a bad archive member stops here.
    Returns the install result plus which snapshot was used, whether it is a fallback and the primary error.
    """
    primary = {k: v for k, v in snap.items() if k != "fallbacks"}
    candidates = [primary] + [{"mounts": snap.get("mounts"), **f} for f in snap.get("fallbacks") or []]
    errors: list[dict] = []
    for k, cand in enumerate(candidates):
        label = _snapshot_label(cand)
        if k:
            progress(lo, f"snapshot: trying fallback {label}")
        try:
            result = install_snapshot(cand, progress, lo, hi)
        except BootstrapError as e:
            errors.append({"id": label, "message": e.message})
            progress(lo, f"snapshot {label} unavailable: {e.message}")
            if k == 0 and not cand.get("url"):
                raise  # nothing configured: not a fetch failure
            if not e.retryable or k == len(candidates) - 1:
                if len(errors) > 1:
                    raise BootstrapError("snapshot", "no snapshot could be installed: "
                                         + "; ".join(f"{x['id']}: {x['message']}" for x in errors),
                                         retryable=e.retryable, hint=e.hint) from e
                raise
            continue
        result.update(used=label, url=cand["url"], sha256=cand["sha256"], fallback=k > 0,
                      primary_id=_snapshot_label(primary), primary_error=errors[0]["message"] if errors else None,
                      failed_candidates=errors)
        return result
    raise AssertionError("unreachable")


def _api():
    from huggingface_hub import HfApi

    return HfApi()


def remote_sha256(bucket: str, name: str, api=None) -> str | None:
    """SHA-256 recorded in the bucket's `<name>.sha256`, or None if the archive or its checksum is absent."""
    api = api or _api()
    found = {f.path for f in api.get_bucket_paths_info(bucket, [name, f"{name}.sha256"])}
    if name not in found or f"{name}.sha256" not in found:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "x.sha256"
        api.download_bucket_files(bucket, [(f"{name}.sha256", str(dest))], raise_on_missing_files=True)
        return dest.read_text().split()[0]


def check_pinned(config: Path = BOOTSTRAP_CONFIG, api=None, log=print) -> bool:
    """CI guard: the pinned primary snapshot exists in its bucket with the pinned checksum."""
    snap = load_bootstrap_config(config)["bootstrap"]["snapshot"]
    if not str(snap.get("url", "")).startswith(BUCKET_PREFIX):
        log(f"pinned snapshot is not a bucket URL ({snap.get('url')}); nothing to check")
        return bool(snap.get("url"))
    bucket, name, _ = resolve_bucket(snap["url"], None)
    remote = remote_sha256(bucket, name, api)
    if remote is None:
        log(f"FAIL: {name} (or its .sha256) is not in bucket {bucket}. Run `weather-lab snapshot publish` first.")
        return False
    if remote != snap["sha256"]:
        log(f"FAIL: {name} in {bucket} has sha256 {remote[:12]}…, pinned {snap['sha256'][:12]}…")
        return False
    log(f"ok: {name} is in {bucket} with the pinned sha256 {remote[:12]}…")
    return True


def write_pin(primary: dict, fallbacks: list[dict], mounts: dict, config: Path = BOOTSTRAP_CONFIG) -> None:
    """Rewrite only the `snapshot:` block of the bootstrap config, keeping everything else verbatim."""
    lines = config.read_text().splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith("  snapshot:"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("  ") and not lines[i].startswith("    "))
    block = [
        "  snapshot:\n",
        f"    id: {primary['id']}\n",
        "    # Public Hugging Face Storage Bucket. Buckets are mutable and unversioned, so integrity rests on\n",
        "    # the pinned SHA-256: never overwrite a snapshot file; publish a new id instead\n",
        "    # (`weather-lab snapshot publish` does this and rewrites this block).\n",
        f"    url: {primary['url']}\n",
        f"    sha256: {primary['sha256']}\n",
        "    # Where the bucket is attached as a volume (the Space mounts it at /data). Used when present,\n",
        "    # otherwise the file is downloaded through the Hub API. Both paths are checksum-verified.\n",
        "    mounts:\n",
        *[f"      {k}: {v}\n" for k, v in mounts.items()],
        "    # Earlier immutable snapshots, tried in order only when the pinned one above cannot be fetched or\n",
        "    # fails its checksum (the app then shows which snapshot it is using). Each entry is pinned by its\n",
        "    # SHA-256, so a fallback can only ever install a known snapshot. Mounts above apply to them too.\n",
        "    fallbacks:\n" if fallbacks else "    fallbacks: []\n",
    ]
    for f in fallbacks:
        block += [f"      - id: {f['id']}\n", f"        url: {f['url']}\n", f"        sha256: {f['sha256']}\n"]
    config.write_text("".join(lines[:start] + block + lines[end:]))


def publish_snapshot(snapshot_id: str, bucket: str = DEFAULT_BUCKET, out_dir: Path | None = None,
                     config: Path = BOOTSTRAP_CONFIG, dry_run: bool = False, api=None, log=print) -> dict:
    api = api or (None if dry_run else _api())
    out_dir = out_dir or ROOT / "dist" / "snapshot"
    built = build_snapshot(out_dir, snapshot_id, log)
    name = f"{snapshot_id}.tar.gz"
    archive = Path(built["path"])
    url = f"{BUCKET_PREFIX}{bucket}/{name}"
    primary = {"id": snapshot_id, "url": url, "sha256": built["sha256"]}
    snap = load_bootstrap_config(config)["bootstrap"]["snapshot"]
    if dry_run:
        log(f"dry run: would upload {name} ({built['bytes'] / 1e6:.1f} MB) and {name}.sha256 to {bucket}, "
            f"then pin it in {config.relative_to(ROOT)}")
        return {"primary": primary, "uploaded": False, "dry_run": True}
    existing = remote_sha256(bucket, name, api)
    if existing is not None and existing != built["sha256"]:
        raise RuntimeError(f"{name} already exists in {bucket} with different content ({existing[:12]}…); "
                           "snapshot ids are immutable, choose a new --id")
    if existing is None:
        log(f"uploading {name} ({built['bytes'] / 1e6:.1f} MB) to {bucket}")
        api.batch_bucket_files(bucket, add=[(str(archive), name), (str(archive) + ".sha256", f"{name}.sha256")])
    else:
        log(f"{name} is already in {bucket} with the same content; not re-uploading")
    # verify the remote copy end to end (download and hash), not just the .sha256 sidecar
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / name
        api.download_bucket_files(bucket, [(name, str(dest))], raise_on_missing_files=True)
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
    if got != built["sha256"] or remote_sha256(bucket, name, api) != built["sha256"]:
        raise RuntimeError(f"remote verification failed for {name}: got {got[:12]}…")
    log(f"verified {name} in {bucket} (sha256 {got[:12]}…)")
    # fallbacks: previous primary first, then existing fallbacks; keep only entries present in the bucket
    candidates = ([{k: snap[k] for k in ("id", "url", "sha256")}] if snap.get("url") else []) + list(
        snap.get("fallbacks") or [])
    fallbacks, seen = [], {snapshot_id}
    for c in candidates:
        if c["id"] in seen or not str(c["url"]).startswith(BUCKET_PREFIX):
            continue
        seen.add(c["id"])
        b, n, _ = resolve_bucket(c["url"], None)
        if remote_sha256(b, n, api) == c["sha256"]:
            fallbacks.append(c)
        else:
            log(f"dropping fallback {c['id']}: not in {b} with its pinned checksum")
    write_pin(primary, fallbacks, snap.get("mounts") or {}, config)
    log(f"pinned {snapshot_id} in {config.relative_to(ROOT)} (fallbacks: {[f['id'] for f in fallbacks] or 'none'}); "
        "commit it and push to deploy")
    return {"primary": primary, "fallbacks": fallbacks, "uploaded": existing is None}
