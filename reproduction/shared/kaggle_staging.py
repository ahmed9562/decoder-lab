"""Stage read-only mounted inputs before experiments; standard library only."""

import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path


def _plain(path):
    path = Path(path).absolute()
    if any(
        p.is_symlink() or getattr(p, "is_junction", lambda: False)()
        for p in (path, *path.parents)
    ):
        raise ValueError(f"Symlink paths are not supported: {path}")
    return path.resolve()


def _relative(relative):
    relative = str(relative)
    if (
        "\\" in relative
        or ":" in relative
        or any(p in {"", ".", ".."} for p in relative.split("/"))
    ):
        raise ValueError(f"Unsafe relative path: {relative}")
    return relative


def _inside(root, relative):
    relative = _relative(relative)
    target = _plain(root / relative)
    if not target.is_relative_to(root) or target == root:
        raise ValueError(f"Path escapes root: {relative}")
    return target


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _walk_error(error):
    raise error


def bundle_members(source):
    """Validate a reproduction ZIP before any extraction or module loading."""
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members")
        hashes = json.loads(archive.read("BUNDLE_MANIFEST.json"))["sha256"]
        if set(names) != set(hashes) | {"BUNDLE_MANIFEST.json"}:
            raise ValueError("Archive manifest/member mismatch")
        result = []
        for name, digest in hashes.items():
            if not name.startswith("decoder-lab/"):
                raise ValueError("Expected decoder-lab/ archive root")
            relative = name.removeprefix("decoder-lab/")
            _relative(relative)
            info = archive.getinfo(name)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Archive symlink is not supported")
            with archive.open(name) as stream:
                actual = hashlib.sha256()
                for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    actual.update(chunk)
            if actual.hexdigest() != digest:
                raise ValueError("Bundle SHA-256 mismatch: " + name)
            result.append((name, relative, info.file_size, digest))
        return result


def plan(jobs, *, max_workers=12, reserve_bytes=256 * 1024**2, overwrite=False):
    """Inspect all inputs/targets and group capacity by actual filesystem."""
    jobs = list(jobs)
    if (
        isinstance(max_workers, bool)
        or not isinstance(max_workers, int)
        or max_workers < 1
        or reserve_bytes < 0
    ):
        raise ValueError("Positive integer workers and nonnegative reserve required")
    files, directories, targets, devices = [], [], set(), {}
    for job in jobs:
        source, destination = _plain(job["src"]), _plain(job["dst"])
        if not source.exists():
            raise FileNotFoundError(source)
        if (
            source == destination
            or source in destination.parents
            or destination in source.parents
        ):
            raise ValueError("Source and destination must not overlap")
        mode = job.get("mode", "copy")
        if (
            (mode == "bundle" or source.is_dir())
            and destination.exists()
            and not destination.is_dir()
        ):
            raise ValueError(f"Expected destination directory: {destination}")
        candidates = []
        if mode == "bundle":
            if job.get("items") is not None:
                raise ValueError("Bundle staging does not accept items")
            candidates = [
                (destination / relative, member, size, digest)
                for member, relative, size, digest in bundle_members(source)
            ]
        elif mode == "copy" and source.is_file():
            if job.get("items") is not None:
                raise ValueError("File staging does not accept items")
            candidates = [(destination, None, source.stat().st_size, None)]
        elif mode == "copy" and source.is_dir():
            selected = (
                list(source.iterdir())
                if job.get("items") is None
                else [_inside(source, item) for item in job["items"]]
            )
            directories.append(str(destination))
            for item in selected:
                item = _plain(item)
                if not item.exists() or not item.is_relative_to(source):
                    raise ValueError(f"Invalid selected item: {item}")
                paths = [item]
                if item.is_dir():
                    paths = []
                    for folder, dirs, names in os.walk(
                        item, followlinks=False, onerror=_walk_error
                    ):
                        for name in dirs:
                            _plain(Path(folder) / name)
                        directories.append(
                            str(destination / Path(folder).relative_to(source))
                        )
                        paths.extend(Path(folder) / name for name in names)
                for path in paths:
                    path = _plain(path)
                    if not path.is_file():
                        raise ValueError(f"Unsupported input: {path}")
                    candidates.append(
                        (
                            destination / path.relative_to(source),
                            str(path),
                            path.stat().st_size,
                            None,
                        )
                    )
        else:
            raise ValueError(f"Unsupported mode/input: {mode}, {source}")
        for target, member, size, digest in candidates:
            target = _plain(target)
            if target in targets:
                raise ValueError(f"Duplicate destination: {target}")
            targets.add(target)
            if any(p.exists() and not p.is_dir() for p in target.parents):
                raise ValueError(f"Destination parent is not a directory: {target}")
            if target.exists() and not target.is_file():
                raise ValueError(f"Destination is not a regular file: {target}")
            if mode == "bundle" or source.is_file():
                origin = source
            else:
                assert member is not None
                origin = Path(member)
            snapshot = origin.stat()
            files.append(
                {
                    "job": job["name"],
                    "source": str(origin),
                    "destination": str(target),
                    "member": member if mode == "bundle" else None,
                    "sha256": digest,
                    "size": size,
                    "source_size": snapshot.st_size,
                    "source_mtime_ns": snapshot.st_mtime_ns,
                }
            )
            parent = target.parent
            while not parent.exists():
                parent = parent.parent
            device = parent.stat().st_dev
            group = devices.setdefault(
                device, {"probe": str(parent), "required_bytes": 0}
            )
            # Existing targets may need an additional complete temporary copy.
            group["required_bytes"] += size if overwrite or not target.exists() else 0
    if targets & {Path(p) for p in directories}:
        raise ValueError("Destination is selected as both a file and a directory")
    for target in targets | {Path(p) for p in directories}:
        if any(parent in targets for parent in target.parents):
            raise ValueError("A file destination is another destination's parent")
        for job in jobs:
            source = _plain(job["src"])
            if target == source or (source.is_dir() and target.is_relative_to(source)):
                raise ValueError("Destination overlaps another staging input")
    for group in devices.values():
        group["free_bytes"] = shutil.disk_usage(group["probe"]).free
        if group["required_bytes"] + reserve_bytes > group["free_bytes"]:
            raise OSError(f"Insufficient free space: {group}")
    return {
        "files": files,
        "directories": sorted(set(directories)),
        "capacity": list(devices.values()),
        "workers": max_workers,
        "reserve_bytes": reserve_bytes,
        "total_bytes": sum(f["size"] for f in files),
    }


def describe(value):
    print(
        f"Staging: {len(value['files']):,} files | {value['total_bytes'] / 1024**3:.3f} GiB | {value['workers']} workers",
        flush=True,
    )
    for group in value["capacity"]:
        print(
            f"Filesystem {group['probe']}: required {group['required_bytes'] / 1024**3:.3f} GiB, free {group['free_bytes'] / 1024**3:.3f} GiB",
            flush=True,
        )


def stage(
    jobs, *, max_workers=12, overwrite=False, report=None, reserve_bytes=256 * 1024**2
):
    """Copy atomically per file; identical existing files are checksum-verified."""
    jobs = list(jobs)
    value = plan(
        jobs, max_workers=max_workers, reserve_bytes=reserve_bytes, overwrite=overwrite
    )
    if report is not None:
        report = _plain(report)
        if report.exists():
            raise FileExistsError(report)
        for job in jobs:
            source = _plain(job["src"])
            if report == source or (source.is_dir() and report.is_relative_to(source)):
                raise ValueError("Report overlaps inputs")
        if any(report == Path(row["destination"]) for row in value["files"]):
            raise ValueError("Report overlaps copy destination")
    describe(value)
    started = time.perf_counter()
    result = {
        "status": "running",
        "copied": 0,
        "verified_existing": 0,
        "completed_bytes": 0,
        "files": [],
        "plan": value,
    }

    def copy_one(row):
        source, target = Path(row["source"]), _plain(row["destination"])
        current = source.stat()
        if (current.st_size, current.st_mtime_ns) != (
            row["source_size"],
            row["source_mtime_ns"],
        ):
            raise ValueError(f"Source changed after planning: {source}")
        expected = row["sha256"]
        if target.exists() and not overwrite:
            if target.stat().st_size != row["size"]:
                raise FileExistsError(
                    f"Existing size differs: {target}; choose a fresh destination or explicitly overwrite"
                )
            expected = expected or _sha(source)
            if _sha(target) != expected:
                raise FileExistsError(
                    f"Existing content differs: {target}; choose a fresh destination or explicitly overwrite"
                )
            after = source.stat()
            if (after.st_size, after.st_mtime_ns) != (
                row["source_size"],
                row["source_mtime_ns"],
            ):
                raise ValueError(f"Source changed while verifying: {source}")
            return {
                "destination": str(target),
                "status": "verified_existing",
                "bytes": row["size"],
            }
        target.parent.mkdir(parents=True, exist_ok=True)
        _plain(target)
        handle, name = tempfile.mkstemp(prefix=".staging-", dir=target.parent)
        os.close(handle)
        temporary = Path(name)
        try:
            if row["member"] is None:
                # Preserve executable bits: a copied harness Git checkout must
                # not become dirty merely because staging changed file modes.
                shutil.copy2(source, temporary)
            else:
                with (
                    zipfile.ZipFile(source) as archive,
                    archive.open(row["member"]) as stream,
                    temporary.open("wb") as output,
                ):
                    shutil.copyfileobj(stream, output, length=4 * 1024**2)
            current = source.stat()
            if (current.st_size, current.st_mtime_ns) != (
                row["source_size"],
                row["source_mtime_ns"],
            ):
                raise ValueError(f"Source changed while copying: {source}")
            if temporary.stat().st_size != row["size"] or (
                expected and _sha(temporary) != expected
            ):
                raise ValueError(f"Copy validation failed: {target}")
            # Existing originals stay intact until a full replacement is ready.
            if target.exists() and not overwrite:
                raise FileExistsError(target)
            temporary.replace(target)
            return {
                "destination": str(target),
                "status": "copied",
                "bytes": row["size"],
            }
        finally:
            temporary.unlink(missing_ok=True)

    def progress():
        elapsed = time.perf_counter() - started
        print(
            f"Staging {len(result['files'])}/{len(value['files'])} | copied {result['copied']} | verified existing {result['verified_existing']} | {result['completed_bytes'] / 1024**3:.3f} GiB | {elapsed:.1f}s",
            flush=True,
        )

    try:
        for directory in value["directories"]:
            _plain(directory).mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            pending = {executor.submit(copy_one, row): row for row in value["files"]}
            first_error = None
            last = time.perf_counter()
            while pending:
                done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    planned = pending.pop(future)
                    try:
                        row = future.result()
                    except Exception as exc:  # noqa: BLE001 -- preserve each failed copy and finish in-flight work
                        first_error = first_error or exc
                        result["files"].append(
                            {
                                "destination": planned["destination"],
                                "status": "failed",
                                "error": str(exc),
                            }
                        )
                        continue
                    result["files"].append(row)
                    result[row["status"]] += 1
                    result["completed_bytes"] += row["bytes"]
                if not pending or time.perf_counter() - last >= 1:
                    progress()
                    last = time.perf_counter()
            if first_error is not None:
                raise first_error
        if not value["files"]:
            progress()
        result["status"] = "completed"
    except BaseException as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["seconds"] = time.perf_counter() - started
        if report is not None:
            path = _plain(report)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
