"""Build distributions with fixed archive timestamps, independent of local file dates."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import copy
import gzip
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_EPOCH = 315532800
ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def copy_build_source(root, destination, output):
    """Exclude ignored build state; MANIFEST.in still selects distribution files."""
    excluded = {
        "build",
        "dist",
        "venv",
        ".venv",
        "node_modules",
        "__pycache__",
        "runs",
        "test-results",
        "mutants",
    }

    def ignore(directory, names):
        ignored = []
        for name in names:
            path = Path(directory) / name
            generated = (
                name in excluded
                or (path.is_dir() and (path / "pyvenv.cfg").is_file())
                or (path.is_dir() and (path / "conda-meta").is_dir())
                or name.endswith(".egg-info")
                or name.startswith(("htmlcov", ".coverage"))
                or (
                    name.startswith(".")
                    and path.is_dir()
                    and not (
                        Path(directory) == Path(root) and name in {".github", ".vscode"}
                    )
                )
                or (
                    Path(directory) == Path(root) / ".vscode"
                    and name not in {"settings.json", "extensions.json"}
                )
            )
            if (
                generated
                or path.resolve() == Path(output).resolve()
                or (Path(directory) == Path(root) and name == "data")
            ):
                ignored.append(name)
        return ignored

    shutil.copytree(root, destination, ignore=ignore, copy_function=shutil.copyfile)


def normalize_archive(source, destination, *, overwrite=False):
    """Copy members without extracting; discard original timestamps and user/group metadata."""
    source, destination = Path(source), Path(destination)
    if overwrite:
        with tempfile.TemporaryDirectory(
            prefix=".archive-", dir=destination.parent
        ) as folder:
            temporary = Path(folder) / destination.name
            normalize_archive(source, temporary)
            os.replace(temporary, destination)
        return
    if destination.exists():
        raise FileExistsError(destination)
    if source.name.endswith(".tar.gz"):
        with tarfile.open(source, "r:gz") as original, destination.open("xb") as stream:
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=stream, mtime=0
            ) as compressed:
                with tarfile.open(
                    fileobj=compressed, mode="w", format=tarfile.PAX_FORMAT
                ) as target:
                    for member in original:
                        info = copy.copy(member)
                        info.mtime = ARCHIVE_EPOCH
                        info.uid = info.gid = 0
                        info.uname = info.gname = ""
                        info.pax_headers = {}
                        content = (
                            original.extractfile(member) if member.isfile() else None
                        )
                        try:
                            target.addfile(info, content)
                        finally:
                            if content is not None:
                                content.close()
    elif source.suffix in {".zip", ".whl"}:
        with (
            zipfile.ZipFile(source) as original,
            zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as target,
        ):
            for member in original.infolist():
                info = zipfile.ZipInfo(member.filename, ZIP_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = member.external_attr
                target.writestr(info, original.read(member))
    else:
        raise ValueError(f"Unsupported archive: {source.name}")
    os.utime(destination, (ARCHIVE_EPOCH, ARCHIVE_EPOCH))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace matching artifacts only after successful creation",
    )
    parser.add_argument("--sdist", action="store_true")
    parser.add_argument("--wheel", action="store_true")
    parser.add_argument(
        "--repository-zip", action="store_true", help="Committed Git tree only"
    )
    parser.add_argument(
        "--no-isolation", action="store_true", help="Use installed build dependencies"
    )
    parser.add_argument("--outdir", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    if args.repository_zip and (args.sdist or args.wheel):
        parser.error("Choose repository ZIP or package distributions")
    output = args.outdir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Temporary cleanup is confined to a verified child of the intended output.
    with tempfile.TemporaryDirectory(prefix=".release-build-", dir=output) as temporary:
        staging = Path(temporary).resolve()
        assert staging.is_relative_to(output) and staging != output
        if args.repository_zip:
            source = staging / "decoder-lab-HEAD.zip"
            subprocess.run(
                [
                    "git",
                    "archive",
                    "--format=zip",
                    "--prefix=decoder-lab/",
                    f"--output={source}",
                    "HEAD",
                ],
                cwd=ROOT,
                check=True,
            )
        else:
            clean = staging / "source"
            copy_build_source(ROOT, clean, output)
            if args.no_isolation:
                # This project declares setuptools as its backend. No network or
                # separate frontend is needed when dependencies are installed.
                code = (
                    "from setuptools import build_meta as b; import sys; "
                    "destination = sys.argv[1]; kinds = sys.argv[2:]; "
                    "[getattr(b, 'build_' + kind)(destination) for kind in kinds]"
                )
                kinds = []
                if args.sdist or not args.wheel:
                    kinds.append("sdist")
                if args.wheel or not args.sdist:
                    kinds.append("wheel")
                command = [sys.executable, "-c", code, str(staging), *kinds]
            else:
                command = [sys.executable, "-m", "build", "--outdir", str(staging)]
                command += [
                    flag
                    for flag, enabled in (
                        ("--sdist", args.sdist),
                        ("--wheel", args.wheel),
                    )
                    if enabled
                ]
            env = {**os.environ, "SOURCE_DATE_EPOCH": str(ARCHIVE_EPOCH)}
            subprocess.run(command, cwd=clean, env=env, check=True)
        if not args.repository_zip:
            if (args.sdist or not args.wheel) and not list(staging.glob("*.tar.gz")):
                raise RuntimeError(
                    "Backend did not produce the requested source distribution"
                )
            if (args.wheel or not args.sdist) and not list(staging.glob("*.whl")):
                raise RuntimeError("Backend did not produce the requested wheel")
        for source in sorted(staging.iterdir()):
            if source.name.endswith((".tar.gz", ".whl", ".zip")):
                target = output / source.name
                normalize_archive(source, target, overwrite=args.overwrite)
                print(target)


if __name__ == "__main__":
    main()
