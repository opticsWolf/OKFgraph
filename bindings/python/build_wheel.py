#!/usr/bin/env python3
"""Build the okfgraph wheel with the facade staged next to the binding.

Maturin resolves ``python-source`` relative to this crate directory and does not
package a parent path such as ``../../python``. The canonical facade remains at
the repository root under ``python/``; this script copies it into a temporary
``bindings/python/python`` staging directory, runs maturin, and then removes the
staging copy.

The native PDF plugin is built first and staged inside the ``okfgraph`` package
as ``okfgraph/_plugin/<library>``, so a single wheel (and a single PyPI
project) carries both the core and the optional converter.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "python"
STAGE = HERE / "python"
WHEELS = ROOT / "target" / "wheels"
SHARED_CACHE = ROOT / "target" / "lbug-shared"
PLUGIN_LIBRARIES = (
    "okfgraph_pdf.dll",
    "libokfgraph_pdf.so",
    "libokfgraph_pdf.dylib",
)


def lbug_version() -> str:
    """The pinned Ladybug core version from the environment or Cargo config."""
    override = os.environ.get("LBUG_VERSION")
    if override:
        return override.strip().lstrip("v")
    config = tomllib.loads(
        (ROOT / ".cargo" / "config.toml").read_text(encoding="utf-8")
    )
    return str(config["env"]["LBUG_VERSION"]["value"]).strip().lstrip("v")


def shared_lbug_archive() -> tuple[str, str]:
    """Return the private Ladybug release archive and cache key for this host."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Linux":
        if machine in ("x86_64", "amd64"):
            arch = "x86_64"
        elif machine in ("aarch64", "arm64"):
            arch = "aarch64"
        else:
            raise SystemExit(f"no prebuilt liblbug shared library for Linux {machine}")
        return f"liblbug-linux-{arch}.tar.gz", f"linux-{arch}"
    if system == "Darwin":
        if machine in ("arm64", "aarch64"):
            arch = "arm64"
        elif machine == "x86_64":
            arch = "x86_64"
        else:
            raise SystemExit(f"no prebuilt liblbug shared library for macOS {machine}")
        return f"liblbug-osx-{arch}.tar.gz", f"osx-{arch}"
    raise SystemExit(f"shared liblbug wheels are only built on Linux and macOS, not {system}")


def unix_shared_lbug_env() -> dict[str, str]:
    """Configure lbug to link its shared core on Linux/macOS wheels.

    Rust cdylibs restrict their exported symbols (ELF version script /
    Mach-O exported symbols list), so a statically linked liblbug.a cannot
    resolve the host symbols dynamically loaded Ladybug extensions need.
    Linking the published shared core keeps those symbols visible to the
    extensions. Windows exports them without a re-export list, so it stays
    on the static core.
    """
    library = os.environ.get("LBUG_LIBRARY_DIR")
    include = os.environ.get("LBUG_INCLUDE_DIR")
    if library and include:
        return {
            "LBUG_SHARED": "1",
            "LBUG_LIBRARY_DIR": library,
            "LBUG_INCLUDE_DIR": include,
        }

    version = lbug_version()
    archive_name, platform_key = shared_lbug_archive()
    dest = SHARED_CACHE / f"v{version}-{platform_key}"
    lib_name = "liblbug.dylib" if platform.system() == "Darwin" else "liblbug.so"
    required = (dest / "lbug.h", dest / "lbug.hpp", dest / lib_name)
    if not all(path.exists() for path in required):
        url = (
            f"https://github.com/LadybugDB/ladybug/releases/download/"
            f"v{version}/{archive_name}"
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="lbug-shared-", dir=dest.parent))
        try:
            archive = work / archive_name
            print(f"Downloading shared liblbug: {url}", flush=True)
            with urllib.request.urlopen(url) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            unpacked = work / "unpacked"
            unpacked.mkdir()
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(unpacked, filter="data")
            missing = [path.name for path in required if not (unpacked / path.name).exists()]
            if missing:
                raise SystemExit(f"{archive_name} is missing {', '.join(missing)}")
            if dest.exists():
                shutil.rmtree(dest)
            unpacked.replace(dest)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    return {
        "LBUG_SHARED": "1",
        "LBUG_LIBRARY_DIR": str(dest),
        "LBUG_INCLUDE_DIR": str(dest),
    }


def profile_dir(args: list[str]) -> tuple[str, list[str]]:
    """Return the cargo profile directory and the args that select it."""
    if "--release" in args:
        return "release", ["--release"]
    if "--profile" in args:
        index = args.index("--profile")
        name = args[index + 1]
        # Cargo maps the built-in `dev`/`test` profiles to target/debug.
        directory = "debug" if name in ("dev", "test") else name
        return directory, ["--profile", name]
    return "debug", ["--profile", "dev"]


def build_plugin(profile_args: list[str], directory: str) -> None:
    subprocess.check_call(
        ["cargo", "build", "-p", "okfgraph-pdf", *profile_args],
        cwd=ROOT,
    )
    built = ROOT / "target" / directory
    source = next(
        (built / name for name in PLUGIN_LIBRARIES if (built / name).is_file()),
        None,
    )
    if source is None:
        raise SystemExit(f"no PDF plugin library in {built}")
    destination = STAGE / "okfgraph" / "_plugin"
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination / source.name)


def main() -> int:
    extra_args = list(sys.argv[1:])
    python = os.environ.get("OKFGRAPH_WHEEL_PYTHON") or sys.executable
    if "--python" in extra_args:
        index = extra_args.index("--python")
        python = extra_args[index + 1]
        del extra_args[index:index + 2]
    # Repair by default: a Windows wheel without its OpenSSL DLLs fails
    # on any clean machine. Callers may still override this explicitly.
    if not any(arg.startswith("--auditwheel") for arg in extra_args):
        extra_args.insert(0, "--auditwheel=repair")
    if not any(arg in ("--release", "--profile") for arg in extra_args):
        extra_args += ["--profile", "dev"]
    directory, profile_args = profile_dir(extra_args)
    env = os.environ.copy()
    if os.name != "nt":
        env.update(unix_shared_lbug_env())

    shutil.rmtree(STAGE, ignore_errors=True)
    try:
        shutil.copytree(
            SOURCE / "okfgraph",
            STAGE / "okfgraph",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_plugin"),
        )
        build_plugin(profile_args, directory)
        WHEELS.mkdir(parents=True, exist_ok=True)
        # Maturin can skip DLL staging when it sees an already-patched artifact
        # in this scratch dir, leaving a .pyd that imports missing hashed DLLs.
        shutil.rmtree(ROOT / "target" / "maturin", ignore_errors=True)
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "maturin",
                "build",
                "--interpreter",
                python,
                "--out",
                str(WHEELS),
                *extra_args,
            ],
            cwd=HERE,
            env=env,
        )
    finally:
        shutil.rmtree(STAGE, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
