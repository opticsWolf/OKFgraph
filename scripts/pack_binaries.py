#!/usr/bin/env python3
"""Pack one release asset: a staged directory in, an archive and its `.sha256` out.

The release job calls it once per platform::

    python scripts/pack_binaries.py dist/okfgraph-0.18.0-x86_64-pc-windows-msvc \\
        dist/okfgraph-0.18.0-x86_64-pc-windows-msvc.zip

`.zip` is written for Windows, `.tar.gz` everywhere else; the archive holds the
staged directory by name.
"""

from __future__ import annotations

import hashlib
import pathlib
import sys
import tarfile
import zipfile


def write_zip(stage: pathlib.Path, archive: pathlib.Path) -> None:
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(stage.parent))


def write_tarball(stage: pathlib.Path, archive: pathlib.Path) -> None:
    with tarfile.open(archive, "w:gz") as bundle:
        bundle.add(stage, arcname=stage.name)


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        raise SystemExit(__doc__)
    stage = pathlib.Path(argv[1])
    archive = pathlib.Path(argv[2])
    if not stage.is_dir():
        raise SystemExit(f"no staged directory at {stage}")
    if archive.suffix == ".zip":
        write_zip(stage, archive)
    elif archive.suffixes[-2:] == [".tar", ".gz"]:
        write_tarball(stage, archive)
    else:
        raise SystemExit(f"unknown archive type: {archive}")
    line = f"{sha256(archive)}  {archive.name}\n"
    # LF even on Windows: `sha256sum -c` would read a CR as part of the name.
    archive.with_name(archive.name + ".sha256").write_text(
        line, encoding="ascii", newline="\n"
    )
    print(line, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
