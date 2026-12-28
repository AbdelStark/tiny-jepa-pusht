"""Create reproducible tar files. Read only named, bounded, independent regular members."""

from __future__ import annotations

import gzip
import io
import re
import stat
import tarfile
import zipfile
from pathlib import Path

from jepa_pusht.provenance import logical, resolve_output
from jepa_pusht.records import exact, require

LIMIT = 64 << 20
SECRET = re.compile(
    rb"-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----|"
    rb"(?:gh[pousr]_|github_pat_)[a-zA-Z0-9_]{20,}|AKIA[A-Z0-9]{16}|"
    rb"(?:X-Amz-Signature|X-Goog-Signature|access_token)=[^ &\n]{8,}|"
    rb"(?:password|api[_-]?key|secret[_-]?key|token)\s*[:=]\s*['\"][^'\"\n]{8,}['\"]",
    re.I,
)


def pack(path, entries):
    with (
        path.open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for name, raw in sorted(entries.items()):
            info = tarfile.TarInfo(logical(name))
            info.size = len(raw)
            info.mode = 0o755 if name == "jepa-plan" else 0o644
            archive.addfile(info, io.BytesIO(raw))


def unpack(path: Path, destination: Path, expected: dict[str, bytes | None]) -> None:
    require(not path.is_symlink() and 0 < path.stat().st_size <= LIMIT, "archive")
    destination.mkdir(parents=True, exist_ok=False)
    seen = set()
    size = 0
    dirs = {str(p) for name in expected for p in Path(logical(name)).parents if str(p) != "."}

    def member(name, length, stream):
        nonlocal size
        logical(name)
        require(name in expected and name not in seen, "member")
        seen.add(name)
        size += length
        require(0 <= length <= LIMIT and size <= LIMIT, "expanded")
        with stream() as data:
            raw = data.read(length + 1)
        require(len(raw) == length and not SECRET.search(raw), "contents")
        if expected[name] is not None:
            require(expected[name] == raw, "member_digest", "E_INTEGRITY")
        dest = resolve_output(destination, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as file:
            file.write(raw)

    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            for info in wheel.infolist():
                require(
                    not info.is_dir()
                    and info.filename == info.orig_filename
                    and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG),
                    "member",
                )
                member(info.filename, info.file_size, lambda i=info: wheel.open(i))
    else:
        with tarfile.open(path, mode="r:gz") as archive:
            for item in archive:
                if item.isdir():
                    require(logical(item.name) in dirs, "directory")
                    continue
                require(item.isreg() and not item.issparse(), "type")
                member(item.name, item.size, lambda i=item: archive.extractfile(i))
                if item.name == "jepa-plan":
                    require(item.mode & 0o111 != 0, "executable")
                    (destination / item.name).chmod(0o755)
    exact(sorted(seen), sorted(expected), "members")


def checksums(directory, names):
    from jepa_pusht.provenance import sha256_file

    return "".join(
        f"{sha256_file(resolve_output(directory, n))}  {n}\n" for n in sorted(names)
    ).encode()


def directory_files(directory, names):
    files = sorted(p.name for p in directory.iterdir())
    exact(files, sorted(names), "files")
    for name in names:
        require(resolve_output(directory, name).is_file(), "file")
