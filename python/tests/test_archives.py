import io
import tarfile
import zipfile

import pytest

from checks.archives import checksums, directory_files, pack, unpack
from jepa_pusht.errors import StageError


def test_round_trip_and_integrity(tmp_path):
    files = {"LICENSE": b"text", "NOTICE": b"attribution", "nest/header.h": b"extern int x;"}
    first, second = tmp_path / "1.tar.gz", tmp_path / "2.tar.gz"
    pack(first, files)
    pack(second, files)
    assert first.read_bytes() == second.read_bytes()
    directory_files(tmp_path, [first.name, second.name])
    first_hash = checksums(tmp_path, [first.name])
    unpack(first, tmp_path / "unpacked", files)
    assert (tmp_path / "unpacked/nest/header.h").read_bytes() == files["nest/header.h"]
    with pytest.raises(StageError):
        directory_files(tmp_path, [first.name, second.name])
    with pytest.raises(StageError):
        unpack(first, tmp_path / "altered", {**files, "NOTICE": b"altered"})
    with pytest.raises(StageError):
        unpack(first, tmp_path / "omitted", {**files, "source": b"x"})
    first.write_bytes(b"edited")
    assert checksums(tmp_path, [first.name]) != first_hash


@pytest.mark.parametrize(
    "filename,body,kind",
    [
        ("../escape", b"data", tarfile.REGTYPE),
        ("/outside", b"data", tarfile.REGTYPE),
        ("unexpected", b"data", tarfile.REGTYPE),
        ("LICENSE", b"", tarfile.SYMTYPE),
        ("LICENSE", b"", tarfile.LNKTYPE),
        ("LICENSE", b"-----BEGIN PRIVATE KEY-----", tarfile.REGTYPE),
        ("LICENSE", b"access_token=sensitive-contents", tarfile.REGTYPE),
    ],
)
def test_bad_archive(tmp_path, filename, body, kind):
    path = tmp_path / "bad.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        item = tarfile.TarInfo(filename)
        item.type = kind
        item.size = len(body)
        archive.addfile(item, io.BytesIO(body))
    with pytest.raises(StageError):
        unpack(path, tmp_path / "dest", {"LICENSE": body})
    assert not (tmp_path / "escape").exists()


def test_duplicate_wheel_member(tmp_path):
    path = tmp_path / "bad.whl"
    with pytest.warns(UserWarning, match="Duplicate name"), zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a", b"1")
        archive.writestr("a", b"2")
    with pytest.raises(StageError):
        unpack(path, tmp_path / "dest", {"a": None})


def test_compiler_hardlink_is_input_only(tmp_path):
    from checks.package import binary_bytes
    from jepa_pusht.provenance import resolve_output

    release = tmp_path / "rust/target/release"
    src = release / "deps/jepa_plan-1234"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"planner")
    output = release / "jepa-plan"
    output.hardlink_to(src)
    assert binary_bytes(tmp_path, "jepa-plan") == b"planner"
    with pytest.raises(StageError):
        resolve_output(tmp_path, "rust/target/release/jepa-plan")
    src.write_bytes(b"install name " + bytes(tmp_path) + b"/libjepa_pusht.dylib")
    with pytest.raises(StageError) as error:
        binary_bytes(tmp_path, "jepa-plan")
    assert error.value.field == "build_path"
    src.write_bytes(b"planner")
    output.unlink()
    output.symlink_to(src)
    with pytest.raises(StageError):
        binary_bytes(tmp_path, "jepa-plan")
