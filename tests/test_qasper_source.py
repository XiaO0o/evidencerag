"""Tests for download verification. They build small archives locally and use no network."""

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from evidencerag import qasper_source
from evidencerag.qasper_source import (
    ARCHIVES,
    Archive,
    ChecksumError,
    fetch_archive,
    verify,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_tgz(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


@pytest.fixture
def local_archive(tmp_path, monkeypatch):
    """A tiny archive served from disk instead of the network."""
    files = {"a.json": b'{"x": 1}', "b.txt": b"hello"}
    source = tmp_path / "source.tgz"
    _make_tgz(source, files)
    archive = Archive(
        filename="tiny.tgz",
        sha256=_sha256(source.read_bytes()),
        members={name: _sha256(data) for name, data in files.items()},
    )
    downloads = []

    def fake_download(url, dest):
        downloads.append(url)
        dest.write_bytes(source.read_bytes())

    monkeypatch.setattr(qasper_source, "_download", fake_download)
    return archive, files, downloads


def test_verify_accepts_matching_file(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abc")
    verify(path, _sha256(b"abc"))


def test_verify_rejects_changed_file(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"abd")
    with pytest.raises(ChecksumError):
        verify(path, _sha256(b"abc"))


def test_fetch_downloads_and_extracts(tmp_path, local_archive):
    archive, files, downloads = local_archive
    dest = tmp_path / "dest"
    fetch_archive(archive, dest)
    assert downloads == [archive.url]
    for name, data in files.items():
        assert (dest / name).read_bytes() == data


def test_fetch_is_idempotent(tmp_path, local_archive):
    archive, _, downloads = local_archive
    dest = tmp_path / "dest"
    fetch_archive(archive, dest)
    fetch_archive(archive, dest)
    assert len(downloads) == 1


def test_fetch_restores_tampered_extracted_file(tmp_path, local_archive):
    archive, files, _ = local_archive
    dest = tmp_path / "dest"
    fetch_archive(archive, dest)
    (dest / "a.json").write_bytes(b"tampered")
    fetch_archive(archive, dest)
    assert (dest / "a.json").read_bytes() == files["a.json"]


def test_fetch_rejects_archive_with_wrong_digest(tmp_path, local_archive):
    archive, _, _ = local_archive
    wrong = Archive(archive.filename, "0" * 64, archive.members)
    with pytest.raises(ChecksumError):
        fetch_archive(wrong, tmp_path / "dest")


def test_fetch_rejects_unexpected_members(tmp_path, local_archive):
    archive, _, _ = local_archive
    incomplete = Archive(
        archive.filename, archive.sha256, {"a.json": archive.members["a.json"]}
    )
    with pytest.raises(ChecksumError):
        fetch_archive(incomplete, tmp_path / "dest")


def test_pinned_digests_are_well_formed():
    for archive in ARCHIVES:
        for digest in [archive.sha256, *archive.members.values()]:
            assert len(digest) == 64
            assert set(digest) <= set("0123456789abcdef")
