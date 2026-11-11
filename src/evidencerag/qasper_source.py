"""Pinned source of the QASPER v0.3 dataset: where it comes from and how it is verified.

Every archive and every extracted file has a recorded SHA-256 digest. A file whose
digest differs is rejected, so all later statistics and experiments are known to run
on exactly this version of the data.
"""

import hashlib
import shutil
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

VERSION = "0.3"
BASE_URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/"


@dataclass(frozen=True)
class Archive:
    filename: str
    sha256: str
    # Extracted member name -> SHA-256 of its content.
    members: dict[str, str]

    @property
    def url(self) -> str:
        return BASE_URL + self.filename


ARCHIVES = (
    Archive(
        filename="qasper-train-dev-v0.3.tgz",
        sha256="a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a",
        members={
            "qasper-train-v0.3.json": (
                "9458bfe76074a8fa8d1685af02bcc73537aa6d338ad20591dfaff1946bc88bf4"
            ),
            "qasper-dev-v0.3.json": (
                "2ae7ee62a65b1c4225791c70de80c2aad4e8998cf1fd4f09a53103db4f21af93"
            ),
            "README.md": "199ab78533b6155efd0af39614e61fb24c1d5ef6d907a5990dede570fd629b75",
        },
    ),
    Archive(
        filename="qasper-test-and-evaluator-v0.3.tgz",
        sha256="72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72",
        members={
            "qasper-test-v0.3.json": (
                "6e29ad410e6e39aa1936017fb965b30a20eb2e7751997f55b97c9d281aa884e5"
            ),
            "qasper_evaluator.py": (
                "781aba7cd8e524bef4f0a1b4bf3504e5b02cb1d8d5bf32a8f0a89dfa83e86bfe"
            ),
            "README-test.md": "64616ee7ee72494afe5cd8296ab8d1f30b134c8a3aafa556d035ec7c9b97414c",
        },
    ),
)


class ChecksumError(Exception):
    """A file's content does not match its recorded SHA-256 digest."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, expected_sha256: str) -> None:
    actual = sha256_of(path)
    if actual != expected_sha256:
        raise ChecksumError(
            f"{path}: SHA-256 mismatch\n  expected {expected_sha256}\n  actual   {actual}"
        )


def _matches(path: Path, expected_sha256: str) -> bool:
    return path.is_file() and sha256_of(path) == expected_sha256


def _download(url: str, dest: Path) -> None:
    partial = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
    partial.replace(dest)


def fetch_archive(archive: Archive, dest_dir: Path) -> list[str]:
    """Download, verify and extract one archive into dest_dir.

    Steps whose result is already present and verified are skipped.
    Returns a log line per step taken.
    """
    log = []
    archive_dir = dest_dir / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive_path = archive_dir / archive.filename

    if _matches(archive_path, archive.sha256):
        log.append(f"verified (already downloaded): {archive.filename}")
    else:
        _download(archive.url, archive_path)
        verify(archive_path, archive.sha256)
        log.append(f"downloaded and verified: {archive.filename}")

    if all(
        _matches(dest_dir / name, digest) for name, digest in archive.members.items()
    ):
        log.append(f"verified (already extracted): {', '.join(archive.members)}")
        return log

    with tarfile.open(archive_path, "r:gz") as tar:
        names = set(tar.getnames())
        if names != set(archive.members):
            raise ChecksumError(
                f"{archive.filename}: unexpected members {sorted(names)}, "
                f"expected {sorted(archive.members)}"
            )
        tar.extractall(dest_dir, filter="data")
    for name, digest in archive.members.items():
        verify(dest_dir / name, digest)
    log.append(f"extracted and verified: {', '.join(archive.members)}")
    return log
