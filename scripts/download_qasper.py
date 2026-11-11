"""Download QASPER v0.3 from the official source and verify it by SHA-256.

Usage:
    python scripts/download_qasper.py [--dest data/raw/qasper-v0.3]

Safe to re-run: files that are already present and verified are not downloaded again.
"""

import argparse
from pathlib import Path

from evidencerag.qasper_source import ARCHIVES, VERSION, fetch_archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dest", type=Path, default=Path("data/raw") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    for archive in ARCHIVES:
        for line in fetch_archive(archive, args.dest):
            print(line)
    print(f"QASPER v{VERSION} is ready in {args.dest}")


if __name__ == "__main__":
    main()
