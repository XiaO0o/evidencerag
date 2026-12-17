"""Embed every unit of an experiment's split, once, for dense retrieval.

Usage:
    python scripts/build_embeddings.py experiments/<id> [--force] [--batch-size 16]

Reads the model settings and the split from the experiment's config.json, whose
retriever is dense or holds one dense component (in a fusion, or as the first stage of
a reranker), and writes
    data/embeddings/<model>-<settings hash>/<split>.npy            one vector per unit
    data/embeddings/<model>-<settings hash>/<split>.ids.json       paragraph ID and text hash per row
    data/embeddings/<model>-<settings hash>/<split>.manifest.json  settings, data, versions, time
Nothing here is committed. An existing store is kept unless --force is given.
Needs the dense extra: python -m pip install -e ".[dense]". Run from the repository root.
"""

import argparse
import json
import platform
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from evidencerag import dense
from evidencerag.provenance import git_state
from evidencerag.qasper_source import VERSION, sha256_of
from evidencerag.retrieval import configs_within, load_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path, help="folder containing config.json")
    parser.add_argument(
        "--force", action="store_true", help="rebuild an existing store"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    config = json.loads((args.experiment / "config.json").read_text(encoding="utf-8"))
    parts = [c for c in configs_within(config["retriever"]) if c["method"] == "dense"]
    if len(parts) != 1:
        sys.exit(f"{args.experiment} has {len(parts)} dense retrievers; one is needed")
    retriever = dict(parts[0])
    retriever.pop("method")
    retriever.pop("rank_abstract", None)
    settings = dense.Settings(**retriever)
    split = config["split"]
    directory = dense.EMBEDDINGS_DIR / settings.store_name()
    if (directory / f"{split}.npy").exists() and not args.force:
        print(f"{directory}/{split}.npy already exists; use --force to rebuild")
        return

    corpus_path = args.processed / f"corpus-{split}.jsonl"
    units = [unit for paper in load_corpus(corpus_path).values() for unit in paper]
    print(
        f"embedding {len(units):,} units of {split} with {settings.model} on {settings.device}"
    )
    encoder = dense.SentenceTransformerEncoder(settings, batch_size=args.batch_size)
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    started = time.perf_counter()
    manifest = dense.build_store(
        units,
        encoder,
        directory,
        split,
        {
            "settings": settings.document_key(),
            "corpus_file": corpus_path.name,
            "corpus_sha256": sha256_of(corpus_path),
            "built_at": started_at,
            **git_state(),
            "python": platform.python_version(),
            "packages": {
                name: version(name)
                for name in ("torch", "sentence-transformers", "transformers", "numpy")
            },
        },
    )
    seconds = time.perf_counter() - started
    manifest["seconds"] = seconds
    (directory / f"{split}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {directory}/{split}.npy: {manifest['units']:,} vectors of "
        f"{manifest['dimensions']} dimensions in {seconds / 60:.1f} min; "
        f"{manifest['units_truncated']} units truncated at {settings.max_length} tokens"
    )


if __name__ == "__main__":
    main()
