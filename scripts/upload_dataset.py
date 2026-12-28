"""Put the questions about the open papers into LangSmith, as a dataset.

Usage:
    python scripts/upload_dataset.py

The dataset is called qasper-open-papers. It has the 153 questions of QASPER about the 45
papers under CC BY or CC0 (evidencerag.agent.open_papers), each with the answers of its
annotators. It has two parts, which LangSmith calls splits:

- practice: the 53 questions about 14 papers that the agent may be improved with.
- comparison: the 100 questions about the other papers, on which it is compared.

This is free, and LangSmith keeps a dataset until it is deleted. Questions that are there
already are not sent again. To change the dataset, delete it in LangSmith first.

The key, LANGSMITH_API_KEY, is read from .env (see .env.example), or from the shell if it
is set there. Run from the repository root, with the agent extra installed.
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langsmith.utils import LangSmithError

from evidencerag.agent import evaluate, tracing
from evidencerag.agent.open_papers import open_papers
from evidencerag.ask import AskError
from evidencerag.evaluation import load_annotations
from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import load_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    corpus_path = args.processed / "corpus-train.jsonl"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found; run scripts/process_qasper.py first")
    papers = load_corpus(corpus_path)
    examples = [
        evaluate.example(question, papers[question["paper_id"]])
        for question in load_annotations(args.processed / "annotations-train.jsonl")
        if question["paper_id"] in open_papers()
    ]

    # What the shell already sets is kept.
    load_dotenv(".env")
    if not os.environ.get("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY is not set: put it in .env (see .env.example)")
    try:
        tracing.check_agent()
        new = evaluate.upload(examples)
        dataset = tracing.client().read_dataset(dataset_name=evaluate.DATASET)
    except (AskError, LangSmithError) as error:
        sys.exit(str(error))

    splits = Counter(example["split"] for example in examples)
    print(f"{evaluate.DATASET}: {len(examples)} questions, {new} of them new.")
    print(", ".join(f"{count} for {split}" for split, count in splits.items()))
    print(f"See it at {dataset.url}")


if __name__ == "__main__":
    main()
