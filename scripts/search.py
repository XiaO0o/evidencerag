"""Search one paper with BM25 and print the best-matching paragraphs.

Usage:
    python scripts/search.py 1909.00694 "What is the seed lexicon?" [--split train] [--top-k 5]

Reads only the corpus file written by scripts/process_qasper.py.
"""

import argparse
import sys
from pathlib import Path

from evidencerag.qasper_source import VERSION
from evidencerag.retrieval import load_corpus, search_bm25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paper_id")
    parser.add_argument("question")
    parser.add_argument("--split", default="train", choices=["train", "dev"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--processed", type=Path, default=Path("data/processed") / f"qasper-v{VERSION}"
    )
    args = parser.parse_args()

    corpus_path = args.processed / f"corpus-{args.split}.jsonl"
    if not corpus_path.exists():
        sys.exit(f"{corpus_path} not found; run scripts/process_qasper.py first")
    corpus = load_corpus(corpus_path)
    if args.paper_id not in corpus:
        sys.exit(f"paper {args.paper_id} is not in the {args.split} split")

    units = corpus[args.paper_id]
    results = search_bm25(units, args.question, top_k=args.top_k)
    print(f"Paper {args.paper_id} ({len(units)} units), question: {args.question}")
    if not results:
        print("No paragraph shares a term with the question.")
        return
    for r in results:
        text = " ".join(r["text"].split())
        snippet = text if len(text) <= 160 else text[:157] + "..."
        print(
            f"{r['rank']}. {r['score']:6.3f}  {r['paragraph_id']}  [{r['section_name']}]"
        )
        print(f"   {snippet}")


if __name__ == "__main__":
    main()
