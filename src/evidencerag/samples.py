"""Fixed samples of papers, on which answer settings are chosen before one run on a whole split.

A sample is drawn once by scripts/draw_sample.py and committed as
experiments/samples/<name>.json, so every experiment that names it gets the same
questions, whatever the Python version. Experiments sample whole papers, as the
bootstrap does, and keep every question of each paper.
"""

import json
import random
from pathlib import Path

SAMPLES_DIR = Path("experiments/samples")
KEYS = {"description", "split", "papers", "seed", "method", "questions", "paper_ids"}
METHOD = "random.Random(seed).sample of the split's sorted paper IDs, then sorted"


def draw(paper_ids: list[str], papers: int, seed: int) -> list[str]:
    """`papers` distinct paper IDs, drawn as METHOD says."""
    population = sorted(set(paper_ids))
    if not 0 < papers <= len(population):
        raise ValueError(f"cannot draw {papers} of {len(population)} papers")
    return sorted(random.Random(seed).sample(population, papers))


def path(name: str, directory: Path = SAMPLES_DIR) -> Path:
    return directory / f"{name}.json"


def load(name: str, directory: Path = SAMPLES_DIR) -> dict:
    """A committed sample, after checking that it is complete and consistent."""
    sample_path = path(name, directory)
    if not sample_path.exists():
        raise FileNotFoundError(
            f"{sample_path} not found; draw it with scripts/draw_sample.py"
        )
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    if set(sample) != KEYS:
        raise ValueError(f"{sample_path}: keys must be {sorted(KEYS)}")
    ids = sample["paper_ids"]
    if len(ids) != sample["papers"] or ids != sorted(set(ids)):
        raise ValueError(
            f"{sample_path}: paper_ids must be {sample['papers']} sorted, distinct IDs"
        )
    return sample


def select(annotations: list[dict], sample: dict) -> list[dict]:
    """The questions of the sample's papers, in their order in the annotations."""
    chosen = set(sample["paper_ids"])
    selected = [q for q in annotations if q["paper_id"] in chosen]
    absent = chosen - {q["paper_id"] for q in selected}
    if absent:
        raise ValueError(
            f"{len(absent)} papers of the sample have no question in these annotations"
        )
    return selected
