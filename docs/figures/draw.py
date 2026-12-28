"""Draw the figures of the README from the recorded experiments.

Usage:
    python docs/figures/draw.py

Writes docs/figures/*.svg, each in a light and a dark version. Reads the results of
experiments/ and example.json, which holds the path of one question: the first six
paragraphs that each step ranked for it, by ID. Needs matplotlib, which is not among the
project's dependencies.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as Curve

OUT = Path(__file__).resolve().parent
EXPERIMENTS = OUT.parents[1] / "experiments"
INCH = 100  # pixels; GitHub shows the figures 846 pixels wide

STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10.5,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "xtick.major.size": 3.5,
    "xtick.major.width": 0.8,
    "axes.grid": True,
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "svg.fonttype": "path",
    "svg.hashsalt": "evidencerag-readme",
    "figure.dpi": INCH,
    "savefig.transparent": True,
}
THEMES = {
    "light": {
        "ink": "#000000",
        "soft": "#6e6e6e",
        "grid": "#d9d9d9",
        "fill": "#ececec",
        "paper": "#ffffff",
        "blue": "#33608c",
        "grey": "#a9a9a9",
        "red": "#a8383b",
    },
    "dark": {
        "ink": "#e6edf3",
        "soft": "#9aa4ae",
        "grid": "#2f353d",
        "fill": "#262c34",
        "paper": "#0d1117",
        "blue": "#86b0dc",
        "grey": "#6b747e",
        "red": "#e08a8a",
    },
}


def use(theme: str) -> dict:
    c = THEMES[theme]
    plt.rcParams.update(STYLE)
    plt.rcParams.update(
        {
            "text.color": c["ink"],
            "axes.labelcolor": c["ink"],
            "axes.edgecolor": c["ink"],
            "xtick.color": c["ink"],
            "ytick.color": c["ink"],
            "grid.color": c["grid"],
            "axes.facecolor": "none",
        }
    )
    return c


def place(fig, x: float, y: float, w: float, h: float):
    """Axes at a place given in pixels from the top left corner."""
    width, height = fig.get_size_inches() * INCH
    return fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])


def canvas(width: float, height: float):
    """A figure to draw on, with its coordinates in pixels from the top left corner."""
    fig = plt.figure(figsize=(width / INCH, height / INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def below(fig, x: float, text: str) -> None:
    """The label of one part of the figure, centred on x."""
    width, height = fig.get_size_inches() * INCH
    fig.text(x / width, 8 / height, text, ha="center", va="baseline", fontsize=11)


def save(fig, name: str, theme: str) -> None:
    path = OUT / f"{name}-{theme}.svg"
    fig.savefig(path, metadata={"Date": None})
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    plt.close(fig)


def results(experiment: str) -> dict:
    path = EXPERIMENTS / experiment / "results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def percent(measure: dict, key: str = "value") -> tuple[float, float, float]:
    """A recorded number and its 95% interval, in percent."""
    low, high = measure["ci95"]
    return 100 * measure[key], 100 * low, 100 * high


def box(ax, c: dict, x: float, y: float, w: float, h: float, text: str, **more) -> None:
    """A box around (x, y) to (x + w, y + h) with its text in the middle."""
    dashed = more.pop("dashed", False)
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            fc=c["paper"],
            ec=c["soft"] if dashed else c["ink"],
            lw=0.9,
            ls=(0, (4, 3)) if dashed else "-",
            zorder=3,
        )
    )
    style = {"ha": "center", "va": "center", "zorder": 4, "linespacing": 1.25} | more
    ax.text(x + w / 2, y + h / 2, text, **style)


def arrow(ax, start: tuple, end: tuple, color: str, bend: float = 0, **more) -> None:
    """An arrow. With bend it is a curve that leaves and arrives horizontally."""
    (x0, y0), (x1, y1) = start, end
    if bend:
        points = [start, (x0 + bend, y0), (x1 - bend, y1), end]
        curve = Curve(points, [Curve.MOVETO] + 3 * [Curve.CURVE4])
    else:
        curve = Curve([start, end])
    style = {"arrowstyle": "-|>", "mutation_scale": 8, "lw": 1, "zorder": 5} | more
    ax.add_patch(FancyArrowPatch(path=curve, color=color, **style))


# --- One question on its way through the pipeline ---

ROW = 18  # height of one paragraph in a ranking, in pixels
WIDE = 88  # width of a ranking


def ranking(
    ax, c: dict, x: float, y: float, name: str, note: str, ids: list, gold: str
):
    """A ranking whose first row begins at y. Returns the middle of the gold row."""
    middle = x + WIDE / 2
    ax.text(middle, y - 26, name, ha="center", va="center", fontweight="bold")
    ax.text(
        middle, y - 11, note, ha="center", va="center", style="italic", fontsize=9.5
    )
    found = None
    for i, paragraph in enumerate(ids):
        top = y + i * ROW
        right = paragraph == gold
        ax.add_patch(
            Rectangle(
                (x, top),
                WIDE,
                ROW,
                fc=c["blue"] if right else c["paper"],
                ec=c["ink"],
                lw=0.6,
                zorder=3,
            )
        )
        ax.text(
            middle,
            top + ROW / 2,
            paragraph,
            ha="center",
            va="center",
            fontsize=10,
            color=c["paper"] if right else c["ink"],
            fontweight="bold" if right else "normal",
            zorder=4,
        )
        ax.text(
            x - 5,
            top + ROW / 2,
            str(i + 1),
            ha="right",
            va="center",
            fontsize=9.5,
            color=c["blue"] if right else c["soft"],
            fontweight="bold" if right else "normal",
        )
        if right:
            found = top + ROW / 2
    ax.text(middle, y + len(ids) * ROW + 11, r"$\vdots$", ha="center", va="center")
    return found


def pipeline(theme: str) -> None:
    c = use(theme)
    example = json.loads((OUT / "example.json").read_text(encoding="utf-8"))
    bm25, dense, fusion, reranker = example["ranked"].values()
    gold = example["evidence"]
    fig, ax = canvas(846, 330)
    high = 6 * ROW
    upper, lower, centre = 40, 208, 124

    box(
        ax,
        c,
        1,
        centre + high / 2 - 40,
        118,
        80,
        "“By how much do\nthey outperform\nstandard BERT?”",
        style="italic",
    )
    at_bm25 = ranking(ax, c, 180, upper, "BM25", "the same words", bm25, gold)
    at_dense = ranking(
        ax, c, 180, lower, "Embeddings", "a similar meaning", dense, gold
    )
    at_fusion = ranking(ax, c, 334, centre, "Fusion", "both rankings", fusion, gold)
    at_reranker = ranking(
        ax, c, 488, centre, "Reranker", "reads the first 20", reranker, gold
    )
    for row in (upper, lower):
        arrow(ax, (119, centre + high / 2), (166, row + high / 2), c["ink"], bend=26)
    arrow(ax, (268, at_bm25), (320, at_fusion), c["blue"], bend=26)
    arrow(ax, (268, at_dense), (320, at_fusion), c["blue"], bend=26)
    arrow(ax, (422, at_fusion), (474, at_reranker), c["blue"], bend=26)

    middle = centre + high / 2
    ax.text(657, middle - 35, "Claude", ha="center", va="center", fontweight="bold")
    box(ax, c, 620, middle - 24, 74, 48, "reads the\nfirst ten", style="italic")
    arrow(ax, (576, at_reranker), (620, middle - 10), c["blue"], bend=22)
    box(
        ax,
        c,
        727,
        middle - 86,
        118,
        62,
        "“up to four\npercentage points\nin accuracy”",
        style="italic",
    )
    ax.text(786, middle - 97, "Answer", ha="center", va="center", fontweight="bold")
    ax.text(
        786,
        middle - 12,
        f"cites {gold}",
        ha="center",
        va="center",
        color=c["blue"],
        fontweight="bold",
    )
    arrow(ax, (694, middle - 10), (727, middle - 55), c["blue"], bend=16)
    box(
        ax,
        c,
        727,
        middle + 32,
        118,
        44,
        "“Not enough\nevidence”",
        style="italic",
        dashed=True,
        color=c["soft"],
    )
    ax.text(
        786,
        middle + 93,
        "if none of the ten\nhas the answer",
        ha="center",
        va="center",
        fontsize=9.5,
        color=c["soft"],
        linespacing=1.15,
    )
    arrow(
        ax,
        (694, middle + 10),
        (727, middle + 54),
        c["soft"],
        bend=16,
        linestyle=(0, (4, 3)),
    )
    save(fig, "pipeline", theme)


# --- What each part brings, and when the system declines ---

STEPS = {
    "2026-12-05_dev-random": "Random order",
    "2026-12-05_dev-bm25-baseline": "BM25",
    "2026-12-05_dev-bm25-combined": "+ stemming, headings",
    "2026-12-05_dev-dense-qwen3": "Embeddings",
    "2026-12-05_dev-fusion-rrf": "Fusion of both",
    "2026-12-05_dev-rerank-qwen3": "+ reranker",
}
ANSWERERS = {
    "2026-12-17_test-answers-opus-v1-k10": "EvidenceRAG",
    "2026-12-17_test-answers-top-paragraph": "First paragraph",
    "2026-12-17_test-answers-refuse": "Always declines",
}


def whisker(ax, y: float, measure: tuple, color: str, **more) -> None:
    """The 95% interval of a number, as a line with ends."""
    value, low, high = measure
    ax.errorbar(
        value,
        y,
        xerr=[[value - low], [high - value]],
        fmt="none",
        ecolor=color,
        elinewidth=1.1,
        capsize=2.6,
        capthick=1.1,
        **more,
    )


def rows(ax, labels: list) -> None:
    """One row for each label, the first on top."""
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.grid(axis="y", visible=False)


def f1_scores(ax, c: dict, y: float, metrics: dict, key: str = "value") -> None:
    """Answer-F1 and Evidence-F1 of one row. The first row names them."""
    for metric, name, mark, color, inside, shift in (
        ("answer_f1", "Answer-F1", "o", c["blue"], c["blue"], -0.14),
        ("evidence_f1", "Evidence-F1", "s", c["red"], c["paper"], 0.14),
    ):
        score = percent(metrics[metric], key)
        whisker(ax, y + shift, score, color, zorder=3)
        style = {"color": color, "mfc": inside, "ms": 5.5, "mew": 1.2, "zorder": 4}
        ax.plot(score[0], y + shift, mark, **style)
        beside = {"textcoords": "offset points", "va": "center", "fontsize": 10}
        if y == 0:
            left = min(score[1], 0) if key == "difference" else score[1]
            at = (left, y + shift)
            ax.annotate(name, at, (-6, 0), ha="right", color=color, **beside)
        if key == "value":
            at = (score[2], y + shift)
            ax.annotate(f"{score[0]:.1f}", at, (5, 0), ha="left", **beside)


def scores(theme: str) -> None:
    c = use(theme)
    fig = plt.figure(figsize=(8.46, 2.58))

    a = place(fig, 136, 10, 176, 180)
    for y, name in enumerate(STEPS):
        hit = percent(results(name)["metrics"]["hit@5"])
        last = y == len(STEPS) - 1
        a.barh(y, hit[0], height=0.62, color=c["blue"] if last else c["grey"])
        whisker(a, y, hit, c["ink"])
        a.text(hit[2] + 2.5, y, f"{hit[0]:.1f}", ha="left", va="center", fontsize=10)
    rows(a, list(STEPS.values()))
    a.set(xlim=(0, 100), xlabel="questions (%)")

    b = place(fig, 428, 10, 164, 180)
    for y, name in enumerate(ANSWERERS):
        f1_scores(b, c, y, results(name)["metrics"])
    rows(b, list(ANSWERERS.values()))
    b.set(xlim=(0, 100), xlabel="score (%)")

    d = place(fig, 716, 10, 122, 180)
    refusals = results("2026-12-17_test-answers-opus-v1-k10")["refusals"]
    by_context = refusals["answerable"]["by_context"]
    groups = {
        "Evidence among\nthe ten": by_context["evidence_in_context"],
        "Evidence not\namong them": by_context["evidence_not_in_context"],
        "No answer in\nthe paper": refusals["unanswerable"],
    }
    for y, group in enumerate(groups.values()):
        share = percent(group["refused"])
        d.barh(y, share[0], height=0.5, color=c["blue"])
        whisker(d, y, share, c["ink"])
        d.text(share[2] + 3, y, f"{share[0]:.1f}", ha="left", va="center", fontsize=10)
    rows(d, list(groups))
    d.set(xlim=(0, 105), xlabel="declined (%)", xticks=(0, 50, 100))

    below(fig, 224, "(a) Evidence in the first five")
    below(fig, 510, "(b) Answers")
    below(fig, 777, "(c) Declined questions")
    save(fig, "scores", theme)


# --- The agent, and how it compares ---

FLOWS = {
    "2026-12-27_answers-haiku-v1-k10-open-papers": "Pipeline, Haiku",
    "2026-12-27_answers-haiku-v1-k10-bm25-open-papers": "Pipeline, Haiku,\nBM25 only",
    "2026-12-11_answers-opus-v1-k10": "Pipeline, Opus",
}


def agent(theme: str) -> None:
    c = use(theme)
    fig, ax = canvas(846, 246)
    y = 62
    box(ax, c, 1, y - 24, 68, 48, "Question", style="italic")
    box(ax, c, 112, y - 24, 100, 48, "Claude Haiku", fontweight="bold")
    box(ax, c, 112, y + 72, 100, 48, "Search\n(BM25)")
    box(ax, c, 255, y - 24, 84, 48, "Check of the\ncitations")
    box(ax, c, 382, y - 24, 60, 48, "Answer", style="italic")
    for start, end in ((69, 112), (212, 255), (339, 382)):
        arrow(ax, (start, y), (end, y), c["ink"])
    arrow(ax, (142, y + 24), (142, y + 72), c["blue"])
    arrow(ax, (182, y + 72), (182, y + 24), c["blue"])
    note = {"va": "center", "style": "italic", "color": c["blue"]}
    ax.text(136, y + 48, "query", ha="right", **note)
    ax.text(188, y + 48, "five paragraphs", ha="left", **note)
    ax.text(162, y + 133, "up to five rounds", ha="center", va="center", fontsize=9.5)

    b = place(fig, 566, 10, 272, 170)
    record = results("2026-12-27_agent-haiku-open-papers")["fixed_flow"]
    for y, name in enumerate(FLOWS):
        f1_scores(b, c, y, record[name]["metrics"], "difference")
    b.axvline(0, color=c["ink"], lw=0.9)
    rows(b, list(FLOWS.values()))
    b.set(xlim=(-20, 20), xlabel="agent minus pipeline (points)")
    below(fig, 221, "(a) The agent")
    below(fig, 702, "(b) Compared with the pipeline")
    save(fig, "agent", theme)


if __name__ == "__main__":
    for theme in THEMES:
        pipeline(theme)
        scores(theme)
        agent(theme)
