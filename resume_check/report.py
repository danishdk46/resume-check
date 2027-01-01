import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot

from resume_check.experiment import best_grouped_model
from resume_check.models import MODEL_LABELS

README = Path("README.md")
EXPLAIN = Path("docs/EXPLAIN.md")
RESULTS_FOLDER = Path("results")
RANDOM_COLOUR, GROUPED_COLOUR = "#257de0", "#f47230"
TEXT_COLOUR, GRID_COLOUR = "#191919", "#dddddd"
SIZE_BINS = {"1": (1, 1), "2": (2, 2), "3": (3, 3), "4": (4, 4), "5-9": (5, 9), "10+": (10, None)}


def percent(share: float) -> str:
    return f"{100 * share:.1f}%"


def points(difference: float) -> str:
    rounded = round(100 * difference, 1)
    return f"{rounded:+.1f}" if rounded else "0.0"


def read_results(folder: Path = RESULTS_FOLDER) -> dict:
    names = ("data", "duplicates", "experiment", "file_test")
    return {name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8")) for name in names}


def answer_sentence(results: dict) -> str:
    parts = []
    for dataset, summary in results["experiment"].items():
        model = best_grouped_model(summary)
        scores = summary["models"][model]
        share = results["duplicates"][dataset]["limits"]["0.8"]["share_of_rows_with_a_copy"]
        parts.append(
            f"on **{dataset}**, {percent(share)} of the resumes have a copy, and the best model "
            f"({MODEL_LABELS[model]}) scores "
            f"{percent(scores['random']['accuracy_mean'])} with a random split but "
            f"{percent(scores['grouped']['accuracy_mean'])} when copies stay on one side "
            f"({points(scores['random_minus_grouped_accuracy'])} points)"
        )
    return f"**Answer:** {'; '.join(parts)}."


def accuracy_table(experiment: dict) -> list[str]:
    lines = [
        "| Dataset | Model | Random | Grouped | Random minus grouped | Unique | Macro F1 random | Macro F1 grouped |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for dataset, summary in experiment.items():
        for model, scores in summary["models"].items():
            accuracy = [
                f"{percent(scores[split]['accuracy_mean'])} (sd {100 * scores[split]['accuracy_std']:.1f})"
                for split in ("random", "grouped", "unique")
            ]
            difference = f"**{points(scores['random_minus_grouped_accuracy'])}**"
            macro_f1 = [f"{scores[split]['macro_f1_mean']:.3f}" for split in ("random", "grouped")]
            cells = [dataset, MODEL_LABELS[model], *accuracy[:2], difference, accuracy[2], *macro_f1]
            lines.append(f"| {' | '.join(cells)} |")
    return lines


def copy_table(experiment: dict) -> list[str]:
    lines = [
        "| Dataset | Model | Test resumes with a copy in training | Test resumes without |",
        "| --- | --- | --- | --- |",
    ]
    for dataset, summary in experiment.items():
        for model, scores in summary["models"].items():
            if model != "most_common":
                with_copy, without_copy = scores["random_accuracy_with_copy"], scores["random_accuracy_without_copy"]
                cells = [dataset, MODEL_LABELS[model], percent(with_copy), percent(without_copy)]
                lines.append(f"| {' | '.join(cells)} |")
    return lines


def copies_sentence(experiment: dict) -> str:
    parts = [f"{percent(summary['random_tests_with_copy_share'])} on {name}" for name, summary in experiment.items()]
    return f"Share of test resumes in the random split that have a copy in the training data: {', '.join(parts)}."


def duplicates_table(duplicates: dict) -> list[str]:
    lines = [
        "| Dataset | Resumes | Groups | With a copy | With limit 0.7 | With limit 0.9 | Largest group "
        "| Groups with mixed labels |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for dataset, description in duplicates.items():
        limits = description["limits"]
        shares = [percent(limits[limit]["share_of_rows_with_a_copy"]) for limit in ("0.8", "0.7", "0.9")]
        counts = limits["0.8"]
        mixed = f"{counts['groups_with_different_categories']} of {counts['groups_with_copies']} groups with copies"
        cells = [dataset, f"{counts['rows']:,}", f"{counts['groups']:,}", *shares, str(counts["largest_group"]), mixed]
        lines.append(f"| {' | '.join(cells)} |")
    return lines


def lsh_sentence(duplicates: dict) -> str:
    check = duplicates["atlas"]["lsh_check"]
    return (
        f"LSH check on atlas: {check['sampled_resumes']} random resumes were compared with all "
        f"{check['compared_with']:,} different texts by brute force. They have {check['near_copy_pairs']} near-copy "
        f"pairs, and LSH missed {check['missed_by_lsh']}."
    )


def seed_sentence(experiment: dict) -> str:
    parts = []
    for dataset, summary in experiment.items():
        by_seed = summary["models"][best_grouped_model(summary)]["random_minus_grouped_accuracy_by_seed"]
        parts.append(f"{', '.join(points(difference) for difference in by_seed.values())} on {dataset}")
    return f"Difference of the best model for seeds 0, 1 and 2, in points: {'; '.join(parts)}."


def file_table(file_test: dict) -> list[str]:
    lines = [
        "| Format | Files | Failed | Words recovered | Same prediction | Milliseconds per file |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for extension in ("pdf", "docx"):
        counts = file_test[extension]
        shares = [percent(counts["share_of_words_recovered"]), percent(counts["share_with_same_prediction"])]
        speed = f"{counts['mean_milliseconds_per_file']:.0f}"
        cells = [extension.upper(), str(counts["files"]), str(counts["failed"]), *shares, speed]
        lines.append(f"| {' | '.join(cells)} |")
    return lines


def document_blocks(results: dict) -> dict[Path, dict[str, str]]:
    """Return the generated parts of each document, by marker name."""
    experiment, duplicates = results["experiment"], results["duplicates"]
    answer = answer_sentence(results)
    seeds, copies, lsh = seed_sentence(experiment), copies_sentence(experiment), lsh_sentence(duplicates)
    return {
        README: {
            "answer": answer,
            "accuracy": "\n".join([*accuracy_table(experiment), "", seeds]),
            "copies": "\n".join([*copy_table(experiment), "", copies]),
            "duplicates": "\n".join([*duplicates_table(duplicates), "", lsh]),
            "files": "\n".join(file_table(results["file_test"])),
        },
        EXPLAIN: {"numbers": "\n\n".join([answer, seeds, copies, lsh])},
    }


def fill_markers(text: str, blocks: dict[str, str]) -> str:
    for name, block in blocks.items():
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        pattern = re.compile(f"{re.escape(start)}.*?{re.escape(end)}", re.DOTALL)
        if not pattern.search(text):
            raise ValueError(f"The document has no markers for '{name}'")
        text = pattern.sub(lambda _: f"{start}\n{block}\n{end}", text)
    return text


def style_axes(axes) -> None:
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID_COLOUR)
    axes.tick_params(length=0, colors=TEXT_COLOUR)
    axes.grid(axis="y", color=GRID_COLOUR, linewidth=0.8)
    axes.set_axisbelow(True)


def draw_accuracy_chart(experiment: dict, path: Path) -> None:
    size = (5.5 * len(experiment), 4.2)
    figure, panels = pyplot.subplots(1, len(experiment), figsize=size, sharey=True, squeeze=False)
    for axes, (dataset, summary) in zip(panels[0], experiment.items()):
        for offset, split, colour in ((-0.2, "random", RANDOM_COLOUR), (0.2, "grouped", GROUPED_COLOUR)):
            heights = [100 * scores[split]["accuracy_mean"] for scores in summary["models"].values()]
            positions = [position + offset for position in range(len(heights))]
            bars = axes.bar(positions, heights, width=0.37, color=colour, label=f"{split.capitalize()} split")
            axes.bar_label(bars, fmt="%.1f", padding=2, fontsize=8, color=TEXT_COLOUR)
        labels = [MODEL_LABELS[model].replace("common category", "common\ncategory") for model in summary["models"]]
        axes.set_xticks(range(len(labels)), labels)
        axes.set_ylim(0, 108)
        axes.set_yticks(range(0, 101, 20))
        axes.set_title(dataset, color=TEXT_COLOUR, loc="left")
        axes.set_xlabel("Model", color=TEXT_COLOUR)
        style_axes(axes)
    panels[0][0].set_ylabel(f"Mean accuracy over {summary['runs_per_split']} runs (%)", color=TEXT_COLOUR)
    handles, names = panels[0][0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper right", ncols=2, frameon=False, labelcolor=TEXT_COLOUR)
    save_chart(figure, path)


def count_groups_in_bins(groups_by_size: dict[str, int]) -> list[int]:
    return [
        sum(count for size, count in groups_by_size.items() if int(size) >= low and (high is None or int(size) <= high))
        for low, high in SIZE_BINS.values()
    ]


def draw_copies_chart(duplicates: dict, path: Path) -> None:
    figure, panels = pyplot.subplots(1, len(duplicates), figsize=(5.5 * len(duplicates), 4.2), squeeze=False)
    for axes, (dataset, description) in zip(panels[0], duplicates.items()):
        counts = count_groups_in_bins(description["limits"]["0.8"]["groups_by_size"])
        bars = axes.bar(list(SIZE_BINS), counts, width=0.5, color=RANDOM_COLOUR)
        axes.bar_label(bars, padding=2, fontsize=9, color=TEXT_COLOUR)
        axes.set_ylim(bottom=0)
        axes.margins(y=0.1)
        axes.set_title(dataset, color=TEXT_COLOUR, loc="left")
        axes.set_xlabel("Resumes in the group (1 = no copy)", color=TEXT_COLOUR)
        axes.set_ylabel("Number of groups", color=TEXT_COLOUR)
        style_axes(axes)
    save_chart(figure, path)


def save_chart(figure, path: Path) -> None:
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=150, facecolor="white")
    pyplot.close(figure)


def draw_charts(results: dict, folder: Path) -> None:
    draw_accuracy_chart(results["experiment"], folder / "accuracy.png")
    draw_copies_chart(results["duplicates"], folder / "copies.png")


def write_report() -> None:
    results = read_results()
    draw_charts(results, RESULTS_FOLDER)
    for document, blocks in document_blocks(results).items():
        filled = fill_markers(document.read_text(encoding="utf-8"), blocks)
        document.write_text(filled, encoding="utf-8", newline="\n")
