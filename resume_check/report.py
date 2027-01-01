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
        parts.append(
            f"on **{dataset}**, {percent(summary['share_of_rows_with_a_copy'])} of the resumes have a copy, "
            f"and the best model "
            f"({MODEL_LABELS[model]}) scores "
            f"{percent(scores['random']['accuracy_mean'])} with a random split but "
            f"{percent(scores['grouped']['accuracy_mean'])} when copies stay on one side "
            f"({points(scores['random_minus_grouped_accuracy'])} points)"
        )
    return f"**Answer:** {'; '.join(parts)}."


def accuracy_table(experiment: dict) -> list[str]:
    lines = [
        "| Dataset | Model | Random % | Grouped % | Difference | Unique % | F1 random | F1 grouped |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for dataset, summary in experiment.items():
        for model, scores in summary["models"].items():
            accuracy = [
                f"{100 * scores[split]['accuracy_mean']:.1f} ({100 * scores[split]['accuracy_std']:.1f})"
                for split in ("random", "grouped", "unique")
            ]
            difference = f"**{points(scores['random_minus_grouped_accuracy'])}**"
            macro_f1 = [f"{scores[split]['macro_f1_mean']:.3f}" for split in ("random", "grouped")]
            cells = [dataset, MODEL_LABELS[model], *accuracy[:2], difference, accuracy[2], *macro_f1]
            lines.append(f"| {' | '.join(cells)} |")
    return lines


def left_out_sentence(experiment: dict) -> str:
    parts = [f"{', '.join(summary['categories_left_out']) or 'none'} ({name})" for name, summary in experiment.items()]
    return f"Categories left out because they have fewer than 5 groups: {'; '.join(parts)}."


def copy_table(experiment: dict) -> list[str]:
    lines = [
        "| Dataset | Model | Tests with a copy in training | Tests without |",
        "| --- | --- | --- | --- |",
    ]
    for dataset, summary in experiment.items():
        for model, scores in summary["models"].items():
            if model != "most_common":
                cells = [dataset, MODEL_LABELS[model]]
                for kind in ("with_copy", "without_copy"):
                    cells.append(f"{percent(scores[f'random_accuracy_{kind}'])} of {summary[f'random_tests_{kind}']:,}")
                lines.append(f"| {' | '.join(cells)} |")
    return lines


def copies_sentence(experiment: dict) -> str:
    parts = []
    for dataset, summary in experiment.items():
        with_copy, without_copy = summary["random_tests_with_copy"], summary["random_tests_without_copy"]
        parts.append(f"{percent(with_copy / (with_copy + without_copy))} on {dataset}")
    return f"Share of tests in the random split that have a copy in the training data: {', '.join(parts)}."


def duplicates_table(duplicates: dict) -> list[str]:
    lines = [
        "| Dataset | Resumes | Groups | With a copy | Limit 0.7 | Limit 0.9 | Largest group | Mixed labels |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for dataset, description in duplicates.items():
        limits = description["limits"]
        shares = [percent(limits[limit]["share_of_rows_with_a_copy"]) for limit in ("0.8", "0.7", "0.9")]
        counts = limits["0.8"]
        mixed = f"{counts['groups_with_different_categories']} of {counts['groups_with_copies']:,}"
        cells = [dataset, f"{counts['rows']:,}", f"{counts['groups']:,}", *shares, str(counts["largest_group"]), mixed]
        lines.append(f"| {' | '.join(cells)} |")
    return lines


def lsh_sentence(duplicates: dict) -> str:
    check = duplicates["atlas"]["lsh_check"]
    parts = [
        f"{counts['near_copy_pairs']} pairs at limit {limit} ({counts['missed_by_lsh']} missed by LSH)"
        for limit, counts in check["limits"].items()
    ]
    return (
        f"LSH check on atlas: {check['sampled_texts']} random texts were compared with all "
        f"{check['compared_with']:,} different texts by brute force. Near-copies found: {', '.join(parts)}."
    )


def seed_table(experiment: dict) -> list[str]:
    lines = [
        "| Random minus grouped, in points | Seed 0 | Seed 1 | Seed 2 |",
        "| --- | --- | --- | --- |",
    ]
    for dataset, summary in experiment.items():
        for model, scores in summary["models"].items():
            differences = [points(value) for value in scores["random_minus_grouped_accuracy_by_seed"].values()]
            lines.append(f"| {dataset}, {MODEL_LABELS[model]} | {' | '.join(differences)} |")
    return lines


def file_table(file_test: dict) -> list[str]:
    lines = [
        "| Format | Files | Failed | Words recovered | Same prediction | Milliseconds to read and classify |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for extension in ("pdf", "docx"):
        counts = file_test[extension]
        shares = [percent(counts["share_of_words_recovered"]), percent(counts["share_with_same_prediction"])]
        speed = f"{counts['mean_milliseconds_per_file']:.0f}"
        cells = [extension.upper(), str(counts["files"]), str(counts["failed"]), *shares, speed]
        lines.append(f"| {' | '.join(cells)} |")
    return lines


def files_sentence(file_test: dict) -> str:
    parts = []
    for extension in ("pdf", "docx"):
        counts = file_test[extension]
        parts.append(
            f"{extension.upper()} {counts['failed']} of {counts['files']} failed, "
            f"{percent(counts['share_of_words_recovered'])} of words recovered, "
            f"{percent(counts['share_with_same_prediction'])} same predictions"
        )
    return f"{'; '.join(parts)}."


def document_blocks(results: dict) -> dict[Path, dict[str, str]]:
    """Return the generated parts of each document, by marker name."""
    experiment, duplicates = results["experiment"], results["duplicates"]
    answer = answer_sentence(results)
    copies, lsh = copies_sentence(experiment), lsh_sentence(duplicates)
    return {
        README: {
            "answer": answer,
            "accuracy": "\n".join([*accuracy_table(experiment), "", left_out_sentence(experiment)]),
            "duplicates": "\n".join(duplicates_table(duplicates)),
            "files": files_sentence(results["file_test"]),
        },
        EXPLAIN: {
            "numbers": "\n\n".join(
                [
                    answer,
                    "\n".join(seed_table(experiment)),
                    copies,
                    "\n".join(copy_table(experiment)),
                    lsh,
                    "\n".join(file_table(results["file_test"])),
                ]
            )
        },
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
