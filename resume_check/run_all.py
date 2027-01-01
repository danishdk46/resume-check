import argparse
import json
import time
from pathlib import Path

import pandas

from resume_check.data import ATLAS, CLASSIC, DATA_FOLDER, Dataset, load
from resume_check.duplicates import assign_groups, describe_duplicates, find_all_copies
from resume_check.experiment import best_grouped_model, collect_errors, run_dataset, summarise
from resume_check.file_test import run_file_test
from resume_check.report import RESULTS_FOLDER, draw_charts, read_results, write_report
from resume_check.screen import save_page_model
from resume_check.splits import SEEDS, rows_to_use

QUICK_FOLDER = DATA_FOLDER / "quick_results"


def write_json(folder: Path, name: str, content: dict) -> None:
    text = json.dumps(content, indent=2, allow_nan=False)
    (folder / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


def save_errors(errors: pandas.DataFrame, path: Path) -> None:
    if path.exists():
        print(f"{path.as_posix()} already exists and is kept, because it may contain your notes", flush=True)
    else:
        errors.to_csv(path, index=False)


def run(datasets: list[Dataset], seeds: tuple[int, ...], folder: Path) -> dict:
    """Run every measurement, write it to the folder, and return the rows and best model of each dataset."""
    folder.mkdir(parents=True, exist_ok=True)
    data, duplicates, experiment, outcome = {}, {}, {}, {}
    for dataset in datasets:
        rows, data[dataset.name] = load(dataset)
        print(f"{dataset.name}: {data[dataset.name]}", flush=True)
        copies = find_all_copies(rows["clean"])
        duplicates[dataset.name] = describe_duplicates(rows["clean"], rows["category"], copies)
        rows["group_id"] = assign_groups(len(rows), copies)
        kept, left_out = rows_to_use(rows["category"], rows["group_id"])
        print(f"{dataset.name}: duplicates done, {len(left_out)} categories left out", flush=True)
        rows = rows.iloc[kept].reset_index(drop=True)
        runs = run_dataset(rows, seeds)
        runs.to_csv(folder / f"runs_{dataset.name}.csv", index=False, lineterminator="\n")
        experiment[dataset.name] = {
            "rows": len(rows),
            "categories": int(rows["category"].nunique()),
            "categories_left_out": left_out,
            "share_of_rows_with_a_copy": float(rows["group_id"].duplicated(keep=False).mean()),
            **summarise(runs),
        }
        outcome[dataset.name] = rows, best_grouped_model(experiment[dataset.name])
    write_json(folder, "data", data)
    write_json(folder, "duplicates", duplicates)
    write_json(folder, "experiment", experiment)
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the whole project in order.")
    parser.add_argument("--quick", action="store_true", help="small dataset, one seed, writes to data/quick_results")
    quick = parser.parse_args().quick
    start = time.perf_counter()
    if quick:
        datasets, seeds, folder = [CLASSIC], SEEDS[:1], QUICK_FOLDER
    else:
        datasets, seeds, folder = [ATLAS, CLASSIC], SEEDS, RESULTS_FOLDER
    outcome = run(datasets, seeds, folder)
    main_rows, best_model = outcome[datasets[0].name]
    write_json(folder, "file_test", {"dataset": datasets[0].name, **run_file_test(main_rows)})
    print("File test done", flush=True)
    if quick:
        draw_charts(read_results(folder), folder)
    else:
        save_errors(collect_errors(main_rows, best_model), DATA_FOLDER / "errors_to_read.csv")
        save_page_model(main_rows)
        write_report()
    print(f"Finished in {(time.perf_counter() - start) / 60:.1f} minutes. Results are in {folder.as_posix()}/")


if __name__ == "__main__":
    main()
