from collections.abc import Iterable, Sequence

import numpy
import pandas
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score

from resume_check.models import MODEL_LABELS, make_models, make_vectorizer
from resume_check.splits import SEEDS, SPLITS, make_folds

ERRORS_TO_READ = 30
ERROR_TEXT_LENGTH = 600


def run_fold(
    rows: pandas.DataFrame, train_rows: Sequence[int], test_rows: Sequence[int], model_names: Iterable[str]
) -> tuple[TfidfVectorizer, dict[str, numpy.ndarray]]:
    """Fit the features and the models on the training rows, and predict the test rows."""
    train, test = rows.iloc[train_rows], rows.iloc[test_rows]
    vectorizer = make_vectorizer()
    train_features = vectorizer.fit_transform(train["clean"])
    test_features = vectorizer.transform(test["clean"])
    models = make_models()
    predictions = {
        name: models[name].fit(train_features, train["category"]).predict(test_features) for name in model_names
    }
    return vectorizer, predictions


def accuracy_or_missing(true: pandas.Series, predicted: numpy.ndarray) -> float:
    return accuracy_score(true, predicted) if len(true) else float("nan")


def run_dataset(rows: pandas.DataFrame, seeds: Sequence[int] = SEEDS) -> pandas.DataFrame:
    """Return one line per split, seed, fold and model."""
    runs = []
    for split in SPLITS:
        for seed in seeds:
            for fold, (train_rows, test_rows) in enumerate(make_folds(split, rows["category"], rows["group_id"], seed)):
                test = rows.iloc[test_rows]
                has_copy = test["group_id"].isin(rows["group_id"].iloc[train_rows]).to_numpy()
                _, predictions = run_fold(rows, train_rows, test_rows, MODEL_LABELS)
                for model, predicted in predictions.items():
                    runs.append(
                        {
                            "split": split,
                            "seed": seed,
                            "fold": fold,
                            "model": model,
                            "train_rows": len(train_rows),
                            "test_rows": len(test_rows),
                            "accuracy": accuracy_score(test["category"], predicted),
                            "macro_f1": f1_score(test["category"], predicted, average="macro", zero_division=0),
                            "tests_with_copy": int(has_copy.sum()),
                            "tests_without_copy": int((~has_copy).sum()),
                            "accuracy_with_copy": accuracy_or_missing(test["category"][has_copy], predicted[has_copy]),
                            "accuracy_without_copy": accuracy_or_missing(
                                test["category"][~has_copy], predicted[~has_copy]
                            ),
                        }
                    )
            print(f"  {split} split, seed {seed}: done", flush=True)
    return pandas.DataFrame(runs)


def summarise(runs: pandas.DataFrame) -> dict:
    models = {}
    for model, model_runs in runs.groupby("model", sort=False):
        scores = {}
        for split, split_runs in model_runs.groupby("split", sort=False):
            scores[split] = {
                "accuracy_mean": split_runs["accuracy"].mean(),
                "accuracy_std": split_runs["accuracy"].std(),
                "macro_f1_mean": split_runs["macro_f1"].mean(),
                "macro_f1_std": split_runs["macro_f1"].std(),
            }
        random_runs = model_runs[model_runs["split"] == "random"]
        scores["random_minus_grouped_accuracy"] = scores["random"]["accuracy_mean"] - scores["grouped"]["accuracy_mean"]
        by_seed = model_runs.pivot_table(index="seed", columns="split", values="accuracy")
        scores["random_minus_grouped_accuracy_by_seed"] = {
            str(seed): difference for seed, difference in (by_seed["random"] - by_seed["grouped"]).items()
        }
        scores["random_accuracy_with_copy"] = random_runs["accuracy_with_copy"].mean()
        scores["random_accuracy_without_copy"] = random_runs["accuracy_without_copy"].mean()
        models[model] = scores
    one_model = runs[runs["model"] == runs["model"].iloc[0]].groupby("split")
    random_tests = runs[(runs["model"] == runs["model"].iloc[0]) & (runs["split"] == "random")]
    return {
        "runs_per_split": int(one_model.size()["random"]),
        "mean_training_rows": one_model["train_rows"].mean().to_dict(),
        "random_tests_with_copy_share": random_tests["tests_with_copy"].sum() / random_tests["test_rows"].sum(),
        "models": models,
    }


def best_grouped_model(summary: dict) -> str:
    return max(summary["models"], key=lambda model: summary["models"][model]["grouped"]["accuracy_mean"])


def collect_errors(rows: pandas.DataFrame, model: str) -> pandas.DataFrame:
    """Return wrong predictions from the grouped split (seed 0) for a person to read."""
    errors = []
    for train_rows, test_rows in make_folds("grouped", rows["category"], rows["group_id"], seed=0):
        _, predictions = run_fold(rows, train_rows, test_rows, [model])
        test = rows.iloc[test_rows].assign(predicted_category=predictions[model])
        errors.append(test[test["category"] != test["predicted_category"]])
    sample = pandas.concat(errors).sample(ERRORS_TO_READ, random_state=0)
    return pandas.DataFrame(
        {
            "masked_text": sample["text"].str[:ERROR_TEXT_LENGTH],
            "true_category": sample["category"],
            "predicted_category": sample["predicted_category"],
            "reason": "",
        }
    )
