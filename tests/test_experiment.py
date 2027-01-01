import random

import pandas
import pytest

from resume_check.experiment import collect_errors, run_dataset, run_fold, summarise
from resume_check.splits import SPLITS

CATEGORIES = ["HR", "Java", "Sales"]


@pytest.fixture(scope="module")
def invented_rows() -> pandas.DataFrame:
    """60 resumes with a random category, each stored 4 times: only copying can predict them."""
    generator = random.Random(0)
    rows = []
    for group in range(60):
        text = " ".join(f"word{generator.randrange(400)}" for _ in range(40))
        category = generator.choice(CATEGORIES)
        rows += [{"category": category, "clean": text, "text": text, "group_id": group}] * 4
    return pandas.DataFrame(rows)


def test_vectorizer_never_sees_test_text():
    texts = ["java code java", "java code", "sales call", "sales call", "secret java", "secret sales"]
    categories = ["Java", "Java", "Sales", "Sales", "Java", "Sales"]
    rows = pandas.DataFrame({"clean": texts, "category": categories})
    vectorizer, _ = run_fold(rows, train_rows=[0, 1, 2, 3], test_rows=[4, 5], model_names=["naive_bayes"])
    assert set(vectorizer.vocabulary_) == {"java", "code", "sales", "call"}


def test_random_split_scores_higher_than_grouped_when_there_are_many_copies(invented_rows):
    summary = summarise(run_dataset(invented_rows, seeds=[0]))
    for model in ("naive_bayes", "knn", "linear_svm"):
        scores = summary["models"][model]
        assert scores["random"]["accuracy_mean"] > scores["grouped"]["accuracy_mean"] + 0.2
        assert scores["random_minus_grouped_accuracy"] == pytest.approx(
            scores["random"]["accuracy_mean"] - scores["grouped"]["accuracy_mean"]
        )


def test_summary_gives_the_difference_for_each_seed(invented_rows):
    scores = summarise(run_dataset(invented_rows, seeds=[0, 1]))["models"]["knn"]
    by_seed = scores["random_minus_grouped_accuracy_by_seed"]
    assert list(by_seed) == ["0", "1"]
    assert sum(by_seed.values()) / 2 == pytest.approx(scores["random_minus_grouped_accuracy"])


def test_summary_adds_up_all_tests_with_and_without_a_copy():
    lines = [
        {"fold": 0, "accuracy": 0.5, "tests_with_copy": 4, "correct_with_copy": 4, "correct_without_copy": 0},
        {"fold": 1, "accuracy": 0.7, "tests_with_copy": 2, "correct_with_copy": 1, "correct_without_copy": 6},
    ]
    same = {"model": "knn", "seed": 0, "macro_f1": 0.5, "train_rows": 32, "test_rows": 8}
    counts = [{"tests_without_copy": 4}, {"tests_without_copy": 6}]
    runs = pandas.DataFrame(
        [{**same, **line, **count, "split": split} for split in SPLITS for line, count in zip(lines, counts)]
    )
    scores = summarise(runs)["models"]["knn"]
    assert scores["random_accuracy_with_copy"] == pytest.approx(5 / 6)
    assert scores["random_accuracy_without_copy"] == pytest.approx(6 / 10)
    assert scores["random"]["accuracy_mean"] == pytest.approx(0.6)
    assert scores["random"]["accuracy_std"] == pytest.approx(0.1 * 2**0.5)


def test_copies_are_predicted_better_than_other_tests(invented_rows):
    some_copies = pandas.concat([invented_rows, invented_rows.iloc[::8].assign(group_id=range(1000, 1030))])
    some_copies["clean"] = some_copies["clean"].where(some_copies["group_id"] < 1000, some_copies["clean"].str[::-1])
    scores = summarise(run_dataset(some_copies, seeds=[0]))["models"]["knn"]
    assert scores["random_accuracy_with_copy"] > scores["random_accuracy_without_copy"] + 0.2


def test_collected_errors_are_wrong_predictions(invented_rows):
    errors = collect_errors(invented_rows, "knn")
    assert len(errors) == 30
    assert (errors["true_category"] != errors["predicted_category"]).all()
    assert (errors["reason"] == "").all()
    assert errors["masked_text"].str.len().max() <= 600


def test_runs_count_tests_with_and_without_a_copy(invented_rows):
    runs = run_dataset(invented_rows, seeds=[0])
    random_runs = runs[(runs["split"] == "random") & (runs["model"] == "knn")]
    assert len(random_runs) == 5
    assert (random_runs["tests_with_copy"] + random_runs["tests_without_copy"] == random_runs["test_rows"]).all()
    assert runs.loc[runs["split"] == "grouped", "tests_with_copy"].eq(0).all()


def test_same_seed_gives_the_same_runs(invented_rows):
    pandas.testing.assert_frame_equal(run_dataset(invented_rows, seeds=[1]), run_dataset(invented_rows, seeds=[1]))
