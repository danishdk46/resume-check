import random

import pandas
import pytest

from resume_check.experiment import run_dataset, run_fold, summarise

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


def test_runs_report_accuracy_with_and_without_a_copy(invented_rows):
    runs = run_dataset(invented_rows, seeds=[0])
    random_runs = runs[(runs["split"] == "random") & (runs["model"] == "knn")]
    assert len(random_runs) == 5
    assert (random_runs["tests_with_copy"] + random_runs["tests_without_copy"] == random_runs["test_rows"]).all()
    assert runs.loc[runs["split"] == "grouped", "tests_with_copy"].eq(0).all()


def test_same_seed_gives_the_same_runs(invented_rows):
    pandas.testing.assert_frame_equal(run_dataset(invented_rows, seeds=[1]), run_dataset(invented_rows, seeds=[1]))
