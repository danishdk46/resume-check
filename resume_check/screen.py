from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import joblib
import numpy
import pandas
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from resume_check.data import ATLAS, DATA_FOLDER, load
from resume_check.duplicates import assign_groups, find_all_copies
from resume_check.files import UnreadableFile, read_file
from resume_check.models import WORD, make_vectorizer
from resume_check.splits import first_rows
from resume_check.text import clean

PAGE_MODEL_FILE = DATA_FOLDER / "page_model.joblib"
REFERENCE_TEXTS = 2000
WORDS_TO_SHOW = 10
CATEGORIES_TO_SHOW = 3


@dataclass(frozen=True)
class PageModel:
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    reference_texts: list[str]


@dataclass(frozen=True)
class Match:
    similarity: float
    shared_words: list[str]
    missing_words: list[str]


def train_page_model(rows: pandas.DataFrame) -> PageModel:
    unique = rows.iloc[first_rows(rows["group_id"].tolist())]
    vectorizer = make_vectorizer()
    classifier = LogisticRegression(max_iter=1000).fit(vectorizer.fit_transform(unique["clean"]), unique["category"])
    reference = unique["clean"].sample(min(REFERENCE_TEXTS, len(unique)), random_state=0).sort_index()
    return PageModel(vectorizer, classifier, reference.tolist())


def save_page_model(rows: pandas.DataFrame) -> None:
    joblib.dump(train_page_model(rows), PAGE_MODEL_FILE)


def load_page_model() -> PageModel:
    """Load the model that run_all saved, or train it on the first start."""
    if not PAGE_MODEL_FILE.exists():
        rows, _ = load(ATLAS)
        rows["group_id"] = assign_groups(len(rows), find_all_copies(rows["clean"]))
        save_page_model(rows)
    return joblib.load(PAGE_MODEL_FILE)


def strongest_words(words: numpy.ndarray, weights: numpy.ndarray) -> list[str]:
    strongest = numpy.argsort(-weights, kind="stable")[:WORDS_TO_SHOW]
    return [str(words[position]) for position in strongest if weights[position] > 0]


def compare(job: str, resumes: Sequence[str], reference_texts: Sequence[str]) -> list[Match]:
    """Compare each resume with the job. The reference texts only teach TF-IDF which words are common."""
    vectorizer = TfidfVectorizer(sublinear_tf=True, token_pattern=WORD, stop_words="english")
    documents = [clean(text) for text in (job, *resumes)]
    vectorizer.fit([*documents, *reference_texts])
    words = vectorizer.get_feature_names_out()
    job_weights, *resume_weights = vectorizer.transform(documents).toarray()
    return [
        Match(
            similarity=float(job_weights @ weights),
            shared_words=strongest_words(words, job_weights * weights),
            missing_words=strongest_words(words, job_weights * (weights == 0)),
        )
        for weights in resume_weights
    ]


def likely_categories(text: str, page_model: PageModel) -> list[tuple[str, float]]:
    scores = page_model.classifier.predict_proba(page_model.vectorizer.transform([clean(text)]))[0]
    best = numpy.argsort(-scores, kind="stable")[:CATEGORIES_TO_SHOW]
    return [(str(page_model.classifier.classes_[position]), float(scores[position])) for position in best]


def screen_files(
    files: Iterable[tuple[str, bytes]], job: str, page_model: PageModel
) -> tuple[pandas.DataFrame, list[str]]:
    """Return one table line per readable file, and a friendly message for each other file."""
    names, texts, problems = [], [], []
    for name, content in files:
        try:
            texts.append(read_file(name, content))
            names.append(name)
        except UnreadableFile as problem:
            problems.append(str(problem))
    lines = []
    for name, text, match in zip(names, texts, compare(job, texts, page_model.reference_texts)):
        line = {
            "File": name,
            "Similarity to job": round(match.similarity, 3),
            "Matching words": ", ".join(match.shared_words),
            "Missing job words": ", ".join(match.missing_words),
        }
        for rank, (category, score) in enumerate(likely_categories(text, page_model), start=1):
            line[f"Category {rank}"] = category
            line[f"Model score {rank}"] = round(score, 3)
        lines.append(line)
    return pandas.DataFrame(lines), problems
