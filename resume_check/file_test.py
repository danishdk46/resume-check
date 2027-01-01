import tempfile
import time
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import docx
import pandas
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

from resume_check.files import UnreadableFile, read_file
from resume_check.models import make_models, make_vectorizer
from resume_check.splits import make_folds
from resume_check.text import clean

FILES_TO_TEST = 200
# Chosen before any score was known.
MODEL = "linear_svm"


def write_pdf(text: str, path: Path) -> None:
    style = getSampleStyleSheet()["Normal"]
    SimpleDocTemplate(str(path)).build([Paragraph(escape(line), style) for line in text.splitlines()])


def write_docx(text: str, path: Path) -> None:
    document = docx.Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    document.save(path)


WRITERS = {"pdf": write_pdf, "docx": write_docx}


def share_of_words_recovered(original: str, recovered: str) -> float:
    original_words, recovered_words = Counter(original.split()), Counter(recovered.split())
    return (original_words & recovered_words).total() / original_words.total()


def check_format(extension: str, resumes: pandas.DataFrame, predict) -> dict:
    """Write, read and classify every resume in one file format."""
    failed, shares, same_predictions, milliseconds = 0, [], [], []
    with tempfile.TemporaryDirectory() as folder:
        for number, resume in enumerate(resumes.itertuples()):
            path = Path(folder) / f"{number}.{extension}"
            WRITERS[extension](resume.text, path)
            start = time.perf_counter()
            try:
                recovered = clean(read_file(path.name, path.read_bytes()))
            except UnreadableFile:
                failed += 1
                continue
            prediction = predict(recovered)
            milliseconds.append(1000 * (time.perf_counter() - start))
            shares.append(share_of_words_recovered(resume.clean, recovered))
            same_predictions.append(prediction == resume.expected_prediction)
    return {
        "files": len(resumes),
        "failed": failed,
        "share_of_words_recovered": sum(shares) / len(shares),
        "share_with_same_prediction": sum(same_predictions) / len(resumes),
        "mean_milliseconds_per_file": sum(milliseconds) / len(milliseconds),
    }


def run_file_test(rows: pandas.DataFrame) -> dict:
    train_rows, test_rows = make_folds("grouped", rows["category"], rows["group_id"], seed=0)[0]
    train, test = rows.iloc[train_rows], rows.iloc[test_rows]
    vectorizer, model = make_vectorizer(), make_models()[MODEL]
    model.fit(vectorizer.fit_transform(train["clean"]), train["category"])

    def predict(text: str) -> str:
        return model.predict(vectorizer.transform([text]))[0]

    resumes = test.sample(min(FILES_TO_TEST, len(test)), random_state=0)
    resumes = resumes.assign(expected_prediction=[predict(text) for text in resumes["clean"]])
    return {"model": MODEL, **{extension: check_format(extension, resumes, predict) for extension in WRITERS}}
