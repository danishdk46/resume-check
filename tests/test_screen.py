import pandas
import pytest

from resume_check.file_test import write_docx
from resume_check.screen import compare, screen_files, train_page_model

JOB = "We need a Java developer with SQL, C++ and Kubernetes. Java is important."
JAVA_RESUME = "Java developer. I use Java and SQL every day."
HR_RESUME = "HR officer. Hiring, payroll and training."


@pytest.fixture(scope="module")
def page_model():
    texts = ["java developer sql code"] * 5 + ["hr payroll hiring training"] * 5 + ["sales customer market shop"] * 5
    rows = pandas.DataFrame({"clean": texts, "category": ["Java"] * 5 + ["HR"] * 5 + ["Sales"] * 5})
    return train_page_model(rows.assign(group_id=range(15)))


def test_compare_shows_shared_and_missing_job_words():
    java, hr = compare(JOB, [JAVA_RESUME, HR_RESUME], reference_texts=["sql report", "payroll report"])
    assert java.similarity > hr.similarity
    assert java.shared_words[0] == "java"
    assert set(java.shared_words) == {"java", "developer", "sql"}
    assert {"c++", "kubernetes"} <= set(java.missing_words)
    assert not set(java.shared_words) & set(java.missing_words)
    assert "and" not in java.missing_words


def test_compare_shows_at_most_ten_words():
    job = " ".join(f"skill{number}" for number in range(30))
    match = compare(job, ["skill1 skill2"], reference_texts=[])[0]
    assert len(match.missing_words) == 10


def test_page_model_uses_one_row_per_group():
    rows = pandas.DataFrame(
        {
            "clean": ["java code", "java code", "hr office", "java hr"],
            "category": ["Java", "Java", "HR", "HR"],
            "group_id": [0, 0, 2, 3],
        }
    )
    assert train_page_model(rows).reference_texts == ["java code", "hr office", "java hr"]


def test_screen_files_returns_a_table_and_friendly_problems(page_model, tmp_path):
    write_docx(JAVA_RESUME, tmp_path / "java.docx")
    files = [("java.docx", (tmp_path / "java.docx").read_bytes()), ("empty.pdf", b"")]
    table, problems = screen_files(files, JOB, page_model)
    assert table["File"].tolist() == ["java.docx"]
    assert table["Category 1"][0] == "Java"
    assert table["Model score 1"][0] > table["Model score 2"][0]
    assert problems == ["empty.pdf: this file is empty."]


def test_two_files_with_the_same_name_are_both_shown(page_model, tmp_path):
    write_docx(JAVA_RESUME, tmp_path / "cv.docx")
    content = (tmp_path / "cv.docx").read_bytes()
    table, _ = screen_files([("cv.docx", content), ("cv.docx", content)], JOB, page_model)
    assert len(table) == 2
