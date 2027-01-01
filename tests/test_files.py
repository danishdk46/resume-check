from io import BytesIO

import docx
import pandas
import pytest
from reportlab.pdfgen.canvas import Canvas

from resume_check.file_test import run_file_test, share_of_words_recovered, write_docx, write_pdf
from resume_check.files import UnreadableFile, read_file
from resume_check.text import clean

INVENTED_RESUME = "Ana Lee\nC++ & C# engineer <Berlin>\n" + "Built SQL reports for a small shop. " * 120


def empty_pdf() -> bytes:
    buffer = BytesIO()
    canvas = Canvas(buffer)
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


@pytest.mark.parametrize(("name", "write"), [("ana.pdf", write_pdf), ("ana.docx", write_docx)])
def test_written_files_are_read_back_with_the_same_words(tmp_path, name, write):
    write(INVENTED_RESUME, tmp_path / name)
    text = read_file(name, (tmp_path / name).read_bytes())
    assert clean(text).split() == clean(INVENTED_RESUME).split()


def test_docx_tables_are_read():
    document = docx.Document()
    document.add_table(rows=1, cols=2).rows[0].cells[1].text = "Java developer"
    buffer = BytesIO()
    document.save(buffer)
    assert "Java developer" in read_file("table.DOCX", buffer.getvalue())


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("scan.pdf", empty_pdf(), "no text"),
        ("empty.pdf", b"", "is empty"),
        ("notes.txt", b"hello", "PDF or DOCX"),
        ("broken.pdf", b"this is not a pdf", "could not be opened"),
        ("broken.docx", b"this is not a docx", "could not be opened"),
    ],
)
def test_bad_files_give_a_friendly_message(name, content, message):
    with pytest.raises(UnreadableFile, match=message):
        read_file(name, content)


def test_file_test_reports_both_formats():
    texts = [f"java code sql query{number}" for number in range(20)]
    texts += [f"hiring payroll staff{number}" for number in range(20)]
    rows = pandas.DataFrame({"text": texts, "clean": texts, "category": ["Java"] * 20 + ["HR"] * 20})
    result = run_file_test(rows.assign(group_id=range(40)))
    for extension in ("pdf", "docx"):
        assert result[extension]["files"] == 8
        assert result[extension]["failed"] == 0
        assert result[extension]["share_of_words_recovered"] == 1
        assert result[extension]["share_with_same_prediction"] == 1


def test_share_of_words_recovered_counts_repeated_words():
    assert share_of_words_recovered("java java sql c++", "java sql") == 0.5
