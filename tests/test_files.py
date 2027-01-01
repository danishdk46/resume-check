from io import BytesIO

import docx
import pytest
from reportlab.pdfgen.canvas import Canvas

from resume_check.file_test import share_of_words_recovered, write_docx, write_pdf
from resume_check.files import UnreadableFile, read_file
from resume_check.text import clean

INVENTED_RESUME = "Ana Lee\nData engineer with C++ & C# skills <Berlin>\n" + "Built SQL reports for a small shop. " * 120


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


def test_share_of_words_recovered_counts_repeated_words():
    assert share_of_words_recovered("java java sql c++", "java sql") == 0.5
