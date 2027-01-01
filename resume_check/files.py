from io import BytesIO
from pathlib import PurePath

import docx
import pypdf


class UnreadableFile(Exception):
    """The message is written for the person who uploaded the file."""


def read_pdf(content: bytes) -> str:
    return "\n".join(page.extract_text() for page in pypdf.PdfReader(BytesIO(content)).pages)


def read_docx(content: bytes) -> str:
    document = docx.Document(BytesIO(content))
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    cells = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
    return "\n".join(paragraphs + cells)


READERS = {".pdf": read_pdf, ".docx": read_docx}


def read_file(name: str, content: bytes) -> str:
    """Return the text of a PDF or DOCX file, or raise UnreadableFile with a friendly message."""
    extension = PurePath(name).suffix.lower()
    if extension not in READERS:
        raise UnreadableFile(f"{name}: please upload a PDF or DOCX file.")
    if not content:
        raise UnreadableFile(f"{name}: this file is empty.")
    try:
        text = READERS[extension](content)
    # The PDF and DOCX libraries raise many different errors for damaged or locked files.
    except Exception as error:
        raise UnreadableFile(f"{name}: this file could not be opened. It may be damaged or locked.") from error
    if not text.strip():
        raise UnreadableFile(f"{name}: no text found. It may be a scanned picture, which this tool cannot read.")
    return text
