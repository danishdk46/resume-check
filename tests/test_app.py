import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def page() -> AppTest:
    return AppTest.from_file("../app.py", default_timeout=30).run()


def test_page_shows_the_demo_warning(page):
    assert page.warning[0].value == "This is a demo. Do not use it to decide who gets a job."


def test_page_asks_for_a_resume(page):
    page.button[0].click().run()
    assert page.error[0].value == "Please upload at least one resume."


def test_page_asks_for_a_job_description(page):
    page.file_uploader[0].upload("cv.pdf", b"content", "application/pdf").run()
    page.button[0].click().run()
    assert page.error[0].value == "Please paste a job description."


def test_page_refuses_more_than_twenty_files(page):
    page.file_uploader[0].set_value([(f"{number}.pdf", b"content", "application/pdf") for number in range(21)]).run()
    page.button[0].click().run()
    assert "at most 20 files" in page.error[0].value
