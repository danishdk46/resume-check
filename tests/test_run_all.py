import pandas

from resume_check.run_all import save_errors


def test_reasons_written_by_a_person_are_never_overwritten(tmp_path):
    path = tmp_path / "errors.csv"
    errors = pandas.DataFrame({"masked_text": ["text"], "reason": [""]})
    save_errors(errors, path)
    path.write_text("masked_text,reason\ntext,two jobs in one resume\n", encoding="utf-8")
    save_errors(errors, path)
    assert "two jobs in one resume" in path.read_text(encoding="utf-8")
