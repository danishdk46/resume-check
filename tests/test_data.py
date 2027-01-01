import pandas

from resume_check.data import prepare


def test_prepare_drops_short_and_missing_texts_and_masks_the_rest():
    long_text = "Mail ana@example.org " + "word " * 30
    raw = pandas.DataFrame({"category": ["HR", "HR", "IT"], "text": [long_text, None, "too short"]})
    rows = prepare(raw)
    assert rows["category"].tolist() == ["HR"]
    assert "@" not in rows["text"][0]
    assert rows["clean"][0].startswith("mail word")
