import re

import pytest

from resume_check.report import (
    EXPLAIN,
    README,
    count_groups_in_bins,
    document_blocks,
    fill_markers,
    points,
    read_results,
)

CHANCE_THAT_LSH_FINDS_A_COPY = "99.995%"
NUMBERS_REPORTED_BY_OTHERS = {"81.3%", "79.2%", "91.2%"}


def test_fill_markers_replaces_only_the_text_between_markers():
    text = "before <!-- table:start -->old<!-- table:end --> after"
    assert fill_markers(text, {"table": "new"}) == "before <!-- table:start -->\nnew\n<!-- table:end --> after"


def test_fill_markers_needs_the_markers():
    with pytest.raises(ValueError, match="table"):
        fill_markers("no markers", {"table": "new"})


def test_points_never_shows_a_negative_zero():
    assert [points(-0.00001), points(0.0), points(0.0164), points(-0.02)] == ["0.0", "0.0", "+1.6", "-2.0"]


def test_every_group_is_counted_in_one_bin():
    assert count_groups_in_bins({"1": 7, "2": 3, "5": 2, "9": 1, "10": 1, "40": 1}) == [7, 3, 0, 0, 3, 2]


@pytest.mark.parametrize("document", [README, EXPLAIN])
def test_document_numbers_match_the_results_files(document):
    text = document.read_text(encoding="utf-8")
    assert fill_markers(text, document_blocks(read_results())[document]) == text


def test_readme_has_no_result_typed_by_hand():
    text = README.read_text(encoding="utf-8")
    written_by_hand = re.sub(r"<!-- (\w+):start -->.*?<!-- \1:end -->", "", text, flags=re.DOTALL)
    assert set(re.findall(r"\d+(?:\.\d+)?%", written_by_hand)) <= NUMBERS_REPORTED_BY_OTHERS


def test_explain_answers_have_no_result_typed_by_hand():
    answers = EXPLAIN.read_text(encoding="utf-8").split("## Part 3")[1].split("<!-- numbers:end -->")[1]
    assert set(re.findall(r"\d+(?:\.\d+)?%", answers)) <= {CHANCE_THAT_LSH_FINDS_A_COPY}
