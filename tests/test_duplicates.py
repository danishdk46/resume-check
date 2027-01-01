import random

from resume_check.duplicates import (
    UnionFind,
    assign_groups,
    check_lsh,
    describe_groups,
    find_all_copies,
    jaccard,
    score_pairs,
    shingles,
)


def invented_resume(seed: int, length: int = 120) -> str:
    generator = random.Random(seed)
    return " ".join(f"word{generator.randrange(5000)}" for _ in range(length))


def group_ids(texts: list[str]) -> list[int]:
    return assign_groups(len(texts), find_all_copies(texts))


def change_one_word(text: str) -> str:
    words = text.split()
    words[len(words) // 2] = "changed"
    return " ".join(words)


def test_shingles_are_groups_of_five_neighbouring_words():
    assert shingles("a b c d e f") == {"a b c d e", "b c d e f"}


def test_jaccard_is_shared_part_of_the_union():
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5


def test_union_find_joins_a_chain_into_one_group():
    union_find = UnionFind(4)
    union_find.join(0, 1)
    union_find.join(1, 2)
    assert union_find.find(0) == union_find.find(1) == union_find.find(2)
    assert union_find.find(3) != union_find.find(0)


def test_union_find_joins_two_groups_through_a_shared_item():
    union_find = UnionFind(3)
    union_find.join(0, 2)
    union_find.join(1, 2)
    assert union_find.find(0) == union_find.find(1)


def test_copies_with_one_changed_word_share_a_group():
    original = invented_resume(1)
    groups = group_ids([original, invented_resume(2), change_one_word(original)])
    assert groups[0] == groups[2]
    assert groups[0] != groups[1]


def test_exact_copies_share_a_group():
    groups = group_ids([invented_resume(1), invented_resume(2), invented_resume(1)])
    assert groups[0] == groups[2] != groups[1]


def test_pairs_below_the_limit_are_rejected():
    sets = [{1, 2, 3, 4}, {1, 2, 3, 5}, {1, 2, 3, 4, 6}]
    assert score_pairs(sets, [(0, 1), (0, 2), (1, 2)], limit=0.8) == {(0, 2): 0.8}


def texts_with_five_near_copies() -> list[str]:
    texts = [invented_resume(seed) for seed in range(20)]
    return texts + [change_one_word(text) for text in texts[:5]]


def test_all_near_copies_are_found():
    copies = find_all_copies(texts_with_five_near_copies())
    assert set(copies) == {(row, row + 20) for row in range(5)}


def test_describe_groups_counts_copies_and_label_errors():
    summary = describe_groups(groups=[0, 0, 0, 3, 4, 4], categories=["HR", "HR", "IT", "IT", "IT", "IT"])
    assert summary["rows"] == 6
    assert summary["groups"] == 3
    assert summary["groups_with_copies"] == 2
    assert summary["rows_with_a_copy"] == 5
    assert summary["share_of_rows_with_a_copy"] == 5 / 6
    assert summary["largest_group"] == 3
    assert summary["groups_with_different_categories"] == 1
    assert summary["groups_by_size"] == {"1": 1, "2": 1, "3": 1}


def test_check_lsh_counts_found_and_missed_pairs():
    texts = texts_with_five_near_copies()
    copies = find_all_copies(texts)
    assert check_lsh(texts, copies)["limits"]["0.8"] == {"near_copy_pairs": 5, "missed_by_lsh": 0}
    del copies[0, 20]
    assert check_lsh(texts, copies)["limits"]["0.8"] == {"near_copy_pairs": 5, "missed_by_lsh": 1}
