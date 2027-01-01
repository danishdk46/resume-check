import random

from resume_check.duplicates import (
    UnionFind,
    assign_groups,
    brute_force_near_copies,
    check_lsh,
    describe_groups,
    find_all_copies,
    find_near_copies,
    jaccard,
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


def test_candidates_below_the_limit_are_rejected():
    words = invented_resume(1).split()
    half_shared = " ".join(words[:90] + invented_resume(2).split()[:30])
    sets = [shingles(" ".join(words)), shingles(half_shared)]
    similarity = jaccard(sets[0], sets[1])
    assert 0.5 < similarity < 0.8
    assert find_near_copies(sets, limit=0.5) == {(0, 1): similarity}
    assert find_near_copies(sets, limit=0.8) == {}


def test_lsh_agrees_with_brute_force_on_invented_data():
    texts = [invented_resume(seed) for seed in range(20)]
    texts += [change_one_word(text) for text in texts[:5]]
    sets = [shingles(text) for text in texts]
    assert find_near_copies(sets, limit=0.8) == brute_force_near_copies(sets, limit=0.8)
    assert len(brute_force_near_copies(sets, limit=0.8)) == 5


def test_describe_groups_counts_copies_and_label_errors():
    summary = describe_groups(groups=[0, 0, 0, 3, 4, 4], categories=["HR", "HR", "IT", "IT", "IT", "IT"])
    assert summary["rows"] == 6
    assert summary["groups"] == 3
    assert summary["rows_with_a_copy"] == 5
    assert summary["share_of_rows_with_a_copy"] == 5 / 6
    assert summary["largest_group"] == 3
    assert summary["groups_with_different_categories"] == 1
    assert summary["groups_by_size"] == {"1": 1, "2": 1, "3": 1}


def test_check_lsh_counts_the_pairs_it_was_tested_on():
    texts = [invented_resume(seed) for seed in range(20)]
    texts += [change_one_word(text) for text in texts[:5]]
    assert check_lsh(texts) == {"resumes": 25, "near_copy_pairs": 5, "missed_by_lsh": 0}
