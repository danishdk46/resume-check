from resume_check.splits import SEEDS, first_rows, make_folds, rows_to_use

CATEGORIES = [["HR", "Java", "Sales"][number % 3] for number in range(40) for _ in range(1 + number % 4)]
GROUPS = [number for number in range(40) for _ in range(1 + number % 4)]


def test_no_group_is_on_both_sides_of_a_grouped_split():
    for seed in SEEDS:
        folds = make_folds("grouped", CATEGORIES, GROUPS, seed)
        assert len(folds) == 5
        for train_rows, test_rows in folds:
            assert not {GROUPS[row] for row in train_rows} & {GROUPS[row] for row in test_rows}


def test_random_split_puts_copies_on_both_sides():
    train_rows, test_rows = make_folds("random", CATEGORIES, GROUPS, seed=0)[0]
    assert {GROUPS[row] for row in train_rows} & {GROUPS[row] for row in test_rows}


def test_unique_split_uses_one_row_per_group():
    for train_rows, test_rows in make_folds("unique", CATEGORIES, GROUPS, seed=0):
        used_groups = [GROUPS[row] for row in [*train_rows, *test_rows]]
        assert sorted(used_groups) == list(range(40))


def test_random_and_grouped_test_every_row_once():
    for split in ("random", "grouped"):
        tested = [row for _, test_rows in make_folds(split, CATEGORIES, GROUPS, seed=1) for row in test_rows]
        assert sorted(tested) == list(range(len(GROUPS)))


def test_first_rows_keeps_the_first_row_of_each_group():
    assert first_rows([7, 7, 2, 7, 2, 5]) == [0, 2, 5]


def test_categories_with_few_groups_are_left_out():
    categories = ["HR"] * 6 + ["Arts"] * 6
    groups = [0, 1, 2, 3, 4, 5] + [6, 6, 6, 7, 8, 9]
    rows, left_out = rows_to_use(categories, groups)
    assert rows == [0, 1, 2, 3, 4, 5]
    assert left_out == ["Arts"]
