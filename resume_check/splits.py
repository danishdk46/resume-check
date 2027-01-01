from collections import Counter
from collections.abc import Sequence

import numpy
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

FOLDS = 5
SEEDS = (0, 1, 2)
MIN_GROUPS = 5
SPLITS = ("random", "grouped", "unique")

Fold = tuple[numpy.ndarray, numpy.ndarray]


def first_rows(groups: Sequence[int]) -> list[int]:
    first_row_by_group = {}
    for row, group in enumerate(groups):
        first_row_by_group.setdefault(group, row)
    return list(first_row_by_group.values())


def rows_to_use(categories: Sequence[str], groups: Sequence[int]) -> tuple[list[int], list[str]]:
    """Return the rows we keep and the categories we leave out because they have too few groups."""
    groups_per_category = Counter(category for category, _ in set(zip(categories, groups)))
    left_out = sorted(category for category, count in groups_per_category.items() if count < MIN_GROUPS)
    return [row for row, category in enumerate(categories) if category not in left_out], left_out


def make_folds(split: str, categories: Sequence[str], groups: Sequence[int], seed: int) -> list[Fold]:
    """Return 5 pairs of (training rows, test rows)."""
    categories, groups = numpy.asarray(categories), numpy.asarray(groups)
    if split == "grouped":
        splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        return list(splitter.split(categories, categories, groups))
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    if split == "random":
        return list(splitter.split(categories, categories))
    if split == "unique":
        rows = numpy.array(first_rows(groups.tolist()))
        return [(rows[train], rows[test]) for train, test in splitter.split(rows, categories[rows])]
    raise ValueError(f"Unknown split: {split}")
