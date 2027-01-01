from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import combinations
from random import Random

from datasketch import MinHash, MinHashLSH

SHINGLE_WORDS = 5
PERMUTATIONS = 128
COPY_LIMIT = 0.8
# Lower than every limit we test, so LSH misses little. The exact Jaccard check removes the extra candidates.
CANDIDATE_LIMIT = 0.5
OTHER_LIMITS = (0.7, 0.9)
CHECK_SAMPLE = 500

Pair = tuple[int, int]


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parents = list(range(size))

    def find(self, item: int) -> int:
        while self.parents[item] != item:
            self.parents[item] = self.parents[self.parents[item]]
            item = self.parents[item]
        return item

    def join(self, first: int, second: int) -> None:
        first_root, second_root = self.find(first), self.find(second)
        self.parents[max(first_root, second_root)] = min(first_root, second_root)


def shingles(text: str) -> set[str]:
    words = text.split()
    return {" ".join(words[start : start + SHINGLE_WORDS]) for start in range(len(words) - SHINGLE_WORDS + 1)}


def jaccard(first: set, second: set) -> float:
    shared = len(first & second)
    return shared / (len(first) + len(second) - shared)


def find_candidates(shingle_sets: Sequence[set[str]]) -> set[Pair]:
    index = MinHashLSH(threshold=CANDIDATE_LIMIT, num_perm=PERMUTATIONS)
    candidates = set()
    for position, shingle_set in enumerate(shingle_sets):
        signature = MinHash(num_perm=PERMUTATIONS)
        signature.update_batch([shingle.encode() for shingle in shingle_set])
        candidates.update((earlier, position) for earlier in index.query(signature))
        index.insert(position, signature)
    return candidates


def score_pairs(shingle_sets: Sequence[set[str]], pairs: Iterable[Pair], limit: float) -> dict[Pair, float]:
    scores = {(first, second): jaccard(shingle_sets[first], shingle_sets[second]) for first, second in pairs}
    return {pair: score for pair, score in scores.items() if score >= limit}


def find_near_copies(shingle_sets: Sequence[set[str]], limit: float) -> dict[Pair, float]:
    return score_pairs(shingle_sets, find_candidates(shingle_sets), limit)


def brute_force_near_copies(shingle_sets: Sequence[set[str]], limit: float) -> dict[Pair, float]:
    return score_pairs(shingle_sets, combinations(range(len(shingle_sets)), 2), limit)


def find_all_copies(texts: Sequence[str]) -> dict[Pair, float]:
    """Return pairs of rows with their Jaccard similarity. Exact copies get 1.0 and are found without LSH."""
    first_row_by_text = {}
    copies = {}
    for row, text in enumerate(texts):
        first_row = first_row_by_text.setdefault(text, row)
        if first_row != row:
            copies[first_row, row] = 1.0
    first_rows = list(first_row_by_text.values())
    near_copies = find_near_copies([shingles(text) for text in first_row_by_text], CANDIDATE_LIMIT)
    for (first, second), score in near_copies.items():
        copies[first_rows[first], first_rows[second]] = score
    return copies


def assign_groups(row_count: int, copies: dict[Pair, float], limit: float = COPY_LIMIT) -> list[int]:
    """Give every row a group_id: the position of the first row in its group of copies."""
    union_find = UnionFind(row_count)
    for (first, second), score in copies.items():
        if score >= limit:
            union_find.join(first, second)
    return [union_find.find(row) for row in range(row_count)]


def describe_groups(groups: Sequence[int], categories: Sequence[str]) -> dict:
    sizes = Counter(groups)
    categories_by_group = defaultdict(set)
    for group, category in zip(groups, categories):
        categories_by_group[group].add(category)
    rows_with_a_copy = sum(size for size in sizes.values() if size > 1)
    return {
        "rows": len(groups),
        "groups": len(sizes),
        "rows_with_a_copy": rows_with_a_copy,
        "share_of_rows_with_a_copy": rows_with_a_copy / len(groups),
        "largest_group": max(sizes.values()),
        "groups_with_different_categories": sum(len(names) > 1 for names in categories_by_group.values()),
        "groups_by_size": {str(size): count for size, count in sorted(Counter(sizes.values()).items())},
    }


def check_lsh(texts: Sequence[str], limit: float = COPY_LIMIT) -> dict:
    """Compare LSH with brute force on a random sample of different texts."""
    different_texts = sorted(set(texts))
    sample = Random(0).sample(different_texts, min(CHECK_SAMPLE, len(different_texts)))
    shingle_sets = [shingles(text) for text in sample]
    expected = brute_force_near_copies(shingle_sets, limit)
    found = find_near_copies(shingle_sets, limit)
    return {
        "resumes": len(sample),
        "near_copy_pairs": len(expected),
        "missed_by_lsh": len(expected.keys() - found.keys()),
    }


def describe_duplicates(texts: Sequence[str], categories: Sequence[str], copies: dict[Pair, float]) -> dict:
    return {
        "limits": {
            str(limit): describe_groups(assign_groups(len(texts), copies, limit), categories)
            for limit in sorted((COPY_LIMIT, *OTHER_LIMITS))
        },
        "lsh_check": check_lsh(texts),
    }
