from collections import defaultdict
from collections.abc import Iterable
from itertools import combinations


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            ))
        prev = cur
    return prev[-1]


def deletions(word: str, max_del: int = 2) -> set[str]:
    result = {word}
    frontier = {word}
    for _ in range(max_del):
        frontier = {w[:i] + w[i+1:] for w in frontier for i in range(len(w))}
        result |= frontier
    return result


def nearby_words(words: Iterable[str], *, max_distance: int = 2) -> list[tuple[str, str, int]]:
    index = defaultdict(list)
    for word in sorted(set(words)):
        for key in deletions(word, max_distance):
            index[key].append(word)

    candidates = {pair for bucket in index.values() for pair in combinations(bucket, 2)}
    pairs = []
    for a, b in candidates:
        distance = levenshtein(a, b)
        if distance <= max_distance:
            pairs.append((a, b, distance))
    return sorted(pairs)
