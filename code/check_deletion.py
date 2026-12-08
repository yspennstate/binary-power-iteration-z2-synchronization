"""Independent integer-arithmetic check of the deterministic deletion implication."""
from itertools import product
from random import Random

rng = Random(6036102)
n = 9
states = list(product((-1, 1), repeat=n))
tested = stable = actual_deletions = contraction_checks = 0
for trial in range(90):
    A = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            A[i][j] = A[j][i] = rng.randrange(-5, 13)
    M = max(abs(w) for row in A for w in row)
    diag = [rng.randint(-M, M) for _ in range(n)]

    def fields(x, omit=None):
        return [sum(w * v for j, (w, v) in enumerate(zip(row, x)) if j != omit) for row in A]

    def signs(h):
        return tuple(1 if v >= 0 else -1 for v in h)

    def dist(x, y):
        return sum(a != b for a, b in zip(x, y))

    # Precompute the whole one-step directed graph independently of each reference.
    observed = []
    for x in states:
        h = fields(x)
        observed.append((x, signs([v + k*s for v, k, s in zip(h, diag, x)])))
    reference = (1,) * n
    deleted = [reference for _ in range(n)]
    past_stable = True
    for _ in range(5):
        h = fields(reference)
        next_reference = signs(h)
        tested += 1
        if past_stable:
            stable += 1
            for i in range(n):
                assert all(j == i or deleted[i][j] == reference[j] for j in range(n))
                assert fields(deleted[i], i)[i] == h[i]
                actual_deletions += 1
        for x, observed_next in observed:
            d = dist(x, reference)
            count = sum(abs(v) <= (2*d+1)*M for v in h)
            assert dist(observed_next, next_reference) <= count
            contraction_checks += 1
        past_stable = past_stable and min(map(abs,h)) > M
        deleted = [signs(fields(x, i)) for i, x in enumerate(deleted)]
        reference = next_reference
print('seed', 6036102)
print('reference_steps', tested)
print('steps_with_stable_history', stable)
print('verified_deleted_fields', actual_deletions)
print('all_state_perturbation_checks', contraction_checks)
