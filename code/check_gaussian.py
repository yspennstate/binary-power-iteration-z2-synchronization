"""Finite-dimensional checks for the binary Gaussian model. Use single-threaded BLAS."""
import argparse
import csv
import math
import sys
from statistics import NormalDist

import numpy as np


def limits(successes, trials):
    p = successes / trials
    z = NormalDist().inv_cdf(.975)
    divisor = 1 + z*z/trials
    center = (p + z*z/(2*trials))/divisor
    radius = z*math.sqrt(p*(1-p)/trials + z*z/(4*trials**2))/divisor
    return round(center-radius, 4), round(center+radius, 4)


def trials_for_matrix(n, trials, a, rng):
    import scipy.linalg
    from scipy.sparse.linalg import eigsh

    sigma = math.sqrt((n-1)/(2*a*math.log(n)))
    oracle_fixed = hits = planted = cycles = ml_hits = ml_oracle = 0
    counts, steps = [], []
    candidates = None
    if n <= 16:
        masks = np.arange(2**(n-1), dtype=np.uint32)
        candidates = np.ones((len(masks), n))
        candidates[:, 1:] = 1.0 - 2*((masks[:, None] >> np.arange(n-1)) & 1)
    for trial in range(trials):
        upper = np.triu(1 + sigma*rng.normal(size=(n, n)), 1)
        A = upper + upper.T
        h = A.sum(axis=1)
        oracle = np.sign(h)
        counts.append(int(np.sum(h < 0)))
        oracle_fixed += int(np.array_equal(np.sign(A @ oracle), oracle))
        if n <= 16:
            _, v = scipy.linalg.eigh(A, subset_by_index=[n-1, n-1])
            x = np.sign(v[:, 0])
        else:
            _, v = eigsh(A, k=1, which='LA', v0=np.ones(n), tol=1e-10)
            x = np.sign(v[:, 0])
        previous = None
        for t in range(100):
            y = np.sign(A @ x)
            if np.array_equal(y, x):
                steps.append(t)
                break
            if previous is not None and np.array_equal(y, previous):
                cycles += 1
                break
            previous, x = x, y
        else:
            raise RuntimeError("iteration cap exceeded")
        fixed = np.array_equal(np.sign(A @ x), x)
        hits += int(fixed and abs(x @ oracle) == n)
        planted += int(fixed and abs(x.sum()) == n)
        if candidates is not None:
            energies = np.einsum('ij,ij->i', candidates @ A, candidates)
            best = candidates[np.argmax(energies)]
            ml_hits += int(fixed and abs(x @ best) == n)
            ml_oracle += int(abs(oracle @ best) == n)
    return [n, a, trials, oracle_fixed, hits, planted, cycles,
            ml_hits if candidates is not None else '', ml_oracle if candidates is not None else '',
            round(np.mean(counts), 4), max(steps, default=0), *limits(hits, trials)]


def critical_field_count(n, trials, target, rng):
    # Conditional on a single common normal, the exact count is binomial.
    # The scale fixes n*Phi(-u) = target, eliminating slow centering errors.
    from scipy.special import ndtr
    u = -NormalDist().inv_cdf(target/n)
    common = rng.normal(size=trials)
    p = ndtr((-u-common/math.sqrt(n-1))/math.sqrt((n-2)/(n-1)))
    counts = rng.binomial(n, p)
    zeros = int(np.sum(counts == 0))
    return [n, target, trials, round(counts.mean(), 5), zeros/trials,
            *limits(zeros, trials), round(math.exp(-target), 6)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['matrix', 'fields'])
    parser.add_argument('--seed', type=int, default=60361)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    out = csv.writer(sys.stdout, lineterminator='\n')
    if args.mode == 'matrix':
        out.writerow(['n','a','trials','oracle_fixed','ppm_fixed_oracle','ppm_fixed_truth','ppm_2cycles',
                      'ppm_fixed_mle','oracle_mle','mean_oracle_errors','max_steps_to_fixed',
                      'oracle_agree_Wilson_lo','oracle_agree_Wilson_hi'])
        for n, trials in [(12, 800), (16, 160), (192, 300), (768, 120)]:
            for a in [.60, .72, .90, 1.1]:
                out.writerow(trials_for_matrix(n, trials, a, rng))
                sys.stdout.flush()
    else:
        out.writerow(['n','lambda','trials','mean_count','p_zero','wilson_lo','wilson_hi','poisson_p_zero'])
        for n in [32, 512, 8192, 1048576]:
            for target in [.4, 1., 2.]:
                out.writerow(critical_field_count(n, 100000, target, rng))
