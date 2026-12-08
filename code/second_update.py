"""Sample the exact first two planted steps using O(n) Gaussian block sums."""
import argparse
import csv
import math
import sys
from statistics import NormalDist

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def intensity(n, u):
    return (2 / math.pi) * n * math.exp(-u*u/2) * math.sqrt(n*ndtr(-u)/(n-1))


def within_block(size, rng):
    if size < 2:
        return np.zeros(size)
    return math.sqrt(size - 2)*rng.standard_normal(size) + rng.standard_normal()


def block_sums(mask, rng):
    """Return full row sums and row sums restricted to mask, for fresh edges."""
    n = len(mask)
    k = int(mask.sum())
    ell = n - k
    inside = within_block(k, rng)
    outside = within_block(ell, rng)
    inside_cross = np.zeros(k)
    outside_cross = np.zeros(ell)
    if k and ell:
        total = math.sqrt(k*ell)*rng.standard_normal()
        inside_cross = rng.standard_normal(k)
        inside_cross = math.sqrt(ell)*(inside_cross - inside_cross.mean()) + total/k
        outside_cross = rng.standard_normal(ell)
        outside_cross = math.sqrt(k)*(outside_cross - outside_cross.mean()) + total/ell
    full = np.empty(n)
    partial = np.empty(n)
    full[mask] = inside + inside_cross
    full[~mask] = outside + outside_cross
    partial[mask] = inside
    partial[~mask] = outside_cross
    return full, partial


def restricted_regression(row_sums, mask):
    indicator = mask.astype(float)
    sizes = int(mask.sum()) - indicator
    return ((sizes-indicator)*row_sums + row_sums[mask].sum()
            - sizes*row_sums.sum()/(len(mask)-1)) / (len(mask)-2)


def draw(n, sigma, rng, dense):
    if dense:
        upper = np.triu(1 + sigma*rng.standard_normal((n, n)), 1)
        matrix = upper + upper.T
        h = matrix.sum(axis=1)
        first = h < 0
        second = (matrix @ (1 - 2*first)) < 0
    else:
        s = math.sqrt(n-2)*rng.standard_normal(n) + rng.standard_normal()
        h = (n-1) + sigma*s
        first = h < 0
        fresh, restricted = block_sums(first, rng)
        noise = restricted + restricted_regression(s-fresh, first)
        t = int(first.sum()) - first.astype(float) + sigma*noise
        second = h - 2*t < 0
    return int(np.count_nonzero(first & ~second)), int(np.count_nonzero(~first & second))


def projection_check(rng):
    maximum = 0.0
    for n in (3, 5, 11, 27):
        edges = list(zip(*np.triu_indices(n, 1)))
        incidence = np.zeros((n, len(edges)))
        for e, (i, j) in enumerate(edges):
            incidence[i, e] = incidence[j, e] = 1
        for k in range(n+1):
            mask = np.arange(n) < k
            restriction = np.zeros_like(incidence)
            for e, (i, j) in enumerate(edges):
                restriction[i, e] = mask[j]
                restriction[j, e] = mask[i]
            s = rng.standard_normal(n)
            reference = restriction @ np.linalg.lstsq(incidence, s, rcond=None)[0]
            maximum = max(maximum, np.max(np.abs(reference - restricted_regression(s, mask))))
            # Reconstruct the covariance of both block-sum outputs via their
            # responses to individual latent normals. This includes k=0,1,2,n.
            class LinearNormals:
                def __init__(self, basis):
                    self.basis = basis
                    self.position = 0

                def standard_normal(self, size=None):
                    width = 1 if size is None else size
                    part = self.basis[self.position:self.position+width]
                    self.position += width
                    return part[0] if size is None else part

            columns = [np.concatenate(block_sums(mask, LinearNormals(b)))
                       for b in np.eye(2*n+4)]
            simulated = np.column_stack(columns)
            actual = np.vstack((incidence, restriction))
            maximum = max(maximum, np.max(np.abs(simulated @ simulated.T - actual @ actual.T)))
    assert maximum < 1e-10
    print(f'Largest absolute error over all regression and covariance checks: {maximum:.4g}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['check', 'dense', 'block'])
    parser.add_argument('--sizes', type=int, nargs='+', default=[128])
    parser.add_argument('--trials', type=int, default=1000)
    parser.add_argument('--target', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=606080)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.mode == 'check':
        projection_check(rng)
        return
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['method', 'n', 'trials', 'target', 'u', 'mean', 'mean_se',
                     'to_positive', 'to_negative', 'zero_count', 'p_zero',
                     'wilson_low', 'wilson_high'])
    for n in args.sizes:
        u = brentq(lambda x: intensity(n, x) - args.target, 0, 20)
        sigma = math.sqrt(n-1)/u
        counts = np.array([draw(n, sigma, rng, args.mode == 'dense')
                           for _ in range(args.trials)])
        totals = counts.sum(axis=1)
        zeros = int(np.sum(totals == 0))
        p0 = zeros/args.trials
        z = NormalDist().inv_cdf(.975)
        c = z*z/args.trials
        center = (p0+c/2)/(1+c)
        radius = z*math.sqrt((p0*(1-p0)+c/4)/args.trials)/(1+c)
        writer.writerow([args.mode, n, args.trials, args.target, u, totals.mean(),
                         totals.std(ddof=1)/math.sqrt(args.trials), *counts.mean(axis=0),
                         zeros, p0, center-radius, center+radius])
        sys.stdout.flush()


if __name__ == '__main__':
    main()
