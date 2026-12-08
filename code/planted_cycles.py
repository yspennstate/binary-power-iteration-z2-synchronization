"""Two-cycles of the hollow sign iteration (D = 0) at n = 2000.

For each sampled matrix A = 11^T - I + sigma W (planted signs gauged to all ones), with
sigma^2 = (n-1)/(2 a log n), the script runs

  * the planted orbit y_0 = 1, y_{t+1} = sgn(A y_t) (ties sent to +1), and
  * the orbit of the rounded leading eigenvector of A,

for at most `cap` updates, and records for each orbit whether it ends at a fixed point
('fixed'), in a two-cycle ('cycle') or reaches the cap ('cap'). By the Lyapunov function
x_{t+1}^T A x_t, every orbit of the hollow iteration ends in a fixed point or a two-cycle.
For a two-cycle it records the two Hamming distances r(y) = d(y, 1) along the cycle and
whether the spectral orbit ends in the same cycle. It also records H1 = #{i: (A1)_i < 0},
min_i |(A1)_i| and M = max_{i != j} |A_ij|.

Usage: python3 planted_cycles.py --n 2000 --a 0.55 0.75 1.0 --matrices 60 --seed 20261210 \
           > ../data/planted_cycles_n2000.csv
Single matrices are regenerated from (seed, a-index, matrix-index) via numpy SeedSequence.
"""
import argparse
import csv
import math
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from scipy.linalg import eigh


def sgn(v):
    return np.where(v >= 0, 1.0, -1.0)


def orbit(A, x, cap):
    """Return (status, steps, last two states)."""
    prev = None
    for t in range(cap):
        y = sgn(A @ x)
        if np.array_equal(y, x):
            return "fixed", t, (x, x)
        if prev is not None and np.array_equal(y, prev):
            return "cycle", t, (x, y)
        prev, x = x, y
    return "cap", cap, (prev, x)


def one_matrix(n, a, rng, cap):
    sigma = math.sqrt((n - 1) / (2 * a * math.log(n)))
    G = rng.standard_normal((n, n))
    W = np.triu(G, 1)
    W = W + W.T
    A = np.ones((n, n)) - np.eye(n) + sigma * W
    h = A.sum(axis=1)
    off = np.abs(A[~np.eye(n, dtype=bool)])
    st, steps, (x1, x2) = orbit(A, np.ones(n), cap)
    _, v = eigh(A, subset_by_index=[n - 1, n - 1])
    sst, ssteps, (s1, s2) = orbit(A, sgn(v[:, 0]), cap)
    same = ""
    if st == "cycle" and sst == "cycle":
        pair = {tuple(x1), tuple(x2)}
        same = int({tuple(s1), tuple(s2)} == pair or {tuple(-s1), tuple(-s2)} == pair)
    r = lambda x: int(np.sum(x < 0))
    return dict(n=n, a=a, sigma=sigma, H1=int(np.sum(h < 0)), min_abs_h=float(np.abs(h).min()),
                M=float(off.max()), planted_status=st, planted_steps=steps,
                planted_r=f"{r(x1)}/{r(x2)}", spectral_status=sst, spectral_steps=ssteps,
                spectral_same_cycle=same)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--a", type=float, nargs="+", default=[0.55, 0.75, 1.0])
    ap.add_argument("--matrices", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--cap", type=int, default=60)
    args = ap.parse_args()
    fields = ["n", "a", "matrix", "sigma", "H1", "min_abs_h", "M", "planted_status",
              "planted_steps", "planted_r", "spectral_status", "spectral_steps",
              "spectral_same_cycle"]
    w = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for ia, a in enumerate(args.a):
        for m in range(args.matrices):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, ia, m]))
            row = one_matrix(args.n, a, rng, args.cap)
            row["matrix"] = m
            w.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
