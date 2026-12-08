"""Finite-n illustration of Theorems 1.1-1.4, with optimality certificates.

For each sampled matrix A = 11^T - I + sigma W (hollow, planted signs gauged to all ones;
by the sign symmetry of the Gaussian law this loses no generality), with
sigma^2 = (n-1)/(2 a log n), the script

  * runs the truth-started orbit y_0 = 1, y_{t+1} = sign(A y_t) to its fixed point y*;
  * records H1 = #{i: (A1)_i < 0}, D = d(y_1, y_2), H = d(y*, 1);
  * runs the sign iteration with A + D_k from the rounded top eigenvector of A + D_k, for
    D_k = 0, I, and a Gaussian Wigner diagonal with variance 2 sigma^2;
  * runs the hollow iteration from 5 uniformly random starts with overlap exactly
    eta*n, eta = 0.1, and from one "adversarial" start that flips the (1-eta)n/2
    coordinates with the smallest row sums;
  * checks the dual certificate Q = diag(y* o A y*) - A: if the smallest eigenvalue of Q
    on the orthogonal complement of y* is positive then y* is the unique maximizer of
    x^T A x over {-1,1}^n up to sign (for x != +-y*, x^T Q x > 0, i.e. y*^T A y* > x^T A x);
  * the column `outcomes` lists, for the 3 spectral starts (D = 0, I, Wigner) and then the
    6 warm starts, one letter each: y = reached +-y*, c = two-cycle, i = other fixed point of
    smaller objective, B = other fixed point of larger objective, x = iteration cap;
  * min_stab = min_i y*_i (A y*)_i and min_stab_wigner = min_i [y*_i (A y*)_i + D_ii] for the
    Wigner diagonal; y* is a fixed point of the iteration with A + D iff the latter is positive;
  * if the certificate fails, checks that y* is optimal against all one- and two-coordinate
    flips, and records whether any start ended at a fixed point with a larger objective.

Usage: python3 warm_starts.py --n 2000 --a 0.55 0.6 0.75 0.9 1.2 --matrices 6 --seed 20261208 \
           --out ../data/warm_n2000.csv --npz ../data/warm_n2000_ystar.npz
       python3 warm_starts.py --n 3000 --a 0.55 --matrices 8 --seed 20261209 \
           --out ../data/warm_n3000_a055.csv --npz ../data/warm_n3000_a055_ystar.npz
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
from scipy.special import ndtr


def sgn(v):
    # ties (probability zero for the hollow update) are sent to +1
    return np.where(v >= 0, 1.0, -1.0)


def iterate(M, x, cap=300):
    """Return (final state, steps, status) with status 'fixed' or 'cycle' or 'cap'."""
    prev = None
    for t in range(cap):
        y = sgn(M @ x)
        if np.array_equal(y, x):
            return x, t, "fixed"
        if prev is not None and np.array_equal(y, prev):
            return x, t, "cycle"
        prev, x = x, y
    return x, cap, "cap"


def top_vector(M):
    n = M.shape[0]
    _, v = eigh(M, subset_by_index=[n - 1, n - 1])
    v = v[:, 0]
    return v


def certificate(A, y):
    n = len(y)
    Q = np.diag(y * (A @ y)) - A
    shift = 10.0 * n * (np.abs(A).max() + 1)
    lam = eigh(Q + shift * np.outer(y, y) / n, eigvals_only=True, subset_by_index=[0, 0])[0]
    return float(lam)


def two_flip_ok(A, y):
    g = y * (A @ y)  # single-flip change is -4 g_i
    if np.any(g <= 0):
        return False
    # flipping i and j changes the objective by -4 g_i - 4 g_j + 8 y_i y_j A_ij
    Y = np.outer(y, y) * A
    delta = -4 * g[:, None] - 4 * g[None, :] + 8 * Y
    np.fill_diagonal(delta, -1.0)
    return bool(delta.max() < 0)


def outcome(ok, status, x, A, f_star):
    """'y' = reached +-y*; 'c' = two-cycle; 'i' = other fixed point with smaller objective;
    'B' = other fixed point with LARGER objective (y* not the MLE); 'x' = iteration cap."""
    if ok:
        return "y"
    if status == "cycle":
        return "c"
    if status == "fixed":
        return "B" if float(x @ A @ x) > f_star + 1e-9 else "i"
    return "x"


def one_matrix(n, a, rng, eta=0.1, n_random=5):
    sigma = math.sqrt((n - 1) / (2 * a * math.log(n)))
    G = rng.standard_normal((n, n))
    W = np.triu(G, 1)
    W = W + W.T
    A = np.ones((n, n)) - np.eye(n) + sigma * W
    ones = np.ones(n)
    h = A @ ones
    y1 = sgn(h)
    y2 = sgn(A @ y1)
    ystar, tsteps, status = iterate(A, ones)
    if status != "fixed":
        ystar = None
    H1 = int(np.sum(h < 0))
    D = int(np.sum(y1 != y2))
    u = math.sqrt(n - 1) / sigma
    p = float(ndtr(-u))
    lam = 2 * math.sqrt(2 / math.pi) * n * math.exp(-u * u / 2) / math.sqrt(2 * math.pi) * math.sqrt(n * p / (n - 1))
    row = dict(n=n, a=a, sigma=sigma, H1=H1, D=D, np=n * p, lambda_n=lam,
               truth_status=status, truth_steps=tsteps)
    if ystar is None:
        row.update(H="", cert_min_eig="", cert="", two_flip="", spectral_ok="", warm_ok="",
                   max_steps="", better_found="", outcomes="", min_stab="", min_stab_wigner="")
        return row, None
    f_star = float(ystar @ A @ ystar)
    row["H"] = int(np.sum(ystar < 0))
    lam_min = certificate(A, ystar)
    row["cert_min_eig"] = lam_min
    row["cert"] = int(lam_min > 1e-6 * n)
    row["two_flip"] = int(two_flip_ok(A, ystar)) if not row["cert"] else 1
    diagonals = [np.zeros(n), np.ones(n), sigma * math.sqrt(2) * rng.standard_normal(n)]
    stab = ystar * (A @ ystar)
    # y* is a fixed point of T_D iff stab_i + D_ii > 0 for all i
    row["min_stab"] = float(stab.min())
    row["min_stab_wigner"] = float((stab + diagonals[2]).min())
    spectral_ok, steps, better, labels = 0, [], 0, []
    for dvec in diagonals:
        M = A + np.diag(dvec)
        x0 = sgn(top_vector(M))
        x, t, st = iterate(M, x0)
        steps.append(t)
        ok = st == "fixed" and abs(float(x @ ystar)) == n
        spectral_ok += int(ok)
        if st == "fixed" and not ok and float(x @ A @ x) > f_star + 1e-9:
            better += 1
        labels.append(outcome(ok, st, x, A, f_star))
    warm_ok = 0
    k = int(round((1 - eta) * n / 2))
    starts = []
    for _ in range(n_random):
        x0 = np.ones(n)
        x0[rng.choice(n, size=k, replace=False)] = -1
        starts.append(x0 * rng.choice([-1.0, 1.0]))
    x0 = np.ones(n)
    x0[np.argsort(h)[:k]] = -1
    starts.append(x0)
    for x0 in starts:
        x, t, st = iterate(A, x0)
        steps.append(t)
        ok = st == "fixed" and abs(float(x @ ystar)) == n
        warm_ok += int(ok)
        if st == "fixed" and not ok and float(x @ A @ x) > f_star + 1e-9:
            better += 1
        labels.append(outcome(ok, st, x, A, f_star))
    row.update(spectral_ok=spectral_ok, warm_ok=warm_ok, max_steps=max(steps), better_found=better,
               outcomes="/".join(labels))
    return row, ystar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--a", type=float, nargs="+", default=[0.55, 0.6, 0.75, 0.9, 1.2])
    ap.add_argument("--matrices", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", default="-")
    ap.add_argument("--npz", default="")
    args = ap.parse_args()
    fields = ["n", "a", "matrix", "sigma", "H1", "H", "D", "np", "lambda_n", "truth_status",
              "truth_steps", "spectral_ok", "warm_ok", "max_steps", "cert_min_eig", "cert",
              "two_flip", "better_found", "outcomes", "min_stab", "min_stab_wigner"]
    fh = sys.stdout if args.out == "-" else open(args.out, "w", newline="")
    w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    store = {}
    for ia, a in enumerate(args.a):
        for m in range(args.matrices):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, ia, m]))
            row, ystar = one_matrix(args.n, a, rng)
            row["matrix"] = m
            w.writerow(row)
            fh.flush()
            if ystar is not None:
                store[f"a{ia}_m{m}"] = ystar.astype(np.int8)
    if args.npz:
        np.savez_compressed(args.npz, seed=args.seed, n=args.n, a=np.array(args.a), **store)


if __name__ == "__main__":
    main()
