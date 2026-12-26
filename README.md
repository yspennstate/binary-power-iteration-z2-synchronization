# Binary projected power iteration finds the maximum-likelihood signs in Gaussian Z_2 synchronization

Zenodo: [doi:10.5281/zenodo.24985237](https://doi.org/10.5281/zenodo.24985237) (all versions).

Yitzchak Shmalo

In Gaussian Z_2 synchronization one observes A_ij = z_i z_j + sigma W_ij for i < j, with z a sign vector and W_ij independent standard Gaussians, and the maximum-likelihood estimate maximizes x^T A x over sign vectors. Write sigma^2 = (n-1)/(2 a_n log n) with a_n -> a. For every a > 1/2, with probability tending to one, the sign iteration x_(t+1) = sgn(A x_t) reaches the unique pair of maximum-likelihood sign vectors within log n / log log n steps, simultaneously from every start whose overlap with z is at least eta n and for every diagonal perturbation of size O(√n). For 1/2 < a < 1 the maximum-likelihood vector differs from plus or minus z in (1 + o(1)) n Phi(-√(n-1)/sigma) coordinates, and the number of such coordinates is asymptotically Poisson at the exact-recovery boundary. For a > 2/3 a single update sgn(Az) already gives the maximum-likelihood vector, and in the corresponding window its limiting probability is computed explicitly. Convergence of the generalized power method to the maximum-likelihood estimate for sigma <= c_0 √(n / log n) with a small unspecified constant follows from theorems of Zhong and Boumal and of Ling; the explicit range a > 1/2, which contains noise levels at which the maximum-likelihood estimate is not the planted signal, is new.

`main.tex` and [`main.pdf`](main.pdf) are the paper. The scripts in `code/` (`check_deletion.py`, `check_gaussian.py`, `constants.py`, `planted_cycles.py`, `second_update.py`, `warm_starts.py`) produce the files in `data/`; each remark in the paper that quotes a number names the script behind it.
