"""High-precision checks of the closed-form constants in Theorems 1.2 and 1.4.

Usage:  python3 constants.py > ../data/constants.txt
Requires mpmath only.

1. The identity 2*sqrt(2/pi)*(2*pi)^(-3/4)*(3/4)^(1/4) = 6^(1/4)*pi^(-5/4).
2. n*Phi(-u) at u^2 = 2 log n - log log n + c, compared with exp(-c/2)/(2 sqrt(pi)).
3. lambda_n = 2 sqrt(2/pi) n phi(u) sqrt(n Phi(-u)/(n-1)) at
   u^2 = (4/3) log n - (1/3) log log n + c, compared with 6^(1/4) pi^(-5/4) exp(-3c/4).
Here u^2 = (n-1)/sigma^2, Phi is the standard normal distribution function and phi its density.
"""
import mpmath as mp

mp.mp.dps = 60


def Phi_neg(u):
    # Phi(-u) for large u without cancellation.
    return mp.erfc(u / mp.sqrt(2)) / 2


def phi(u):
    return mp.exp(-u * u / 2) / mp.sqrt(2 * mp.pi)


def main():
    lhs = 2 * mp.sqrt(2 / mp.pi) * (2 * mp.pi) ** (-mp.mpf(3) / 4) * (mp.mpf(3) / 4) ** (mp.mpf(1) / 4)
    rhs = mp.mpf(6) ** (mp.mpf(1) / 4) * mp.pi ** (-mp.mpf(5) / 4)
    print("constant 6^(1/4) pi^(-5/4) =", mp.nstr(rhs, 20))
    print("2 sqrt(2/pi) (2 pi)^(-3/4) (3/4)^(1/4) =", mp.nstr(lhs, 20))
    print("difference =", mp.nstr(lhs - rhs, 5))
    print()
    print("Theorem 1.2 window: ratio n Phi(-u) / [exp(-c/2)/(2 sqrt(pi))]")
    print("log10(n)  c   ratio")
    for c in (-1, 0, 1):
        for e10 in (6, 20, 200, 2000):
            n = mp.mpf(10) ** e10
            L = mp.log(n)
            u = mp.sqrt(2 * L - mp.log(L) + c)
            ratio = n * Phi_neg(u) / (mp.exp(-mp.mpf(c) / 2) / (2 * mp.sqrt(mp.pi)))
            print(f"{e10:6d} {c:3d}  {mp.nstr(ratio, 8)}")
    print()
    print("Theorem 1.4 window: ratio lambda_n / [6^(1/4) pi^(-5/4) exp(-3c/4)]")
    print("log10(n)  c   ratio")
    for c in (-1, 0, mp.mpf(3) / 2):
        for e10 in (6, 20, 200, 2000):
            n = mp.mpf(10) ** e10
            L = mp.log(n)
            u = mp.sqrt(mp.mpf(4) / 3 * L - mp.log(L) / 3 + c)
            lam = 2 * mp.sqrt(2 / mp.pi) * n * phi(u) * mp.sqrt(n * Phi_neg(u) / (n - 1))
            ratio = lam / (rhs * mp.exp(-3 * mp.mpf(c) / 4))
            print(f"{e10:6d} {mp.nstr(c, 3):>4}  {mp.nstr(ratio, 8)}")


if __name__ == "__main__":
    main()
