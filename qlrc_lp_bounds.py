"""Exact rational LP bounds for general and pure (r, delta)-qLRCs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb, isqrt, prod
import os
from pathlib import Path
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack

try:
    import gmpy2

    def _to_q(v: F):
        return gmpy2.mpq(v.numerator, v.denominator)

    def _from_q(v) -> F:
        return F(int(v.numerator), int(v.denominator))

    _ZERO = gmpy2.mpq(0)
except ImportError:

    def _to_q(v: F):
        return v

    def _from_q(v) -> F:
        return v

    _ZERO = F(0)


HERE = Path(__file__).resolve().parent
RESULTS_CSV = HERE / "results_1230.csv"
TABLE1_CSV = HERE / "table1.csv"

RESULT_FIELDS = [
    "q", "n", "d", "r", "delta",
    "U_BGL", "U_MS", "K_LP", "U_MS_p", "K_LP_p",
]

TABLE1_FIELDS = [
    "q", "n", "d", "r", "delta", "omitted_eq",
    "K_LP_full", "K_LP_resulting", "K_LP_p_full", "K_LP_p_resulting",
]

TABLE1_SPEC = [
    ((2, 11, 3, 4, 3), 13, 9, 24, 5, 24),
    ((2, 9, 2, 4, 2), 14, 29, 32, 29, 32),
    ((2, 11, 3, 4, 3), 15, 9, 11, 5, 8),
    ((2, 10, 4, 4, 2), 16, 3, 5, 3, 5),
    ((2, 11, 3, 4, 3), 17, 9, 10, 5, 7),
    ((3, 9, 4, 3, 2), 18, 7, 8, 2, 3),
    ((2, 10, 2, 3, 2), 20, 48, 54, 48, 52),
]

VALID_OMIT_EQS = {row[1] for row in TABLE1_SPEC}

# Expected Table II per-(q, delta) counts: (N, U=1, U>=2, gen, known_excl, thm5, low, excl, pure)
EXPECTED_TABLE2_GROUPS = {
    (2, 2): (301, 35, 266, 203, 25, 20, 101, 37, 158),
    (2, 3): (175, 32, 143, 132, 34, 2, 88, 33, 123),
    (2, 4): (90, 19, 71, 67, 29, 0, 29, 29, 58),
    (2, 5): (38, 8, 30, 28, 16, 0, 6, 16, 22),
    (2, 6): (11, 2, 9, 9, 4, 0, 0, 7, 7),
    (3, 2): (301, 35, 266, 90, 25, 20, 24, 0, 44),
    (3, 3): (175, 32, 143, 51, 34, 2, 18, 0, 20),
    (3, 4): (90, 19, 71, 15, 29, 0, 8, 0, 8),
    (3, 5): (38, 8, 30, 2, 16, 0, 2, 0, 2),
    (3, 6): (11, 2, 9, 0, 4, 0, 0, 0, 0),
}

EXPECTED_TABLE3 = {
    (2, 6, 3, 2, 2): (2, 1, 1, 1, 0),
    (2, 7, 3, 3, 2): (4, 4, 2, 2, 2),
    (2, 8, 3, 4, 3): (8, 4, 2, 1, 1),
    (2, 9, 2, 4, 2): (32, 32, 29, 32, 29),
    (2, 10, 4, 4, 2): (8, 8, 3, 4, 3),
    (2, 11, 3, 4, 3): (32, 16, 9, 8, 5),
    (2, 11, 4, 6, 4): (32, 8, 3, 2, 0),
    (2, 12, 3, 5, 2): (64, 64, 46, 64, 44),
    (2, 12, 5, 6, 5): (16, 4, 1, 1, 0),
    (2, 13, 4, 8, 4): (128, 32, 10, 8, 1),
    (2, 14, 5, 5, 3): (32, 16, 4, 4, 0),
    (2, 14, 6, 8, 6): (16, 8, 1, 4, 0),
    (3, 9, 4, 3, 2): (9, 9, 7, 3, 2),
    (3, 10, 4, 3, 2): (27, 27, 20, 9, 6),
    (3, 11, 5, 3, 2): (9, 9, 8, 3, 0),
    (3, 12, 3, 9, 3): (6561, 2187, 1798, 729, 599),
    (3, 13, 4, 9, 4): (2187, 729, 599, 243, 199),
    (3, 14, 4, 10, 4): (6561, 2187, 1550, 729, 516),
    (3, 14, 5, 4, 3): (243, 81, 63, 9, 7),
    (3, 14, 5, 9, 5): (729, 243, 199, 81, 66),
}


def is_prime_power(q: int) -> bool:
    if not isinstance(q, int) or isinstance(q, bool) or q < 2:
        return False
    p = 2
    while p * p <= q:
        if q % p == 0:
            while q % p == 0:
                q //= p
            return q == 1
        p += 1 if p == 2 else 2
    return True


# ---------------------------------------------------------------------------
# Combinatorial kernels and known / analytical bounds
# ---------------------------------------------------------------------------

def C(n: int, k: int) -> int:
    return comb(n, k) if 0 <= k <= n else 0


@lru_cache(None)
def krawtchouk(n: int, q: int, ell: int, j: int) -> int:
    return sum(
        ((-1) ** a) * ((q * q - 1) ** (ell - a)) * C(j, a) * C(n - j, ell - a)
        for a in range(ell + 1)
    )


@lru_cache(None)
def H_kernel(t: int, m: int, b: int) -> F:
    return F(
        sum(((-1) ** ell) * C(b, ell) * C(t - 1 - b, m - ell) for ell in range(m + 1)),
        C(t - 1, m),
    )


@lru_cache(None)
def G_kernel(q: int, t: int, m: int, b: int) -> F:
    return (1 - F((-1) ** b, q)) * sum(
        C(b, ell) * C(t - 1 - b, m - ell)
        * ((1 + F(1, q)) ** ell)
        * ((1 - F(1, q)) ** (m - ell))
        for ell in range(m + 1)
    )


@lru_cache(None)
def product_transform(lengths: tuple[int, ...], q: int):
    profiles = tuple(product(*(range(L + 1) for L in lengths)))
    mat = tuple(
        tuple(
            prod(krawtchouk(L, q, a, b) for L, a, b in zip(lengths, p, s))
            for s in profiles
        )
        for p in profiles
    )
    return profiles, mat


def seq_erasure_size(n: int, d: int, r: int, delta: int) -> int:
    R = min(n, r + delta - 1)
    q1, r1 = divmod(n - (d - 1), R)
    return (d - 1) + (delta - 1) * q1 + max(0, r1 - (R - delta + 1))


def domain_1230() -> list[tuple[int, int, int, int, int]]:
    return [
        (q, n, d, r, delta)
        for q in (2, 3)
        for n in range(4, 15)
        for delta in range(2, 7)
        for d in range(delta, (n + 1) // 2 + 1)
        for r in range(delta, n - delta + 1)
    ]


def known_bounds(q: int, n: int, d: int, r: int, delta: int) -> tuple[int, int, int]:
    """Return (U_BGL, U_MS, U_MS_p) from Section V for prime power q, r >= delta, d >= delta."""
    if not (is_prime_power(q) and n >= delta >= 2 and delta <= d <= n and r >= delta):
        raise ValueError(f"known_bounds requires prime power q, n>=delta>=2, delta<=d<=n, r>=delta; got {(q, n, d, r, delta)}")
    R = min(n, r + delta - 1)
    d0 = d - 1

    def N1(m: int) -> int:
        if m < max(R, d0):
            return 0
        nu = (m + R - 1) // R
        if nu == 1:
            return 1 if m >= R + d0 else 0
        best = 0
        for j in range(nu + 1):
            lhs = F(j * R) - F(j * (j - 1) * (nu * R - m), nu * (nu - 1))
            if lhs <= m - d0:
                best = j
        return best

    def N2(m: int) -> int:
        if m < max(R, d0):
            return 0
        num = m * C(m - R, d0)
        den = R * C(m, d0)
        return (num + den - 1) // den

    u_bgl = min(
        q ** max(0, n - 2 * d0 - Ns(n) - Ns(n - d0 - Ns(n)))
        for Ns in (N1, N2)
    )

    def f_ms(m: int) -> int:
        qm, rm = divmod(m - d0, R)
        return d0 + (delta - 1) * qm + max(0, rm - r)

    fn = f_ms(n)
    if n - fn > d0:
        exp_g = n - fn - f_ms(n - fn)
        if r == delta and d % delta == 0:
            u_ms = q ** max(0, min(exp_g, n // (2 * delta - 1) - 2 * d // delta + 2))
        elif r > delta:
            u_ms = q ** exp_g
        else:
            u_ms = 1
    else:
        u_ms = 1

    if n < 2 * fn:
        u_ms_p = 0
    elif r == delta and d % delta == 0:
        u_ms_p = q ** max(0, min(n - 2 * fn, n // (2 * delta - 1) - 2 * d // delta + 2))
    elif r > delta:
        u_ms_p = q ** (n - 2 * fn)
    else:
        u_ms_p = 1

    return u_bgl, u_ms, u_ms_p


def thm5_excluded(n: int, d: int, r: int, delta: int) -> bool:
    return d >= delta and min(n, r + delta - 1) < d + delta - 2


def thm_a1_bound(q: int, n: int, d: int, r: int, delta: int) -> int:
    R = min(n, r + delta - 1)
    eta = min(F(q), F(q ** (2 * (delta - 1)), R))
    t1 = int(F(q ** n) // (1 + n * (1 - F(1, q)) * eta))
    a = seq_erasure_size(n, d, r, delta)
    return min(t1, q ** max(0, n - a - (d - 1)))


def thm_a2_bound(q: int, n: int, d: int, r: int, delta: int) -> int | None:
    R = min(n, r + delta - 1)
    if not (d >= delta and R >= d + delta - 2):
        return None
    dbar = min(d - 1, n - R)
    e1 = n - 2 * dbar - 2 * (delta - 1)
    t1 = q ** e1 if e1 >= 0 else 0
    vol = sum(C(n - R, i) * ((q * q - 1) ** i) for i in range(dbar // 2 + 1))
    e2 = n - 2 * (delta - 1)
    t2 = (q ** e2) // vol if e2 >= 0 else 0
    return min(t1, t2)


# ---------------------------------------------------------------------------
# Exact rational LP model, solver, and certification
# ---------------------------------------------------------------------------

class LPModel:
    def __init__(self, n: int, q: int, a: int = 0):
        self.n = n
        self.q = q
        self.a = a
        self.empty_T = False
        self.names: list[tuple] = []
        self.ids: dict[tuple, int] = {}
        self.eq: list[tuple[dict[int, F], F]] = []
        self.ub: list[tuple[dict[int, F], F]] = []
        self._col_scales: list[int] | None = None

    def var(self, name: tuple) -> int:
        idx = self.ids.get(name)
        if idx is None:
            idx = len(self.names)
            self.ids[name] = idx
            self.names.append(name)
        return idx

    def row(self, terms, rhs=0, kind: str = "eq") -> None:
        r: dict[int, F] = {}
        items = terms.items() if isinstance(terms, dict) else terms
        for j, v in items:
            if v:
                r[j] = r.get(j, F(0)) + F(v)
        r = {j: v for j, v in r.items() if v}
        getattr(self, kind).append((r, F(rhs)))

    def col_scales(self) -> list[int]:
        if self._col_scales is not None:
            return self._col_scales
        n, q = self.n, self.q
        out = []
        for name in self.names:
            tag = name[0]
            if tag in ("x", "y"):
                w = C(n, name[1]) * ((q * q - 1) ** name[1])
            elif tag in ("X", "Y"):
                _, t, al, be, ga = name
                w = C(1, al) * C(t - 1, be) * C(n - t, ga) * ((q * q - 1) ** (al + be + ga))
            elif tag in ("Xb", "Yb"):
                _, ell, m = name
                w = C(self.a, ell) * C(n - self.a, m) * ((q * q - 1) ** (ell + m))
            elif tag == "lambda":
                w = q ** (2 * name[1])
            else:
                w = 1
            s = isqrt(w)
            out.append(max(1, s + (s * s < w)))
        self._col_scales = out
        return out

    def matrix(self, kind: str):
        rows = getattr(self, kind)
        cs = self.col_scales()
        data, ri, ci, b, scales = [], [], [], [], []
        for i, (row, rhs) in enumerate(rows):
            sc = max([abs(v) * cs[j] for j, v in row.items()] + [abs(rhs), F(1)])
            scales.append(sc)
            b.append(float(rhs / sc))
            for j, v in row.items():
                ri.append(i)
                ci.append(j)
                data.append(float(v * cs[j] / sc))
        mat = coo_matrix((data, (ri, ci)), shape=(len(rows), len(self.names))).tocsr()
        return mat, np.array(b, dtype=float), scales

    def solve(self, objective=None, method: str = "highs-ds", time_limit: float = 30.0):
        if self.empty_T or not self.names:
            raise ValueError("cannot pass an empty-variable model to linprog")
        A, b, _ = self.matrix("eq")
        U, v, _ = self.matrix("ub")
        cs = self.col_scales()
        c = np.zeros(len(self.names))
        if objective:
            for j, w in objective.items():
                c[j] = float(w * cs[j])
        opts = {"time_limit": time_limit}
        if method == "highs-ds":
            opts["primal_feasibility_tolerance"] = 1e-9
            opts["dual_feasibility_tolerance"] = 1e-9
        res = linprog(c, A_ub=U, b_ub=v, A_eq=A, b_eq=b, bounds=(0, None), method=method, options=opts)
        if res.x is not None:
            res.x = res.x * np.array(cs, dtype=float)
        return res

    def verify_primal(self, z: list[F]) -> bool:
        if self.empty_T or len(z) != len(self.names) or any(v < 0 for v in z):
            return False
        for row, rhs in self.eq:
            if sum(v * z[j] for j, v in row.items()) != rhs:
                return False
        for row, rhs in self.ub:
            if sum(v * z[j] for j, v in row.items()) > rhs:
                return False
        return True

    def verify_farkas(self, alpha: list[F], beta: list[F]) -> bool:
        if self.empty_T:
            return True
        if len(alpha) != len(self.eq) or len(beta) != len(self.ub) or any(v < 0 for v in beta):
            return False
        c = [F(0)] * len(self.names)
        rhs = F(0)
        for mults, rows in ((alpha, self.eq), (beta, self.ub)):
            for a_val, (row, b_val) in zip(mults, rows):
                if a_val:
                    rhs += a_val * b_val
                    for j, v in row.items():
                        c[j] += a_val * v
        return rhs < 0 and all(v >= 0 for v in c)


def solve_exact_linear(rows: list[tuple[dict[int, F], F]], nvars: int, guess: list[F]) -> list[F]:
    m = len(rows)
    mat = [[_ZERO] * (nvars + 1) for _ in range(m)]
    for i, (row, rhs) in enumerate(rows):
        ai = mat[i]
        for j, v in row.items():
            if v:
                ai[j] = _to_q(v)
        if rhs:
            ai[nvars] = _to_q(rhs)
    x = [_to_q(g) for g in guess]
    pivots = []
    rr = 0
    for j in range(nvars):
        if rr >= m:
            break
        k, best = -1, None
        for i in range(rr, m):
            v = mat[i][j]
            if v:
                bits = int(v.numerator).bit_length() + int(v.denominator).bit_length()
                if best is None or bits < best:
                    best, k = bits, i
        if k < 0:
            continue
        if k != rr:
            mat[rr], mat[k] = mat[k], mat[rr]
        piv = mat[rr]
        pv = piv[j]
        nz = [col for col in range(j + 1, nvars + 1) if piv[col]]
        for i in range(rr + 1, m):
            ai = mat[i]
            v = ai[j]
            if v:
                fac = v / pv
                ai[j] = _ZERO
                for col in nz:
                    ai[col] -= fac * piv[col]
        pivots.append(j)
        rr += 1
    for i in range(rr, m):
        if mat[i][nvars]:
            raise RuntimeError("inconsistent exact linear system")
    for idx in range(rr - 1, -1, -1):
        j = pivots[idx]
        row_i = mat[idx]
        val = row_i[nvars]
        for col in range(j + 1, nvars):
            if row_i[col]:
                val -= row_i[col] * x[col]
        x[j] = val / row_i[j]
    return [_from_q(v) for v in x]


def certify_primal(M: LPModel, res=None) -> list[F]:
    if M.empty_T:
        raise RuntimeError("empty T(K0) is infeasible")
    if res is None or res.status != 0:
        res = M.solve(method="highs-ds")
        if res.status != 0:
            res = M.solve(method="highs-ipm")
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"primal LP not feasible (status={res.status})")
    for den in (10**4, 10**6, 10**8, 10**10):
        z = [F(float(v)).limit_denominator(den) for v in res.x]
        if M.verify_primal(z):
            return z
    support = [j for j, v in enumerate(res.x) if v > 1e-10]
    loc = {j: i for i, j in enumerate(support)}
    base = list(M.eq)
    if hasattr(res, "ineqlin") and res.ineqlin is not None:
        base += [row for row, mu in zip(M.ub, res.ineqlin.marginals) if abs(mu) > 1e-10]
    for include_tight in (False, True):
        rows = list(base)
        if include_tight:
            for row, rhs in M.ub:
                diff = sum(float(v) * res.x[j] for j, v in row.items()) - float(rhs)
                sc = max([abs(float(v)) for v in row.values()] + [abs(float(rhs)), 1.0])
                if abs(diff) / sc < 1e-8:
                    rows.append((row, rhs))
        erows = [({loc[j]: v for j, v in row.items() if j in loc}, rhs) for row, rhs in rows]
        guess = [F(float(res.x[j])).limit_denominator(10**6) for j in support]
        try:
            sol = solve_exact_linear(erows, len(support), guess)
        except RuntimeError:
            continue
        z = [F(0)] * len(M.names)
        for j, v in zip(support, sol):
            z[j] = v
        if M.verify_primal(z):
            return z
    raise RuntimeError("exact primal certification failed")


def _try_farkas_from_ray(M: LPModel, af: np.ndarray, bf: np.ndarray, sa: list[F], su: list[F]):
    ne, nu, nv = len(M.eq), len(M.ub), len(M.names)
    sc = max(float(np.max(np.abs(af))) if ne else 0.0, float(np.max(np.abs(bf))) if nu else 0.0, 1e-30)
    af = af / sc
    bf = bf / sc
    for den in (10**4, 10**6, 10**8, 10**10):
        aa = [F(float(z)).limit_denominator(den) / s for z, s in zip(af, sa)]
        bb = [F(float(z)).limit_denominator(den) / s for z, s in zip(bf, su)]
        if M.verify_farkas(aa, bb):
            return aa, bb
    cs = M.col_scales()
    for eps in (1e-10, 1e-12, 1e-8):
        ia = [i for i, z in enumerate(af) if abs(z) > eps]
        ib = [i for i, z in enumerate(bf) if z > eps]
        rows = [M.eq[i] for i in ia] + [M.ub[i] for i in ib]
        scales = [sa[i] for i in ia] + [su[i] for i in ib]
        if not rows:
            continue
        approx = np.r_[af[ia], bf[ib]]
        cols: list[dict[int, F]] = [{} for _ in range(nv)]
        for k, ((row, _), s0) in enumerate(zip(rows, scales)):
            for j, c0 in row.items():
                cols[j][k] = c0 * cs[j] / s0
        eqs = []
        for col in cols:
            val = sum(float(z) * approx[k] for k, z in col.items())
            mag = max(1.0, sum(abs(float(z) * approx[k]) for k, z in col.items()))
            if abs(val) < 1e-8 * mag:
                eqs.append((col, F(0)))
        pivot = int(np.argmax(np.abs(approx)))
        eqs.append(({pivot: F(1)}, F(1 if approx[pivot] > 0 else -1)))
        guess = [F(float(z)).limit_denominator(10**6) for z in approx]
        try:
            sol = solve_exact_linear(eqs, len(rows), guess)
        except RuntimeError:
            continue
        aa = [F(0)] * ne
        bb = [F(0)] * nu
        for i, z in zip(ia, sol[:len(ia)]):
            aa[i] = z / sa[i]
        for i, z in zip(ib, sol[len(ia):]):
            bb[i] = z / su[i]
        if M.verify_farkas(aa, bb):
            return aa, bb
    return None


def certify_infeasible(M: LPModel) -> tuple[list[F], list[F]]:
    if M.empty_T:
        return [], []
    A, b, sa = M.matrix("eq")
    U, v, su = M.matrix("ub")
    ne, nu, nv = len(b), len(v), len(M.names)
    cm = hstack([-A.T, A.T, -U.T]).tocsr()
    norm = np.r_[b, -b, v].reshape(1, -1)
    obj = np.ones(2 * ne + nu)

    for margin in (1e-5, 1e-6, 1e-7):
        rr = linprog(
            obj, A_ub=cm, b_ub=-margin * np.ones(nv),
            A_eq=norm, b_eq=[-1.0], bounds=(0, None),
            method="highs-ds", options={"time_limit": 30.0},
        )
        if not rr.success:
            continue
        af, bf = rr.x[:ne] - rr.x[ne:2 * ne], rr.x[2 * ne:]
        for den in (10**4, 10**6, 10**8, 10**10):
            aa = [F(float(z)).limit_denominator(den) / s for z, s in zip(af, sa)]
            bb = [F(float(z)).limit_denominator(den) / s for z, s in zip(bf, su)]
            if M.verify_farkas(aa, bb):
                return aa, bb

    for mode, method in (("direct", "highs-ds"), ("phase", "highs-ds"), ("phase", "highs-ipm")):
        if mode == "direct":
            rr = linprog(
                obj, A_ub=cm, b_ub=np.zeros(nv),
                A_eq=norm, b_eq=[-1.0], bounds=(0, None),
                method=method, options={"time_limit": 45.0},
            )
            if not rr.success:
                continue
            af, bf = rr.x[:ne] - rr.x[ne:2 * ne], rr.x[2 * ne:]
        else:
            Ap = vstack([
                hstack([A, -np.ones((ne, 1))]),
                hstack([-A, -np.ones((ne, 1))]),
                hstack([U, -np.ones((nu, 1))]),
            ]).tocsr()
            c = np.zeros(nv + 1)
            c[-1] = 1.0
            rr = linprog(c, A_ub=Ap, b_ub=np.r_[b, -b, v], bounds=(0, None), method=method, options={"time_limit": 45.0})
            if not rr.success or rr.fun <= 1e-12:
                continue
            y = -rr.ineqlin.marginals
            af, bf = y[:ne] - y[ne:2 * ne], y[2 * ne:]
        cert = _try_farkas_from_ray(M, af, bf, sa, su)
        if cert is not None:
            return cert

    D = LPModel(M.n, M.q, M.a)
    ap = [D.var(("ap", i)) for i in range(ne)]
    am = [D.var(("am", i)) for i in range(ne)]
    bt = [D.var(("bt", i)) for i in range(nu)]
    cols: list[list[tuple[int, F]]] = [[] for _ in range(nv)]
    norm_terms = []
    for i, (row, rhs) in enumerate(M.eq):
        norm_terms.extend([(ap[i], rhs), (am[i], -rhs)])
        for j, val in row.items():
            cols[j].extend([(ap[i], -val), (am[i], val)])
    for i, (row, rhs) in enumerate(M.ub):
        norm_terms.append((bt[i], rhs))
        for j, val in row.items():
            cols[j].append((bt[i], -val))
    D.row(norm_terms, -1024, kind="eq")
    for row_terms in cols:
        D.row(row_terms, 0, kind="ub")
    res = D.solve({j: 1 for j in range(len(D.names))}, method="highs-ds", time_limit=60.0)
    z = certify_primal(D, res)
    aa = [z[j] - z[k] for j, k in zip(ap, am)]
    bb = [z[j] for j in bt]
    if not M.verify_farkas(aa, bb):
        raise RuntimeError("exact Farkas certification failed")
    return aa, bb


def certify_status(M: LPModel, hint_primal: list[F] | None = None) -> tuple[bool, list[F] | tuple[list[F], list[F]]]:
    """Return (True, primal_z) or (False, farkas_cert), raising on uncertified failure."""
    if M.empty_T:
        return False, ([], [])
    if hint_primal is not None and M.verify_primal(hint_primal):
        return True, hint_primal
    res = M.solve(method="highs-ds")
    if res.status not in (0, 2):
        res = M.solve(method="highs-ipm")
    if res.status == 0:
        return True, certify_primal(M, res)
    if res.status == 2:
        return False, certify_infeasible(M)
    try:
        return False, certify_infeasible(M)
    except RuntimeError:
        pass
    try:
        return True, certify_primal(M, res)
    except RuntimeError as exc:
        raise RuntimeError(f"LP certification unresolved (solver status={res.status})") from exc


# ---------------------------------------------------------------------------
# QWE LP and Definition 2 LP builders
# ---------------------------------------------------------------------------

def _add_global_qwe(M: LPModel, n: int, q: int, d: int, K0: int, pure: bool) -> tuple[list[int], list[int]]:
    qn = q ** n
    x = [M.var(("x", j)) for j in range(n + 1)]
    y = [M.var(("y", j)) for j in range(n + 1)]
    M.row([(x[0], 1)], K0)
    M.row([(y[0], 1)], 1)
    for ell in range(n + 1):
        M.row([(y[ell], qn)] + [(x[j], -krawtchouk(n, q, ell, j)) for j in range(n + 1)])
    for j in range(n + 1):
        M.row([(x[j], 1), (y[j], -K0)], kind="eq" if j < d else "ub")
    if q == 2:
        for ell in range(n + 1):
            M.row([(x[j], -((-1) ** j) * krawtchouk(n, 2, ell, j)) for j in range(n + 1)], kind="ub")
    if pure:
        for j in range(1, min(d, n + 1)):
            M.row([(x[j], 1)], 0)
    return x, y


def build_qwe(n: int, q: int, d: int, K0: int, pure: bool = False) -> LPModel:
    if not (is_prime_power(q) and n >= 1 and d >= 1 and K0 >= 1):
        raise ValueError(f"invalid QWE parameters: {(n, q, d, K0)}")
    M = LPModel(n, q)
    _add_global_qwe(M, n, q, d, K0, pure)
    return M


@lru_cache(None)
def qwe_bound(n: int, q: int, d: int, pure: bool = False) -> int:
    if not (is_prime_power(q) and n >= 1 and d >= 1):
        raise ValueError(f"invalid QWE parameters: {(n, q, d)}")
    if not pure and n < d:
        return 1
    if pure:
        feas1, _ = certify_status(build_qwe(n, q, d, 1, pure=True))
        if not feas1:
            return 0
    lo, hi = 1, q ** max(0, n - 2 * (d - 1))
    # Monotonicity of QWE(n, q, d, K0) is proved in Lemma 6 / [Rains 1999].
    while lo < hi:
        mid = (lo + hi + 1) // 2
        feas, _ = certify_status(build_qwe(n, q, d, mid, pure=pure))
        if feas:
            lo = mid
        else:
            hi = mid - 1
    certify_primal(build_qwe(n, q, d, lo, pure=pure))
    certify_infeasible(build_qwe(n, q, d, lo + 1, pure=pure))
    return lo


def build_def2_lp(
    q: int, n: int, d: int, r: int, delta: int, K0: int,
    pure: bool = False, *, omit_eq: int | None = None,
) -> LPModel:
    """Definition 2 feasibility system LP(K0) / LP^p(K0)."""
    if not (is_prime_power(q) and n >= delta >= 2 and 1 <= d <= n and r >= 1 and K0 >= 1):
        raise ValueError(f"invalid Definition 2 parameters: {(q, n, d, r, delta, K0)}")
    if omit_eq is not None and omit_eq not in VALID_OMIT_EQS:
        raise ValueError(f"omit_eq must be None or in {sorted(VALID_OMIT_EQS)}, got {omit_eq}")

    R = min(n, r + delta - 1)
    a = seq_erasure_size(n, d, r, delta)
    c_len = n - a
    qn = q ** n
    M = LPModel(n, q, a)

    ds: dict[int, int] = {}
    for t in range(1, R + 1):
        cap = 1 if t < delta else qwe_bound(t, q, delta, pure=False)
        upper_t = min(K0 * (q ** (n - t)), q ** max(0, t - 2 * (delta - 1)), cap)
        lower_t = (K0 + q ** (n - t) - 1) // (q ** (n - t))
        if upper_t >= lower_t:
            ds[t] = upper_t

    if not ds:
        M.empty_T = True
        return M

    if omit_eq is None:
        # Algebraically equivalent eliminated form for the complete LP
        x = [M.var(("x", j)) for j in range(n + 1)]
        M.row([(x[0], 1)], K0)
        M.row([(v, 1) for v in x], qn)
        for ell in range(n + 1):
            M.row(
                [(x[ell], qn)] + [(x[j], -K0 * krawtchouk(n, q, ell, j)) for j in range(n + 1)],
                kind="eq" if ell < d else "ub",
            )
        if q == 2:
            for ell in range(n + 1):
                M.row([(x[j], -((-1) ** j) * krawtchouk(n, 2, ell, j)) for j in range(n + 1)], kind="ub")
        if pure:
            for j in range(1, min(d, n + 1)):
                M.row([(x[j], 1)], 0)

        Xt = {}
        for t, k_star in ds.items():
            ps, mat = product_transform((1, t - 1, n - t), q)
            ids = {p: M.var(("X", t) + p) for p in ps}
            Xt[t] = ids
            lam = [M.var(("lambda", t, b)) for b in range(t)]
            for p, row in zip(ps, mat):
                detect = (sum(p) < d) or (p[2] == 0 and p[0] + p[1] <= delta - 1)
                M.row([(ids[p], qn)] + [(ids[s], -K0 * v) for s, v in zip(ps, row)], kind="eq" if detect else "ub")
            M.row([(ids[(0, 0, 0)], F(q ** t, k_star))] + [(v, -1) for v in lam], kind="ub")
            M.row([(v, 1) for v in lam] + [(ids[(0, 0, 0)], -F((q ** t) * min(K0, q ** (n - t)), K0))], kind="ub")
            for m in range(min(delta - 1, t)):
                M.row(
                    [(ids[(1, w - 1, 0)], C(w - 1, m)) for w in range(1, t + 1)]
                    + [(lam[b], -G_kernel(q, t, m, b)) for b in range(t)]
                )
            for m in range(1, t):
                qmin = F(1, q ** min(m, t - m))
                M.row([(lam[b], qmin - H_kernel(t, m, b)) for b in range(t)], kind="ub")
            M.row([(v, 1) for v in lam] + [(ids[(al, be, 0)], -1) for al in (0, 1) for be in range(t)])

        for j in range(n + 1):
            M.row([(x[j], -1)] + [
                (Xt[t][(al, be, j - al - be)], 1)
                for t in ds for al in (0, 1) for be in range(t)
                if 0 <= j - al - be <= n - t
            ])
        for j in range(1, n + 1):
            M.row([(x[j], -F(j, n))] + [
                (Xt[t][(1, be, j - 1 - be)], 1)
                for t in ds for be in range(t)
                if 0 <= j - 1 - be <= n - t
            ])

        ps2, mat2 = product_transform((a, c_len), q)
        Xb = {p: M.var(("Xb",) + p) for p in ps2}
        M.row([(Xb[(0, 0)], 1)], K0)
        for p, row in zip(ps2, mat2):
            detect = (sum(p) < d) or (p[1] == 0)
            M.row([(Xb[p], qn)] + [(Xb[s], -K0 * v) for s, v in zip(ps2, row)], kind="eq" if detect else "ub")
        for j in range(n + 1):
            M.row([(x[j], -1)] + [(Xb[(ell, j - ell)], 1) for ell in range(a + 1) if 0 <= j - ell <= c_len])
        return M

    # Literal full-variable form when omitting a constraint family (13)-(18) or (20)
    x, y = _add_global_qwe(M, n, q, d, K0, pure)

    ct = {t: M.var(("c", t)) for t in ds}
    et = {t: M.var(("e", t)) for t in ds}
    ut = {t: {w: M.var(("u", t, w)) for w in range(1, t + 1)} for t in ds}
    lt = {t: [M.var(("lambda", t, b)) for b in range(t)] for t in ds}

    M.row([(ct[t], 1) for t in ds], 1)
    for t, k_star in ds.items():
        M.row([(et[t], 1)] + [(lt[t][b], -1) for b in range(t)])
        if omit_eq != 13:
            M.row([(ct[t], F((q ** t) * K0, k_star)), (et[t], -1)], kind="ub")
            M.row([(et[t], 1), (ct[t], -(q ** t) * min(K0, q ** (n - t)))], kind="ub")
        if omit_eq != 14:
            for m in range(min(delta - 1, t)):
                M.row(
                    [(ut[t][w], C(w - 1, m)) for w in range(1, t + 1)]
                    + [(lt[t][b], -G_kernel(q, t, m, b)) for b in range(t)]
                )
            for m in range(1, t):
                M.row([(et[t], F(1, q ** min(m, t - m)))] + [(lt[t][b], -H_kernel(t, m, b)) for b in range(t)], kind="ub")

    Xt, Yt = {}, {}
    for t in ds:
        ps, mat = product_transform((1, t - 1, n - t), q)
        Xt[t] = {p: M.var(("X", t) + p) for p in ps}
        Yt[t] = {p: M.var(("Y", t) + p) for p in ps}
        if omit_eq != 15:
            for p, row in zip(ps, mat):
                M.row([(Yt[t][p], qn)] + [(Xt[t][s], -v) for s, v in zip(ps, row)])
        if omit_eq != 18:
            for p in ps:
                detect = (sum(p) < d) or (p[2] == 0 and p[0] + p[1] <= delta - 1)
                M.row([(Xt[t][p], 1), (Yt[t][p], -K0)], kind="eq" if detect else "ub")
        if omit_eq != 17:
            M.row([(et[t], -1)] + [(Xt[t][(al, be, 0)], 1) for al in (0, 1) for be in range(t)])

    if omit_eq != 16:
        for j in range(n + 1):
            M.row([(x[j], -1)] + [
                (Xt[t][(al, be, j - al - be)], 1)
                for t in ds for al in (0, 1) for be in range(t)
                if 0 <= j - al - be <= n - t
            ])
            M.row([(y[j], -1)] + [
                (Yt[t][(al, be, j - al - be)], 1)
                for t in ds for al in (0, 1) for be in range(t)
                if 0 <= j - al - be <= n - t
            ])
        for j in range(1, n + 1):
            M.row([(x[j], -F(j, n))] + [
                (Xt[t][(1, be, j - 1 - be)], 1)
                for t in ds for be in range(t)
                if 0 <= j - 1 - be <= n - t
            ])
        for t in ds:
            for w in range(1, t + 1):
                M.row([(ut[t][w], 1), (Xt[t][(1, w - 1, 0)], -1)])
            M.row([(ct[t], 1), (Yt[t][(0, 0, 0)], -1)])
            M.row([(ct[t], K0), (Xt[t][(0, 0, 0)], -1)])

    if omit_eq != 20:
        ps2, mat2 = product_transform((a, c_len), q)
        Xb = {p: M.var(("Xb",) + p) for p in ps2}
        Yb = {p: M.var(("Yb",) + p) for p in ps2}
        M.row([(Xb[(0, 0)], 1)], K0)
        for p, row in zip(ps2, mat2):
            M.row([(Yb[p], qn)] + [(Xb[s], -v) for s, v in zip(ps2, row)])
            detect = (sum(p) < d) or (p[1] == 0)
            M.row([(Xb[p], 1), (Yb[p], -K0)], kind="eq" if detect else "ub")
        for j in range(n + 1):
            M.row([(x[j], -1)] + [(Xb[(ell, j - ell)], 1) for ell in range(a + 1) if 0 <= j - ell <= c_len])
            M.row([(y[j], -1)] + [(Yb[(ell, j - ell)], 1) for ell in range(a + 1) if 0 <= j - ell <= c_len])

    return M


def solve_lp_bound(
    q: int, n: int, d: int, r: int, delta: int,
    pure: bool = False, *, omit_eq: int | None = None,
    primal_hints: dict[int, list[F]] | None = None,
    return_primals: bool = False,
):
    """Exact Definition 2 bound: certify every 1 <= K0 <= K* feasible and K*+1 infeasible."""
    if not (is_prime_power(q) and n >= delta >= 2 and 1 <= d <= n and r >= 1):
        raise ValueError(f"invalid parameters: {(q, n, d, r, delta)}")

    primals: dict[int, list[F]] = {}
    if pure and omit_eq is None and thm5_excluded(n, d, r, delta):
        return (0, primals) if return_primals else 0

    hi = qwe_bound(n, q, d, pure=pure)
    if omit_eq is None:
        if not pure:
            hi = min(hi, thm_a1_bound(q, n, d, r, delta))
        else:
            a2 = thm_a2_bound(q, n, d, r, delta)
            if a2 is not None:
                hi = min(hi, a2)

    for k0 in range(1, hi + 2):
        M = build_def2_lp(q, n, d, r, delta, k0, pure=pure, omit_eq=omit_eq)
        hint = primal_hints.get(k0) if primal_hints else None
        feas, cert = certify_status(M, hint_primal=hint)
        if not feas:
            return (k0 - 1, primals) if return_primals else (k0 - 1)
        if return_primals:
            primals[k0] = cert  # type: ignore[assignment]
    raise RuntimeError(f"exceeded upper bound hi={hi} for {(q, n, d, r, delta, pure, omit_eq)}")


# ---------------------------------------------------------------------------
# End-to-end generation and verification
# ---------------------------------------------------------------------------

def _solve_one_domain_tuple(pt: tuple[int, int, int, int, int]) -> dict[str, int]:
    q, n, d, r, delta = pt
    u_bgl, u_ms, u_ms_p = known_bounds(q, n, d, r, delta)
    k_lp_p, pure_primals = solve_lp_bound(q, n, d, r, delta, pure=True, return_primals=True)
    k_lp = solve_lp_bound(q, n, d, r, delta, pure=False, primal_hints=pure_primals)
    return {
        "q": q, "n": n, "d": d, "r": r, "delta": delta,
        "U_BGL": u_bgl, "U_MS": u_ms, "K_LP": k_lp,
        "U_MS_p": u_ms_p, "K_LP_p": k_lp_p,
    }


def generate_table1(out_path: Path = TABLE1_CSV) -> list[dict]:
    full_val: dict[tuple[tuple[int, int, int, int, int], bool], int] = {}
    rows = []
    for tup, eq, *_ in TABLE1_SPEC:
        q, n, d, r, delta = tup
        if (tup, True) not in full_val:
            kp, p_hints = solve_lp_bound(q, n, d, r, delta, pure=True, return_primals=True)
            kg = solve_lp_bound(q, n, d, r, delta, pure=False, primal_hints=p_hints)
            full_val[(tup, True)] = kp
            full_val[(tup, False)] = kg
        kp_omit, omit_p_hints = solve_lp_bound(q, n, d, r, delta, pure=True, omit_eq=eq, return_primals=True)
        kg_omit = solve_lp_bound(q, n, d, r, delta, pure=False, omit_eq=eq, primal_hints=omit_p_hints)
        rows.append({
            "q": q, "n": n, "d": d, "r": r, "delta": delta,
            "omitted_eq": eq,
            "K_LP_full": full_val[(tup, False)],
            "K_LP_resulting": kg_omit,
            "K_LP_p_full": full_val[(tup, True)],
            "K_LP_p_resulting": kp_omit,
        })
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TABLE1_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def generate_results_1230(out_path: Path = RESULTS_CSV, workers: int = 1) -> list[dict]:
    tuples = domain_1230()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_solve_one_domain_tuple, tuples))
    else:
        rows = [_solve_one_domain_tuple(t) for t in tuples]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RESULT_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _parse_int_row(raw: dict, expected_fields: list[str], path: Path) -> dict[str, int]:
    _require(None not in raw and all(raw.get(k) is not None for k in expected_fields), f"malformed row in {path}: {raw}")
    return {k: int(raw[k]) for k in expected_fields}


def verify_csvs(results_path: Path = RESULTS_CSV, table1_path: Path = TABLE1_CSV) -> None:
    """Validate CSV schemas, domain completeness, baseline recomputation, and paper tables."""
    _require(results_path.exists(), f"missing {results_path}")
    _require(table1_path.exists(), f"missing {table1_path}")

    with results_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        _require(reader.fieldnames == RESULT_FIELDS, f"unexpected columns in {results_path}: {reader.fieldnames}")
        raw_rows = list(reader)
    _require(len(raw_rows) == 1230, f"expected 1230 rows, got {len(raw_rows)}")

    by_pt: dict[tuple[int, int, int, int, int], dict[str, int]] = {}
    for raw in raw_rows:
        r = _parse_int_row(raw, RESULT_FIELDS, results_path)
        pt = (r["q"], r["n"], r["d"], r["r"], r["delta"])
        _require(pt not in by_pt, f"duplicate tuple: {pt}")
        by_pt[pt] = r
    _require(set(by_pt.keys()) == set(domain_1230()), "domain mismatch against (24)")

    stats: dict = defaultdict(Counter)
    a1_imp, a2_imp = 0, Counter()
    for pt, r in by_pt.items():
        q, n, d, rr, delta = pt
        u_bgl, u_ms, u_ms_p = known_bounds(*pt)
        _require((r["U_BGL"], r["U_MS"], r["U_MS_p"]) == (u_bgl, u_ms, u_ms_p), f"known bound mismatch at {pt}")
        u, u_p = min(u_bgl, u_ms), min(u_bgl, u_ms_p)
        g, p = r["K_LP"], r["K_LP_p"]
        t5 = thm5_excluded(n, d, rr, delta)
        _require(g >= 1 and 0 <= p <= g and (not t5 or p == 0), f"LP bound invariant failed at {pt}")
        a1 = thm_a1_bound(*pt)
        _require(g <= a1, f"K_LP exceeds Theorem A.1 at {pt}")
        if a1 < u:
            a1_imp += 1
        a2 = thm_a2_bound(*pt)
        if a2 is not None:
            _require(p <= a2, f"K_LP_p exceeds Theorem A.2 at {pt}")
            if a2 < u_p:
                a2_imp[(q, delta)] += 1

        t5_new = t5 and u_p > 0
        for key in ((q, delta), q, "total"):
            stats[key].update(dict(
                tuples=1, u1=(u == 1), u2=(u >= 2), gen=(g < u),
                known_excl=(u_p == 0), thm5=t5_new,
                further_low=(0 < p < u_p and not t5_new),
                further_excl=(p == 0 and u_p > 0 and not t5_new),
                pure=(p < u_p), either=(g < u or p < u_p), both=(g < u and p < u_p),
            ))

    for key, exp_grp in EXPECTED_TABLE2_GROUPS.items():
        a = stats[key]
        got_grp = (a["tuples"], a["u1"], a["u2"], a["gen"], a["known_excl"],
                   a["thm5"], a["further_low"], a["further_excl"], a["pure"])
        _require(got_grp == exp_grp, f"Table II group mismatch at {key}: got {got_grp}, expected {exp_grp}")
        _require(a["pure"] == a["thm5"] + a["further_low"] + a["further_excl"], f"Table II partition error at {key}")

    tot = stats["total"]
    _require((tot["either"], tot["both"], a1_imp) == (640, 399, 0), "overall improvement count mismatch")
    _require(dict(a2_imp) == {(2, 2): 6, (2, 3): 5}, f"unexpected A.2 breakdown: {dict(a2_imp)}")

    for pt, exp_vals in EXPECTED_TABLE3.items():
        r = by_pt[pt]
        got_vals = (r["U_BGL"], r["U_MS"], r["K_LP"], r["U_MS_p"], r["K_LP_p"])
        _require(got_vals == exp_vals, f"Table III mismatch at {pt}: got {got_vals}, expected {exp_vals}")

    with table1_path.open(newline="", encoding="utf-8") as fh:
        t1_reader = csv.DictReader(fh)
        _require(t1_reader.fieldnames == TABLE1_FIELDS, f"unexpected columns in {table1_path}: {t1_reader.fieldnames}")
        t1_rows = list(t1_reader)
    _require(len(t1_rows) == len(TABLE1_SPEC), f"expected {len(TABLE1_SPEC)} Table I rows, got {len(t1_rows)}")
    for raw, (exp_pt, exp_eq, exp_kf, exp_ko, exp_pf, exp_po) in zip(t1_rows, TABLE1_SPEC):
        r = _parse_int_row(raw, TABLE1_FIELDS, table1_path)
        pt = (r["q"], r["n"], r["d"], r["r"], r["delta"])
        _require(pt == exp_pt and r["omitted_eq"] == exp_eq, f"Table I spec mismatch: {(pt, r['omitted_eq'])}")
        _require(
            (r["K_LP_full"], r["K_LP_resulting"], r["K_LP_p_full"], r["K_LP_p_resulting"])
            == (exp_kf, exp_ko, exp_pf, exp_po),
            f"Table I value mismatch at {(pt, exp_eq)}",
        )
        _require(r["K_LP_full"] == by_pt[pt]["K_LP"], f"Table I K_LP_full mismatch at {pt}")
        _require(r["K_LP_p_full"] == by_pt[pt]["K_LP_p"], f"Table I K_LP_p_full mismatch at {pt}")

    print(
        f"Verified {results_path.name} (1230 tuples: general={tot['gen']}, pure={tot['pure']}, "
        f"either={tot['either']}, both={tot['both']}, Thm5={tot['thm5']}, A1={a1_imp}, A2={sum(a2_imp.values())}) "
        f"and {table1_path.name} (7 rows)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="LP bounds for general and pure (r, delta)-qLRCs.")
    parser.add_argument("--verify", action="store_true", help="Verify bundled CSV consistency against paper totals.")
    parser.add_argument("--table1", action="store_true", help="Regenerate table1.csv with exact certification.")
    parser.add_argument("--tuple", nargs=5, type=int, metavar=("q", "n", "d", "r", "delta"),
                        help="Certify one tuple (q, n, d, r, delta).")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for full generation.")
    args = parser.parse_args()

    t0 = time.time()
    if args.verify:
        verify_csvs()
        return
    if args.tuple:
        q, n, d, r, delta = args.tuple
        k_lp_p, hints = solve_lp_bound(q, n, d, r, delta, pure=True, return_primals=True)
        k_lp = solve_lp_bound(q, n, d, r, delta, pure=False, primal_hints=hints)
        if r >= delta and d >= delta:
            u_bgl, u_ms, u_ms_p = known_bounds(q, n, d, r, delta)
            print(f"({q},{n},{d},{r},{delta}): U_BGL={u_bgl}, U_MS={u_ms}, K_LP={k_lp}, "
                  f"U_MS_p={u_ms_p}, K_LP_p={k_lp_p} ({time.time()-t0:.2f}s)")
        else:
            print(f"({q},{n},{d},{r},{delta}): K_LP={k_lp}, K_LP_p={k_lp_p} ({time.time()-t0:.2f}s)")
        return
    if args.table1:
        generate_table1()
        print(f"Generated {TABLE1_CSV.name} in {time.time()-t0:.2f}s")
        return

    generate_table1()
    generate_results_1230(workers=args.workers)
    verify_csvs()
    print(f"Completed in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
