#!/usr/bin/env python3
"""Independent zero-dependency verifier for the binary linear [105, 93, 3]_2 2 covering code.

Verifies:
  1. Consistency between codes/index.json, codes/H_r12_R2_n105.txt, and codes/H_r12_R2_n105_matrix.txt.
  2. Exact algebraic reconstruction from the 4-spread-block decomposition and eight C_5-orbit representatives.
  3. Full GF(2)-rank r = 12, length n = 105, dimension k = 93, and minimum distance d = 3 (30 weight-3 codewords).
  4. Exhaustive syndrome coverage over all 2^12 = 4096 syndromes in GF(2)^12 with covering radius R = 2.
  5. Exact covering density 5566/4096 = 2783/2048 and exact nonzero-syndrome multiplicity histogram.
  6. Local optimality (minimality as a 1-saturating 105-set in PG(11, 2)): deleting any column raises R > 2.
  7. Exact invariance under the order-5 GF(2)-linear automorphism T_omega.
  8. Negative must-fail controls (deleting the last column and flipping bit 0 of the last column both leave uncovered syndromes).
"""

from collections import Counter
import json
from pathlib import Path
import sys


def gf16_mul(a: int, b: int, poly: int = 0x13) -> int:
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        if a & 16:
            a ^= poly
        b >>= 1
    return res


def t_omega(v: int, omega: int = 8) -> int:
    tag = v >> 9
    z = (v >> 8) & 1
    y = (v >> 4) & 15
    x = v & 15
    return (tag << 9) | (z << 8) | (gf16_mul(omega, y) << 4) | gf16_mul(omega, x)


def gf2_rank(cols: list[int]) -> int:
    basis: list[int] = []
    for v in cols:
        x = v
        for b in basis:
            if (x ^ b) < x:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    return len(basis)


def syndrome_counts(cols: list[int], r: int = 12) -> list[int]:
    n_syn = 1 << r
    cnt = [0] * n_syn
    cnt[0] = 1
    n = len(cols)
    for i in range(n):
        a = cols[i]
        cnt[a] += 1
        for j in range(i + 1, n):
            cnt[a ^ cols[j]] += 1
    return cnt


def reconstruct_closed_form(index: dict) -> list[int]:
    omega = index["automorphism_multiplier_omega"]
    reps = index["coset0_c5_orbit_representatives"]
    fixed_pt = index["coset0_fixed_point"]
    b_cols: list[int] = []
    for x in range(16):
        b_cols.append((1 << 9) | x)
        b_cols.append((2 << 9) | (x << 4))
        b_cols.append((4 << 9) | (x << 4) | x)
        b_cols.append((7 << 9) | (1 << 8) | (gf16_mul(2, x) << 4) | x)
    a_cols = [fixed_pt]
    for rep in reps:
        cur = rep
        for _ in range(5):
            a_cols.append(cur)
            cur = t_omega(cur, omega)
    return sorted(b_cols + a_cols)


def main() -> int:
    root = Path(__file__).resolve().parent
    index = json.loads((root / "codes" / "index.json").read_text())

    r = index["codimension_r"]
    n = index["length_n"]
    k = index["dimension_k"]
    n_syn = 1 << r
    assert r == 12 and n == 105 and k == 93 and n_syn == index["syndrome_space_size"]

    # 1. Load column list and explicit binary matrix
    col_lines = (root / index["files"]["columns"]).read_text().splitlines()
    cols = [int(tok) for ln in col_lines if not ln.startswith("#") for tok in ln.split()]
    assert len(cols) == n, f"Expected {n} columns, got {len(cols)}"
    assert len(set(cols)) == n, "Duplicate columns detected"
    assert all(1 <= c < n_syn for c in cols), "Columns must be nonzero 12-bit integers"

    mat_lines = [ln.strip() for ln in (root / index["files"]["matrix"]).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(mat_lines) == r, f"Expected {r} matrix rows, got {len(mat_lines)}"
    mat_cols = []
    for j in range(n):
        val = 0
        for row in range(r):
            bit = int(mat_lines[row][j])
            assert bit in (0, 1)
            val |= bit << row
        mat_cols.append(val)
    assert mat_cols == cols, "Binary matrix file does not match column integer file"

    # 2. Algebraic closed-form reconstruction check
    reconstructed = reconstruct_closed_form(index)
    assert reconstructed == sorted(cols), "Closed-form algebraic reconstruction mismatch"

    # 3. Rank and minimum distance d = 3
    rank = gf2_rank(cols)
    assert rank == r, f"Expected full rank {r}, got {rank}"
    cset = set(cols)
    wt3 = sum(1 for i in range(n) for j in range(i + 1, n) if (cols[i] ^ cols[j]) in cset) // 3
    assert wt3 == index["weight_3_codewords"] and wt3 > 0
    d = 3
    assert d == index["minimum_distance_d"]

    # 4. Exhaustive syndrome coverage over all 4096 syndromes
    cnt = syndrome_counts(cols, r)
    uncov = [s for s in range(n_syn) if cnt[s] == 0]
    assert len(uncov) == 0, f"Found {len(uncov)} uncovered syndromes"
    assert n < n_syn - 1  # Strictly R = 2 (not R = 1)

    # 5. Exact density & multiplicity histogram
    dens_num = 1 + n + n * (n - 1) // 2
    assert dens_num == index["covering_density_numerator"]
    assert n_syn == index["covering_density_denominator"]
    hist = {str(mult): count for mult, count in sorted(Counter(cnt[1:]).items())}
    assert hist == index["nonzero_syndrome_multiplicity_histogram"], "Multiplicity histogram mismatch"

    # 6. Exhaustive local optimality (minimality as 1-saturating set in PG(11, 2))
    for i in range(n):
        a = cols[i]
        loses_cover = cnt[a] == 1 or any(j != i and cnt[a ^ cols[j]] == 1 for j in range(n))
        assert loses_cover, f"Column {i} ({a}) is redundant; code would not be locally optimal"

    # 7. Order-5 GF(2)-linear automorphism T_omega check
    omega = index["automorphism_multiplier_omega"]
    assert all(t_omega(c, omega) in cset for c in cols), "Not invariant under T_omega"
    for basis_i in range(r):
        v1 = 1 << basis_i
        # Verify T_omega^5 = identity on basis vectors
        cur = v1
        for _ in range(5):
            cur = t_omega(cur, omega)
        assert cur == v1
        for basis_j in range(basis_i + 1, r):
            v2 = 1 << basis_j
            assert t_omega(v1 ^ v2, omega) == (t_omega(v1, omega) ^ t_omega(v2, omega))

    # 8. Negative must-fail controls
    dropped = cols[:-1]
    dropped_uncov = sum(1 for c in syndrome_counts(dropped, r) if c == 0)
    assert dropped_uncov > 0, "Control failed: deleting last column must leave uncovered syndromes"

    mutated = list(cols)
    mutated[-1] ^= 1
    assert len(set(mutated)) == n
    mutated_uncov = sum(1 for c in syndrome_counts(mutated, r) if c == 0)
    assert mutated_uncov > 0, "Control failed: flipping bit 0 of last column must leave uncovered syndromes"

    print(
        f"PASS: Binary linear [{n}, {k}, {d}]_2 covering code verified "
        f"(r={r}, R=2, rank={rank}, wt3={wt3}, LO=True, |Aut|>=5, "
        f"density={dens_num}/{n_syn}={dens_num / n_syn:.8f}, "
        f"controls: drop_last_uncov={dropped_uncov}, flip_last_uncov={mutated_uncov})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
