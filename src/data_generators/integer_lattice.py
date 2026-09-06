"""Exact integer lattice operations shared by normalizers and lift constraints."""


def extended_gcd(first: int, second: int) -> tuple[int, int, int]:
    """Return positive ``g`` and coefficients with ``g = x*first + y*second``."""
    old_r, r = first, second
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        quotient = old_r // r
        old_r, r = r, old_r - quotient * r
        old_s, s = s, old_s - quotient * s
        old_t, t = t, old_t - quotient * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def lattice_basis(generators: list[tuple[int, ...]]) -> list[list[int]]:
    """Return a 3x3 basis (rows) for a rank-three integer lattice."""
    pivots: list[list[int]] = []
    leads: list[int] = []
    for generator in generators:
        vector = list(generator)
        for pivot, lead in zip(pivots, leads):
            if vector[lead]:
                divisor, left, right = extended_gcd(pivot[lead], vector[lead])
                combined = [left * pivot[k] + right * vector[k] for k in range(3)]
                reduced = [
                    (vector[lead] // divisor) * pivot[k] - (pivot[lead] // divisor) * vector[k] for k in range(3)
                ]
                pivot[:] = combined
                vector = reduced
        head = next((k for k in range(3) if vector[k]), None)
        if head is not None:
            if vector[head] < 0:
                vector = [-value for value in vector]
            pivots.append(vector)
            leads.append(head)
            order = sorted(range(len(leads)), key=leads.__getitem__)
            pivots = [pivots[index] for index in order]
            leads = [leads[index] for index in order]
    basis = [[0, 0, 0] for _ in range(3)]
    for pivot, lead in zip(pivots, leads):
        basis[lead] = pivot
    if any(not any(row) for row in basis):
        raise ValueError("translation lattice does not have rank three")
    return basis


def integer_diagonalize(rows: tuple[tuple[int, ...], ...], ncols: int = 3) -> tuple[tuple[int, ...], list[list[int]]]:
    """Diagonalize an integer rectangular matrix, retaining its column transform.

    If ``M V = D`` (up to unimodular row operations), then the finite solutions
    of ``M x`` integral are represented by ``x = V c`` with ``c_i=k/d_i``.
    A zero diagonal is a continuous direction and contributes only ``c_i=0``
    to the discrete quotient.
    """
    if ncols < 0 or any(len(row) != ncols for row in rows):
        raise ValueError("Inconsistent integer matrix dimensions")
    work = [list(row) for row in rows]
    transform = [[int(i == j) for j in range(ncols)] for i in range(ncols)]
    height = len(work)
    for pivot in range(ncols):
        while True:
            if pivot >= height or work[pivot][pivot] == 0:
                swapped = False
                for row in range(pivot, height):
                    for column in range(pivot, ncols):
                        if work[row][column]:
                            if row != pivot:
                                work[pivot], work[row] = work[row], work[pivot]
                            if column != pivot:
                                for line in work:
                                    line[pivot], line[column] = line[column], line[pivot]
                                for line in transform:
                                    line[pivot], line[column] = line[column], line[pivot]
                            swapped = True
                            break
                    if swapped:
                        break
                if not swapped:
                    break
            leader = work[pivot][pivot]
            settled = True
            for row in range(pivot + 1, height):
                if work[row][pivot]:
                    factor = work[row][pivot] // leader
                    for column in range(ncols):
                        work[row][column] -= factor * work[pivot][column]
                    if work[row][pivot]:
                        work[pivot], work[row] = work[row], work[pivot]
                        settled = False
                        break
            if not settled:
                continue
            for column in range(pivot + 1, ncols):
                if work[pivot][column]:
                    factor = work[pivot][column] // leader
                    for line in work:
                        line[column] -= factor * line[pivot]
                    for line in transform:
                        line[column] -= factor * line[pivot]
                    if work[pivot][column]:
                        for line in work:
                            line[pivot], line[column] = line[column], line[pivot]
                        for line in transform:
                            line[pivot], line[column] = line[column], line[pivot]
                        settled = False
                        break
            if settled:
                break
    diagonal = tuple(abs(work[index][index]) if index < height else 0 for index in range(ncols))
    return diagonal, transform


def integer_kernel(rows, ncols: int) -> list[list[int]]:
    """Return a saturated Z-basis for the kernel of a rational matrix.

    Row denominator clearing preserves the kernel. The free columns of the
    unimodular column transform then generate every integer kernel vector;
    clearing denominators of a rational nullspace basis would not ensure this.
    """
    from fractions import Fraction
    from math import lcm

    integral = []
    for row in rows:
        fractions = [Fraction(v) for v in row]
        scale = lcm(*(v.denominator for v in fractions))
        integral.append(tuple(int(v * scale) for v in fractions))
    diagonal, transform = integer_diagonalize(tuple(integral), ncols)
    return [[row[column] for row in transform] for column, value in enumerate(diagonal) if value == 0]
