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
    rows = [list(row) for row in generators]
    for column in range(3):
        pivot = next((i for i in range(column, len(rows)) if rows[i][column]), None)
        if pivot is None:
            raise ValueError("translation lattice does not have rank three")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for i in range(column + 1, len(rows)):
            if not rows[i][column]:
                continue
            first, second = rows[column], rows[i]
            divisor, left, right = extended_gcd(first[column], second[column])
            rows[column] = [left * first[k] + right * second[k] for k in range(3)]
            rows[i] = [
                (second[column] // divisor) * first[k] - (first[column] // divisor) * second[k] for k in range(3)
            ]
        if rows[column][column] < 0:
            rows[column] = [-value for value in rows[column]]
    return rows[:3]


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


def rational_lattice_basis(generators):
    """Return the canonical row Hermite basis of a full-rank rational lattice."""
    from fractions import Fraction
    from math import lcm

    rows = [[Fraction(value) for value in row] for row in generators]
    denominator = lcm(*(value.denominator for row in rows for value in row))
    basis = lattice_basis([tuple(int(value * denominator) for value in row) for row in rows])
    for column in range(3):
        for row in range(column):
            quotient = basis[row][column] // basis[column][column]
            basis[row] = [basis[row][k] - quotient * basis[column][k] for k in range(3)]
    return tuple(tuple(Fraction(value, denominator) for value in row) for row in basis)


def reduce_mod_lattice(vector, basis):
    """Reduce a vector modulo a row Hermite lattice basis exactly."""
    reduced = list(vector)
    for row in range(3):
        quotient = reduced[row] // basis[row][row]
        reduced = [reduced[k] - quotient * basis[row][k] for k in range(3)]
    return tuple(reduced)


def rational_combination(vector, basis):
    """Coefficients ``c`` with ``vector = sum_k c[k] * basis[k]``, or ``None``.

    ``basis`` must be linearly independent (the result is then unique). Exact
    rational arithmetic; an empty basis represents only the zero vector.
    """
    from fractions import Fraction

    target = [Fraction(value) for value in vector]
    rows = [[Fraction(value) for value in row] for row in basis]
    n = len(rows)
    # Solve sum_k c[k] rows[k][j] = target[j]: one equation per component j.
    augmented = [[rows[k][j] for k in range(n)] + [target[j]] for j in range(len(target))]
    rank = 0
    for col in range(n):
        pivot = next((i for i in range(rank, len(augmented)) if augmented[i][col] != 0), None)
        if pivot is None:
            raise ValueError("basis vectors are linearly dependent")
        augmented[rank], augmented[pivot] = augmented[pivot], augmented[rank]
        lead = augmented[rank][col]
        augmented[rank] = [value / lead for value in augmented[rank]]
        for i in range(len(augmented)):
            if i != rank and augmented[i][col] != 0:
                factor = augmented[i][col]
                augmented[i] = [u - factor * v for u, v in zip(augmented[i], augmented[rank])]
        rank += 1
    if any(row[n] != 0 for row in augmented[rank:]):
        return None
    return [augmented[k][n] for k in range(n)]
