# barnighausen.py — API reference

## Overview

`barnighausen_step(from_sg, to_sg)` computes one step of a Bärnighausen tree:
given two ITA space group numbers (G = supergroup, H = subgroup), it returns all
**minimal** affine transformations that embed H as a subgroup of G, together with
the Wyckoff position splitting table and coordinate-mapping affine matrices for
each transformation.

"Minimal" means det(P) is the smallest positive integer for which a valid
embedding exists.  The function searches indices 1, 2, 3, 4, 6, 8.

```python
from barnighausen import barnighausen_step, affine_to_xyz_str

results = barnighausen_step(from_sg, to_sg)   # list of dicts, or []
```

---

## Return value

Returns a `list[dict]`.  Returns `[]` if H is not a subgroup of G.  Returns a
single dict with the identity transform when `from_sg == to_sg`.

This is the low-level mathematical API. The generated Hall-keyed dataset
`barnighausen_hall.json` intentionally omits exact self-pairs
(`from_hall == to_hall`); those same-Hall equivalences are meant to be covered
by the commensurator and Euclidean-normalizer datasets instead.

Each dict has four keys:

```
{
    "index"               : int,
    "transformation_matrix": list[list[int]],   # 3×3 integer P
    "origin_shift"        : list[Fraction],     # 3-vector p
    "wyckoff_splitting"   : dict,
}
```

### `index`

`[G:H] = order(G) / order(H) = det(P)`.  The number of H-orbits that each
G-orbit splits into (for t-subgroups, this equals the ratio of point-group
orders; for k-subgroups, it equals the ratio of unit-cell volumes).

### `transformation_matrix`  (P)

A 3×3 integer matrix.  Converts H basis vectors to G basis vectors:

```
a_H = P[0][0]*a_G + P[0][1]*b_G + P[0][2]*c_G
b_H = P[1][0]*a_G + ...
c_H = ...
```

For t-subgroups P is typically a signed permutation matrix (det = 1).
For k-subgroups det(P) = index > 1 (the H cell is larger than G).

### `origin_shift`  (p)

A list of three `fractions.Fraction` values giving the origin of the H setting
expressed in G fractional coordinates.  The coordinate transformation is:

```
x_H = P_inv · (x_G − p)
x_G = P · x_H + p
```

All entries have denominators dividing 12 (i.e. multiples of 1/12).

### `wyckoff_splitting`

```python
{
    "<G-WP-letter>": [
        ("<H-WP-letter>", "<H-first-orbit-xyz>", affine_3x4),
        ...
    ],
    ...
}
```

The dict maps every G Wyckoff-position letter to a list of 3-tuples describing
which H Wyckoff positions its orbit maps into.

**One entry per H-orbit.**  If a G-WP of multiplicity m_G splits into k copies
of an H-WP of multiplicity m_H (i.e. k = m_G · index / m_H / n_G_images), the
list contains k separate entries — one per distinct H-orbit — each with its own
affine matrix.

Example (I4/mmm → P4/mmm, G-WP 'o' mult=32, H-WP 'u' mult=16, index=2):
```python
"o": [("u", "x,y,z", <affine1>), ("u", "x,y,z", <affine2>)]
```

#### `H-first-orbit-xyz`

The `first_orbit` string for the matched H Wyckoff position in H's conventional
setting (sourced from `symmetry_basics.json` via `simplify_wyckoff`).
Examples: `"0,0,0"`, `"x,0,z"`, `"x,y,z"`.

#### `affine_3x4`

A `list[list[fractions.Fraction]]` of shape 3×4.  It encodes the affine map:

```
x_H_canonical = M[:, :3] @ x_G + M[:, 3]   (each component mod 1)
```

where `x_G` is the G-WP `first_orbit` position with **concrete numerical values
substituted** for its free parameters, and `x_H_canonical` is the canonical
H-WP orbit representative (the fixed point of the H-WP's `special_op`).

The last column (index 3) is the translation; all entries are exact `Fraction`
values with denominators dividing 12.

The map decomposes as:

```
x_H_canonical = R_H · P_inv · (R_G · x_G + t_G_eff − p) + t_H   (mod 1)
```

where `(R_G, t_G_eff)` is the G-symmetry operation that maps the G-WP
representative to the relevant orbit position (including any G-lattice-image
shift for k-subgroups), and `(R_H, t_H)` is the H-symmetry operation that
further maps that position to the canonical H-WP form.

---

## Public helper: `affine_to_xyz_str`

```python
affine_to_xyz_str(affine_3x4, var_names=('x', 'y', 'z')) -> str
```

Formats the 3×4 affine matrix as a human-readable `"expr_x,expr_y,expr_z"`
string using the given variable names.

```python
from barnighausen import affine_to_xyz_str

affine_to_xyz_str(affine)
# e.g. '-y+1/2,x+1/2,z+1/2'
```

The variables correspond to the **full** G-WP fractional coordinates (x, y, z),
including any coordinates that are fixed by the G-WP's site symmetry.
Substitute fixed values (e.g. x=0 for a G-WP with first_orbit `"0,y,z"`) to
read off the free-parameter mapping.

---

## Worked example: coordinate inheritance

**Setup:** Al atom in I4/mmm (SG 139), Wyckoff site `n` = `(0, y, z)` with
y = 0.83, z = 0.23.  Bärnighausen step to P4/mmm (SG 123).

```python
results = barnighausen_step(139, 123)
r = results[0]

print(r['index'])                        # 2
print(r['transformation_matrix'])        # [[1,0,0],[0,1,0],[0,0,1]]
print([str(v) for v in r['origin_shift']])  # ['0', '0', '0']

for h_letter, expr, affine in r['wyckoff_splitting']['n']:
    print(h_letter, expr, affine_to_xyz_str(affine))
# s  x,0,z    -y,x,z
# t  x,1/2,z  -y+1/2,x+1/2,z+1/2
```

**Reading the maps** (G-WP 'n' has x=0 fixed, free params y and z):

| H-WP | `affine_to_xyz_str` | substitute x=0 | result |
|------|---------------------|----------------|--------|
| `s` = (x₁, 0, z₁) | `-y, x, z` | x₁ = −y, y=0, z₁ = z | x₁ = 1−0.83 = **0.17**, z₁ = **0.23** |
| `t` = (x₂, ½, z₂) | `-y+1/2, x+1/2, z+1/2` | x₂ = −y+½, y=½, z₂ = z+½ | x₂ = 1−0.83+0.5 mod 1 = **0.67**, z₂ = **0.73** |

**Applying the matrix directly** (using exact arithmetic):

```python
from fractions import Fraction

def apply_affine(affine, x_G):
    x = [Fraction(v) for v in x_G]
    return [(sum(affine[i][j]*x[j] for j in range(3)) + affine[i][3]) % 1
            for i in range(3)]

for h_letter, expr, affine in r['wyckoff_splitting']['n']:
    x_H = apply_affine(affine, [0, Fraction(83,100), Fraction(23,100)])
    print(h_letter, [float(v) for v in x_H])
# s  [0.17, 0.0, 0.23]
# t  [0.67, 0.5, 0.73]
```

---

## Multi-orbit example

When a G-WP splits into **k > 1** copies of the same H-WP (because index > 1
and the H-WP multiplicity is smaller than the G-WP multiplicity), each copy
gets its own distinct affine matrix:

```python
# Pm-3m (221) → P4/mmm (123), index 3
# G general position 'n' (mult 48) → 3 × H general position 'u' (mult 16)

r = barnighausen_step(221, 123)[0]
for h_letter, expr, affine in r['wyckoff_splitting']['n']:
    print(affine_to_xyz_str(affine))
# x,y,z
# x,-z,y
# x,z,-y
```

The three maps correspond to the three orientations of the tetragonal subgroup
within the cubic supergroup.  For a specific atom at G-position (x₀, y₀, z₀),
exactly **one** of these maps will produce the (x₀, y₀, z₀) P4/mmm atom; the
other two maps produce the positions of symmetry-equivalent atoms in the G-orbit
that are no longer related by H-symmetry.

---

## Algorithm notes

### Subgroup search

For each candidate determinant n ∈ {1, 2, 3, 4, 6, 8}:

- **n = 1 (t-subgroups):** candidate P matrices are the 24 signed permutation
  matrices with det = +1 (the Oh crystallographic point group).
- **n > 1 (k-subgroups):** candidate P matrices are formed from all Hermite
  Normal Forms with det = n, pre-multiplied by the 24 signed permutation matrices.

For each candidate P, a lattice-compatibility pre-filter checks that P maps
every H-centering vector into the G-centering lattice.  Surviving candidates are
then checked via integer-arithmetic (numpy int64) subgroup verification.

The search stops at the smallest n for which any valid (P, p) pair is found.

### Deduplication

Two P matrices in the same G-rotation orbit (Q·P for Q ∈ point group of G)
produce identical Wyckoff splittings.  Only one representative per orbit is
computed.  A final deduplication pass removes transforms with identical splitting
signatures.

### Wyckoff identification

Each G-orbit position is mapped to H-coords via `x_H = P_inv · (x_G − p)`,
then its H-Wyckoff position is identified by finding the (unique) H-WP whose
`special_op` has `x_H` as a fixed point (up to H-orbit equivalence).  The
search proceeds from the most special (lowest multiplicity) to the general
position.

---

## Limitations

- Indices 5, 7 and values > 8 are not searched.
- Non-trivial origin shifts are tried only for P matrices that pass the
  rotation-integrality pre-filter; a small set of standard shifts
  (multiples of ¼, ⅓, ½, ¾, ⅔ along each axis and two-axis combinations) is
  used.  Unusual settings requiring other origin shifts may be missed.
- The affine maps are determined numerically (float orbit positions + snapping);
  rounding errors could in principle cause misidentification for atypical WPs.
