# Bärnighausen generator API

`data_generators.baernighausen.baernighausen_step(G, H)` returns embeddings
of space-group type H in G, in their cctbx reference settings. Two mechanisms
produce them.

**Representative search.** For each searched index the engine selects one
conventional representative, using the documented scoring policy and the
editorial choices that make it follow the International Tables. The index set
is `{1, 2, 3, 4, 5, 7, 9}`. Linear candidates are bounded
signed-permutation/Hermite bases plus the additional basis families in the
source. Origin candidates are the finite rational grid in
`_origin_shifts_nontrivial`; continuous origin families are not enumerated.
For example, Fm-3m → Im-3m has an embedding with `P = 2I`, of index 16,
outside these bounds.

**Explicit classes of maximal subgroups.** At every index at which H is a
maximal subgroup of G, all maximal subgroups of G are constructed explicitly
(`data_generators.subgroup_embedding`: maximal point-group subgroups, and
maximal invariant sublattices with every choice of translation cosets) and
partitioned into conjugacy classes under G: two subgroups are in the same
class exactly when one is the image of the other under an operation of G
(lattice translations included). The
record chosen by the representative search is the first class
(`conjugacy_class` 1). Every further class of subgroups of type H at that
index gets a record of its own, whose `(P, p)` is derived from the explicit
subgroup by matching it against the standard setting of H; it is not searched
for and does not depend on the candidate bounds. If the representative search
finds nothing for a maximal-subgroup relation, all classes are derived this
way, so a relation cannot silently disappear.

What the class records mean:

- Every maximal subgroup of G of type H and the given index is obtained from
  exactly one published record by conjugating the embedded subgroup with an
  element of G. For example, Pmmm → Pmm2 has three records (Pmm2, Pm2m and
  P2mm are three conjugacy classes under Pmmm), Pnma → P2₁/c has two
  (P2₁/n11 and P112₁/a), and Cmmm → Pmma has two, which differ by an exchange
  of a and b.
- Subgroups related only by an element of the affine normalizer of G that is
  not in G (another choice of axes or origin of G) are not conjugate under G.
  For a structure with a given cell they are different symmetry reductions
  with, in general, different Wyckoff splittings, so each has its own record.
- `n_conjugate_subgroups` is the number of subgroups in the conjugacy class of
  the listed one.
- The construction covers maximal subgroups at the indices 2, 3, 4, 5, 7
  and 9. Isomorphic maximal subgroups of higher prime index exist for every
  space group and are not enumerated.

At an index where H is a subgroup but not a maximal subgroup of G, the result
still holds the single representative found by the search, without class
fields. The standard and Hall publication generators retain only indices
present in the maximal-subgroup relation input, and fail if a relation has no
record.

Each returned record has `index`, `pmat`, `pvec`, and `wyckoff_splitting`, and
at maximal-subgroup indices `conjugacy_class` and `n_conjugate_subgroups`.
Records are ordered by index and then by
`conjugacy_class`. `pmat` and `pvec` contain exact rational strings. The
coordinate convention is

```
x_G = P x_H + p
x_H = P^-1 (x_G - p)
```

Thus the columns of P express the H basis vectors in the G basis. P can be
rational when the conventional cells have different centring. If `m_G` and
`m_H` are the numbers of full space-group operations in the respective
conventional cells, the subgroup index is `abs(det(P)) * m_G / m_H`.
It is not generally equal to the determinant or to the number of child
Wyckoff orbits.

Let `c_G`, `c_H` be the centring multiplicities. The translation-subgroup
index is `abs(det(P)) * c_G / c_H`; the point-group index is
`(m_G/c_G) / (m_H/c_H)`. Their product is the subgroup index.
`subgroup_type` is `t` when translations are preserved and point symmetry
is reduced, or `k` when point symmetry is preserved and translations are
reduced. For general subgroups that lose both, and identity embeddings,
the t/k metadata is omitted. A k-subgroup also carries `k_subtype` describing
loss of centring at fixed conventional cell (`loss_of_centering_translation`,
when P is integral unimodular and `c_H < c_G`) or an enlarged cell
(`enlarged_unit_cell`). In `baernighausen_step_hall`, `k_subtype` is evaluated
in the actual Hall settings (for instance, `146:R → 143` has `c_G = c_H = 1`
and `|det P| = 3`, so it is `enlarged_unit_cell`, whereas `146:H → 143` is
`loss_of_centering_translation`), and optional `from_setting_code` /
`to_setting_code` arguments select a specific ITA setting label on the three
dual-label origin-choice-1 settings of space group 68.

`wyckoff_splitting` maps a parent Wyckoff letter to a list of
`(child_letter, child_first_orbit, affine_3x4)` tuples. Each tuple represents
one distinct child orbit, including repeated occurrences of the same child
letter. The affine map acts on the **full coordinates** of the published
parent `first_orbit`, after substitution of its free parameters. It produces
a point on the published child representative branch. All affine coefficients
are `Fraction` values; their denominators are not restricted to 12. Apply
periodic wrapping for physical positions, while retaining the unwrapped
branch map for parameter relations.

The splitting algorithm partitions the complete symbolic parent orbit into
disjoint child-group orbits using exact rational arithmetic. It includes the
parent translation images required by the child cell, checks the total
multiplicity, and identifies each target branch in the same convention as
`symmetry_basics`. Hall transport recomputes this partition in the actual
Hall cells after transporting P and p; it does not repeat the subgroup search.
A valid generic splitting can merge or specialize when free parameters take
special values.

`affine_to_xyz_str(affine_3x4, var_names=('x', 'y', 'z'))` formats the map for
display. The variable names refer to parent coordinates, not independent
Wyckoff parameters. For example, with a parent representative `(0,y,z)`,
substitute `x=0` when interpreting the formatted map.

## Worked examples

All outputs below were produced by the current implementation. `pmat` and
`pvec` are exact rational strings; affine entries are `Fraction` values.

### Coordinate inheritance: I4/mmm (139) → P4/mmm (123), index 2

An Al atom sits on Wyckoff position `n` = `(0,y,z)` of I4/mmm with
y = 0.83, z = 0.23.

```python
from fractions import Fraction
from data_generators.baernighausen import baernighausen_step, affine_to_xyz_str

r = baernighausen_step(139, 123)[0]
print(r['index'], r['subgroup_type'], r['k_subtype'])
# 2 k loss_of_centering_translation
print(r['pmat'], r['pvec'])
# [['1', '0', '0'], ['0', '1', '0'], ['0', '0', '1']] ['0', '0', '0']

for h_letter, expr, affine in r['wyckoff_splitting']['n']:
    print(h_letter, expr, affine_to_xyz_str(affine))
# s x,0,z   -y,-x,-z
# t x,1/2,z -y+1/2,-x+1/2,-z+1/2
```

The variables in the formatted map are the full parent coordinates. Parent
`n` has x = 0 fixed, so substitute x = 0 and read off the child parameters:

| child | map | with x = 0 | wrapped result |
|-------|-----|------------|----------------|
| `s` = (x₁, 0, z₁) | `-y,-x,-z` | x₁ = −y, z₁ = −z | x₁ = 0.17, z₁ = 0.77 |
| `t` = (x₂, ½, z₂) | `-y+1/2,-x+1/2,-z+1/2` | x₂ = −y+½, z₂ = −z+½ | x₂ = 0.67, z₂ = 0.27 |

Applying the matrix directly gives the unwrapped point on the published child
branch; wrap only when a position inside the cell is needed:

```python
def apply_affine(affine, x_G):
    x = [Fraction(v) for v in x_G]
    return [sum(affine[i][j] * x[j] for j in range(3)) + affine[i][3] for i in range(3)]

for h_letter, expr, affine in r['wyckoff_splitting']['n']:
    x_H = apply_affine(affine, [0, Fraction(83, 100), Fraction(23, 100)])
    print(h_letter, [str(v) for v in x_H], [float(v % 1) for v in x_H])
# s ['-83/100', '0', '-23/100']   [0.17, 0.0, 0.77]
# t ['-33/100', '1/2', '27/100']  [0.67, 0.5, 0.27]
```

The child representative here differs from the one a naive
`(0, y, z) → (y, 0, z)` reading would give; both describe the same P4/mmm
orbit, and the map lands on the branch published in `symmetry_basics`.

### Splitting into different letters: Fm-3m (225) → Pm-3m (221), index 4

```python
r = baernighausen_step(225, 221)[0]
for h_letter, expr, affine in r['wyckoff_splitting']['a']:
    print(h_letter, expr, affine_to_xyz_str(affine))
# a 0,0,0     x,y,z
# c 1/2,1/2,0 z+1/2,y+1/2,-x
```

The four F-centred `a` sites (multiplicity 4) become one `a` and the three
`c` sites of Pm-3m (multiplicities 1 + 3).

### Repeated child letters: Pm-3m (221) → P4/mmm (123), index 3

When a parent orbit splits into several orbits of the same child position,
each gets its own map:

```python
r = baernighausen_step(221, 123)[0]          # index 3, t-subgroup
for h_letter, expr, affine in r['wyckoff_splitting']['n']:
    print(h_letter, affine_to_xyz_str(affine))
# u -x,-y,-z
# u -x,-z,-y
# u -y,-z,-x
```

Parent general position `n` (multiplicity 48) becomes three copies of the
general position `u` (multiplicity 16). The three maps correspond to the three
orientations of the tetragonal axis inside the cubic group. For a specific
atom exactly one of the three maps gives its own image; the other two give the
images of parent-equivalent atoms that are no longer related by P4/mmm.

### Enlarged cell with rational coefficients: I4/mmm (139) → P4/mmm (123), index 4

```python
r = [r for r in baernighausen_step(139, 123) if r['index'] == 4][0]
print(r['subgroup_type'], r['k_subtype'], r['pmat'])
# k enlarged_unit_cell [['1', '-1', '0'], ['1', '1', '0'], ['0', '0', '1']]
for h_letter, expr, affine in r['wyckoff_splitting']['n']:
    print(h_letter, expr, affine_to_xyz_str(affine))
# r x,x,z 1/2*x-1/2*y,-1/2*x-1/2*y,-z
# r x,x,z 1/2*x-1/2*y+1/2,-1/2*x-1/2*y+1/2,-z
# u x,y,z 1/2*x-1/2*y+1,-1/2*x-1/2*y+1/2,-z+1/2
```

The child cell is rotated by 45° and doubled, so coefficients of 1/2 appear
and translation entries are not restricted to multiples of 1/12. The 16 `n`
sites of the I cell (32 in the doubled child cell) split as 8 + 8 + 16.

### Several classes: Pnma (62) → P2₁/c (14), index 2

```python
for r in baernighausen_step(62, 14):
    print(r['conjugacy_class'], r['n_conjugate_subgroups'], r['pmat'], r['pvec'])
# 1 1 [['0', '1', '0'], ['-1', '0', '1'], ['0', '0', '1']] ['0', '0', '0']
# 2 1 [['0', '0', '1'], ['1', '0', '0'], ['0', '1', '0']] ['0', '0', '0']
```

The first record is the representative printed in the International Tables;
the second is the other P2₁/c subgroup of Pnma, which is not conjugate to the
first under Pnma.

## Editorial choices

`baernighausen_IT_editorial_choices.json` stores, for the triples where the
default choice of the representative search differs from the International
Tables, the explicit `(P, p)` of the tabulated representative
(`explicit_hints`). A hint is verified exactly and replaces the search for its
index, so it does not depend on how candidates are enumerated or scored. The
file is written by the outer repository's
`hintfiles/create_ITA_editorial_file.py`.

The loader still accepts the legacy `choice_ranks` form, in which an override
is a position in the sorted candidate list. `baernighausen_choice_pairs(G,H)`
is the maintenance API that exports that order; a rank is valid only for the
candidate order it was produced with. The candidate list is a bounded corpus,
not a classification of the infinite family of affine embeddings.
