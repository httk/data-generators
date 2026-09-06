# Bärnighausen generator API

`data_generators.baernighausen.baernighausen_step(G, H)` searches for
embeddings of space-group type H in G, in their cctbx reference settings. It
selects one conventional representative for each successful searched index,
using the documented scoring policy and explicit editorial choices. It does
not enumerate every subgroup conjugacy class or prove that an unreported
embedding does not exist.

The current index set is `{1, 2, 3, 4, 5, 7, 9}`. Linear candidates are bounded
signed-permutation/Hermite bases plus the additional basis families in the
source. Origin candidates are the finite rational grid in
`_origin_shifts_nontrivial`; continuous origin families are not enumerated.
An empty result means no embedding was found within this search. For example,
Fm-3m → Im-3m has an embedding with `P = 2I`, of index 16, outside these bounds.
The standard and Hall publication generators retain only indices present in
the maximal-subgroup relation input. Matching a type/index triple does not
constitute an enumeration of all maximal-subgroup conjugacy classes.

Each returned record has `index`, `pmat`, `pvec`, and `wyckoff_splitting`.
`pmat` and `pvec` contain exact rational strings. The coordinate convention is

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
loss of centring at fixed conventional volume or an enlarged cell.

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

`baernighausen_choice_pairs(G,H)` is the maintenance API for the deterministic
candidate order used by editorial ranks. Changing that order requires
rebuilding and validating the rank input. It is a bounded candidate corpus,
not a classification of the infinite family of affine embeddings.
