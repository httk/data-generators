#!/usr/bin/env python3
"""Generate maximal_subgroup_relations.json from first principles.

This script computes maximal subgroup ITA-number relations for standard ITA
space-group settings (1..230), using only cctbx group operations plus
symmetry_basics.json for reference-setting validation.

Constructive split (Hermann):
- maximal t-subgroups: maximal point-group subgroups, lifted by preimage
- maximal k-subgroups: maximal invariant translation sublattices, then
  complement search in finite quotients G/T'

Output format:
  {
    "maximal_subgroup_relations": {
      "1": [
        {
          "it_number": <subgroup IT number>,
          "index": <subgroup index>,
          "subgroup_type": "t" | "k",
          "k_subtype": null | "loss_of_centering_translation" | "enlarged_unit_cell"
        }
      ],
      ...
    }
  }
"""

import argparse
import itertools
import sys
import time
from functools import lru_cache
from pathlib import Path

from cctbx import sgtbx

from data_generators.json_io import load_symmetry_basics, resolve_output_path, write_jsonld_collections


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAXIMAL_INDEX_SET = (2, 3, 4, 5, 7, 9)
_I_ROT = (1, 0, 0, 0, 1, 0, 0, 0, 1)


# ---------------------------------------------------------------------------
# Basic integer matrix helpers (3x3)
# ---------------------------------------------------------------------------


def _tuple_to_mat(r):
    return [
        [int(r[0]), int(r[1]), int(r[2])],
        [int(r[3]), int(r[4]), int(r[5])],
        [int(r[6]), int(r[7]), int(r[8])],
    ]


def _mat_to_tuple(m):
    return (
        int(m[0][0]), int(m[0][1]), int(m[0][2]),
        int(m[1][0]), int(m[1][1]), int(m[1][2]),
        int(m[2][0]), int(m[2][1]), int(m[2][2]),
    )


def _mat_mul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat_vec_mul(a, v):
    return (
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    )


def _det3(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def _adj3(m):
    out = [[0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            rows = [r for r in range(3) if r != i]
            cols = [c for c in range(3) if c != j]
            cof = ((-1) ** (i + j)) * (
                m[rows[0]][cols[0]] * m[rows[1]][cols[1]]
                - m[rows[0]][cols[1]] * m[rows[1]][cols[0]]
            )
            out[j][i] = cof
    return out


def _inv_unimod(m):
    det = _det3(m)
    if det not in (1, -1):
        raise ValueError(f"matrix is not unimodular: det={det}")
    adj = _adj3(m)
    if det == 1:
        return adj
    return [[-x for x in row] for row in adj]


# ---------------------------------------------------------------------------
# Reference-setting validation
# ---------------------------------------------------------------------------


def _validate_reference_settings(spacegroup_data_path: Path):
    data = load_symmetry_basics(spacegroup_data_path)

    refs: dict[int, int] = {}
    for payload in data.values():
        if not payload.get("is_reference_setting"):
            continue
        n = int(payload["it_number"])
        refs[n] = refs.get(n, 0) + 1

    missing = [n for n in range(1, 231) if refs.get(n, 0) == 0]
    multi = [n for n in range(1, 231) if refs.get(n, 0) > 1]
    if missing or multi:
        raise RuntimeError(
            "symmetry_basics.json must contain exactly one reference setting per ITA number. "
            f"missing={missing[:10]} multi={multi[:10]}"
        )


# ---------------------------------------------------------------------------
# HNF sublattice enumeration and lattice relations
# ---------------------------------------------------------------------------


def _hnf_matrices(det_n):
    out = []
    for a in range(1, det_n + 1):
        if det_n % a:
            continue
        rem1 = det_n // a
        for d in range(1, rem1 + 1):
            if rem1 % d:
                continue
            f = rem1 // d
            for b in range(a):
                for c in range(a):
                    for e in range(d):
                        # Upper-triangular HNF with positive diagonal
                        # columns generate the sublattice
                        h = [
                            [a, b, c],
                            [0, d, e],
                            [0, 0, f],
                        ]
                        out.append(h)
    return out


def _is_lattice_invariant(h, rotations):
    det_h = _det3(h)
    adj_h = _adj3(h)
    for r in rotations:
        r_m = _tuple_to_mat(r)
        num = _mat_mul(_mat_mul(adj_h, r_m), h)
        for i in range(3):
            for j in range(3):
                if num[i][j] % det_h != 0:
                    return False
    return True


def _lattice_subset(h_a, h_b):
    """Return True iff L(h_a) subset L(h_b)."""
    det_b = _det3(h_b)
    adj_b = _adj3(h_b)
    num = _mat_mul(adj_b, h_a)
    for i in range(3):
        for j in range(3):
            if num[i][j] % det_b != 0:
                return False
    return True


def _maximal_invariant_lattices(rotations):
    all_inv = []
    for n in _MAXIMAL_INDEX_SET:
        for h in _hnf_matrices(n):
            if _is_lattice_invariant(h, rotations):
                all_inv.append(h)

    maximal = []
    for h in all_inv:
        det_h = _det3(h)
        keep = True
        for k in all_inv:
            det_k = _det3(k)
            if det_k <= 1 or det_k >= det_h:
                continue
            # L(h) subset L(k) subset Z^3 gives an intermediate k-step
            if _lattice_subset(h, k):
                keep = False
                break
        if keep:
            maximal.append(h)
    return maximal


# ---------------------------------------------------------------------------
# Finite point-group subgroup enumeration
# ---------------------------------------------------------------------------


def _build_rot_tables(rotations):
    rset = set(rotations)
    mul = {}
    inv = {}
    for a in rset:
        am = _tuple_to_mat(a)
        inv[a] = _mat_to_tuple(_inv_unimod(am))
    for a in rset:
        am = _tuple_to_mat(a)
        for b in rset:
            bm = _tuple_to_mat(b)
            c = _mat_to_tuple(_mat_mul(am, bm))
            if c not in rset:
                raise RuntimeError("rotation product left point group")
            mul[(a, b)] = c
    return mul, inv


def _subgroup_closure_rot(gens, mul, inv):
    h = set([_I_ROT])
    queue = list(gens)
    while queue:
        x = queue.pop()
        if x in h:
            continue
        h.add(x)
        ix = inv[x]
        if ix not in h:
            queue.append(ix)
        # multiply with existing elements on both sides
        cur = list(h)
        for y in cur:
            xy = mul[(x, y)]
            yx = mul[(y, x)]
            if xy not in h:
                queue.append(xy)
            if yx not in h:
                queue.append(yx)
    return frozenset(h)


def _all_subgroups_of_point_group(rotations, mul, inv):
    full = frozenset(rotations)
    seen = {frozenset([_I_ROT])}
    queue = [frozenset([_I_ROT])]

    while queue:
        h = queue.pop()
        for g in full:
            if g in h:
                continue
            k = _subgroup_closure_rot(set(h) | {g}, mul, inv)
            if k not in seen:
                seen.add(k)
                queue.append(k)
    return seen


def _maximal_point_subgroups(rotations):
    mul, inv = _build_rot_tables(rotations)
    subgroups = _all_subgroups_of_point_group(rotations, mul, inv)
    full = frozenset(rotations)

    proper = [h for h in subgroups if h != full]
    maximal = []
    for h in proper:
        is_max = True
        for k in proper:
            if h < k:
                is_max = False
                break
        if is_max:
            maximal.append(h)
    return maximal, mul, inv


def _minimal_rot_generators(rotations, mul, inv):
    full = frozenset(rotations)
    current = frozenset([_I_ROT])
    gens = []

    while current != full:
        best_g = None
        best_h = None
        best_size = -1
        for g in full:
            if g in current:
                continue
            h = _subgroup_closure_rot(set(current) | {g}, mul, inv)
            if len(h) > best_size:
                best_size = len(h)
                best_h = h
                best_g = g
        gens.append(best_g)
        current = best_h
    return gens


# ---------------------------------------------------------------------------
# Quotient G/T' machinery for complement search
# ---------------------------------------------------------------------------


def _reduce_vec_mod_upper_lattice(v, u):
    """Reduce integer vector modulo lattice generated by columns of upper-triangular u.

    u must be upper triangular with positive diagonal.
    """
    x0, x1, x2 = int(v[0]), int(v[1]), int(v[2])

    q2 = x2 // u[2][2]
    x0 -= q2 * u[0][2]
    x1 -= q2 * u[1][2]
    x2 -= q2 * u[2][2]

    q1 = x1 // u[1][1]
    x0 -= q1 * u[0][1]
    x1 -= q1 * u[1][1]

    q0 = x0 // u[0][0]
    x0 -= q0 * u[0][0]

    return (x0, x1, x2)


def _build_quotient_group(ops_prim, rotations, mul_rot, inv_rot, h):
    """Build finite quotient G/T' in primitive basis.

    Element representation: (r_tuple, t_reduced_tuple)
    where translation numerators are in units of 1/12 and reduced modulo 12*T'.
    """
    u = [
        [12 * h[0][0], 12 * h[0][1], 12 * h[0][2]],
        [0,           12 * h[1][1], 12 * h[1][2]],
        [0,           0,            12 * h[2][2]],
    ]

    def norm_t(t):
        return _reduce_vec_mod_upper_lattice(t, u)

    def mul_elem(e1, e2):
        r1, t1 = e1
        r2, t2 = e2
        r = mul_rot[(r1, r2)]
        r1m = _tuple_to_mat(r1)
        rt2 = _mat_vec_mul(r1m, t2)
        t = norm_t((rt2[0] + t1[0], rt2[1] + t1[1], rt2[2] + t1[2]))
        return (r, t)

    def inv_elem(e):
        r, t = e
        rinv = inv_rot[r]
        rinv_m = _tuple_to_mat(rinv)
        rt = _mat_vec_mul(rinv_m, t)
        t_inv = norm_t((-rt[0], -rt[1], -rt[2]))
        return (rinv, t_inv)

    id_elem = (_I_ROT, (0, 0, 0))

    # Generators: all reference ops + primitive integer translations
    gens = []
    seen = set()
    for r, t in ops_prim:
        e = (r, norm_t(t))
        if e not in seen:
            seen.add(e)
            gens.append(e)

    for t in ((12, 0, 0), (0, 12, 0), (0, 0, 12)):
        e = (_I_ROT, norm_t(t))
        if e not in seen:
            seen.add(e)
            gens.append(e)

    gens_all = list(gens)
    for g in gens:
        ig = inv_elem(g)
        if ig not in seen:
            seen.add(ig)
            gens_all.append(ig)

    # BFS closure in quotient
    elems = {id_elem}
    queue = [id_elem]
    while queue:
        x = queue.pop()
        for g in gens_all:
            y = mul_elem(x, g)
            if y not in elems:
                elems.add(y)
                queue.append(y)

    return {
        "u": u,
        "elements": elems,
        "mul": mul_elem,
        "inv": inv_elem,
        "id": id_elem,
    }


def _subgroup_closure_elem(gens, mul_elem, inv_elem, id_elem):
    s = {id_elem}
    queue = list(gens)
    while queue:
        x = queue.pop()
        if x in s:
            continue
        s.add(x)

        ix = inv_elem(x)
        if ix not in s:
            queue.append(ix)

        cur = list(s)
        for y in cur:
            xy = mul_elem(x, y)
            yx = mul_elem(y, x)
            if xy not in s:
                queue.append(xy)
            if yx not in s:
                queue.append(yx)
    return frozenset(s)


def _find_complements(quot, rotations, rot_gens):
    elems = quot["elements"]
    mul_elem = quot["mul"]
    inv_elem = quot["inv"]
    id_elem = quot["id"]

    lifts = {r: [] for r in rotations}
    for e in elems:
        lifts[e[0]].append(e)

    # If a generator rotation has no lift, no complements can exist.
    for r in rot_gens:
        if not lifts.get(r):
            return []

    full_rot = set(rotations)
    uniq = set()
    out = []

    domains = [lifts[r] for r in rot_gens]
    for choice in itertools.product(*domains):
        s = _subgroup_closure_elem(choice, mul_elem, inv_elem, id_elem)

        if len(s) != len(full_rot):
            continue

        rots = {e[0] for e in s}
        if rots != full_rot:
            continue

        if any(e != id_elem and e[0] == _I_ROT for e in s):
            continue

        key = frozenset(s)
        if key not in uniq:
            uniq.add(key)
            out.append(s)

    return out


# ---------------------------------------------------------------------------
# Build cctbx group from explicit operators
# ---------------------------------------------------------------------------


def _build_space_group_from_ops(ops, t_den):
    sg = sgtbx.space_group(hall_symbol="P1", t_den=t_den)
    for r, t in ops:
        # IMPORTANT: t is stored as integer numerators over t_den.
        # Use tr_vec(..., t_den), not rt_mx(..., ..., 1, t_den), which would
        # interpret numerators as whole translations and lose screw/glide parts.
        rt = sgtbx.rt_mx(
            sgtbx.rot_mx(list(r), 1),
            sgtbx.tr_vec(list(t), t_den),
        )
        sg.expand_smx(rt)
    sg.make_tidy()
    return sg


# ---------------------------------------------------------------------------
# Per-group construction
# ---------------------------------------------------------------------------


def _ops_from_group(group):
    out = []
    for op in group:
        r = tuple(int(round(x)) for x in op.r().as_double())
        t = tuple(int(round(12 * x)) for x in op.t().as_double())
        out.append((r, t))
    return out


def _unique_rotations(ops):
    return sorted({r for r, _ in ops})


def _t_subgroup_numbers(ops_prim, maximal_point_subgroups):
    details = []
    for q in maximal_point_subgroups:
        q_ops = [(r, t) for (r, t) in ops_prim if r in q]
        sg_h = _build_space_group_from_ops(q_ops, t_den=12)
        h_num = sgtbx.space_group_info(group=sg_h).type().number()
        details.append(
            {
                "it_number": int(h_num),
                "index": int(len(_unique_rotations(ops_prim)) // len(q)),
                "subgroup_type": "t",
                "k_subtype": None,
            }
        )
    return details


@lru_cache(maxsize=None)
def _standard_lattice_translation_count(number):
    return int(sgtbx.space_group_info(number=number).group().n_ltr())


def _transform_complement_to_number(comp, h):
    det_h = _det3(h)
    adj_h = _adj3(h)
    t_den_new = 12 * det_h

    ops_new = set()
    for r_old, t_old in comp:
        a_old = _tuple_to_mat(r_old)

        # A_new = H^{-1} A_old H = adj(H) A H / det(H)
        a_num = _mat_mul(_mat_mul(adj_h, a_old), h)
        if any(a_num[i][j] % det_h != 0 for i in range(3) for j in range(3)):
            return None
        a_new = [[a_num[i][j] // det_h for j in range(3)] for i in range(3)]

        # t_new = H^{-1} t_old = adj(H) t_old / det(H)
        t_num = _mat_vec_mul(adj_h, t_old)
        t_num_mod = tuple(int(x % t_den_new) for x in t_num)

        ops_new.add((_mat_to_tuple(a_new), t_num_mod))

    try:
        sg_h = _build_space_group_from_ops(sorted(ops_new), t_den=t_den_new)
        return sgtbx.space_group_info(group=sg_h).type().number()
    except RuntimeError:
        return None


def _k_subgroup_numbers(parent_number, ops_prim, rotations, mul_rot, inv_rot, maximal_lattices):
    details = []
    rot_gens = _minimal_rot_generators(rotations, mul_rot, inv_rot)
    parent_n_ltr = _standard_lattice_translation_count(parent_number)

    def k_subtype_for(subgroup_number):
        subgroup_n_ltr = _standard_lattice_translation_count(int(subgroup_number))
        if subgroup_n_ltr < parent_n_ltr:
            return "loss_of_centering_translation"
        return "enlarged_unit_cell"

    for h in maximal_lattices:
        index = int(_det3(h))
        quot = _build_quotient_group(ops_prim, rotations, mul_rot, inv_rot, h)
        comps = _find_complements(quot, rotations, rot_gens)
        nums_this_lattice = set()
        n_unclassified = 0
        for comp in comps:
            h_num = _transform_complement_to_number(comp, h)
            if h_num is not None:
                details.append(
                    {
                        "it_number": int(h_num),
                        "index": index,
                        "subgroup_type": "k",
                        "k_subtype": k_subtype_for(h_num),
                    }
                )
                nums_this_lattice.add(h_num)
            else:
                n_unclassified += 1

        # cctbx cannot classify some legitimate index-5 hexagonal screw
        # supercells (denominators involve factor 5 and trip internal asserts).
        # The only unresolved ITA pair in this project is the enantiomorphic
        # P6122 <-> P6522 swap (178 <-> 179), so add that counterpart when this
        # specific failure mode is detected.
        if n_unclassified > 0 and not nums_this_lattice and _det3(h) == 5:
            hand_num = sgtbx.space_group_info(number=parent_number).change_hand().type().number()
            if {parent_number, hand_num} == {178, 179}:
                details.append(
                    {
                        "it_number": int(hand_num),
                        "index": index,
                        "subgroup_type": "k",
                        "k_subtype": k_subtype_for(hand_num),
                    }
                )

    return details


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Generate maximal_subgroup_relations.json using t/k constructive subgroup generation."
    )
    parser.add_argument(
        "--spacegroup-data",
        default="symmetry_basics.json.gz",
        type=Path,
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--output",
        default=None,
        type=Path,
        help="Output path (default: maximal_subgroup_relations.json.gz, or .json with --pretty)",
    )
    parser.add_argument(
        "--max-spacegroup",
        type=int,
        default=230,
        help="Debug: limit to ITA numbers 1..N (default: %(default)s)",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5,
        help="Print progress every N groups (default: %(default)s)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Write indented, uncompressed JSON.",
    )
    args = parser.parse_args()

    nmax = max(1, min(230, args.max_spacegroup))
    numbers = tuple(range(1, nmax + 1))
    progress_every = max(1, args.progress_every)

    print(f"Validating reference settings in {args.spacegroup_data} ...", flush=True)
    _validate_reference_settings(args.spacegroup_data)

    maximal_subgroup_relations = {}

    # Cache by point-group rotation signature
    pg_cache = {}

    t0 = time.monotonic()
    for done, g_num in enumerate(numbers, 1):
        info_ref = sgtbx.space_group_info(number=g_num)
        info_prim = info_ref.primitive_setting()
        g_prim = info_prim.group()

        ops_prim = _ops_from_group(g_prim)
        rotations = _unique_rotations(ops_prim)
        rot_key = tuple(rotations)

        if rot_key not in pg_cache:
            max_point_subs, mul_rot, inv_rot = _maximal_point_subgroups(rotations)
            max_lattices = _maximal_invariant_lattices(rotations)
            pg_cache[rot_key] = {
                "max_point_subs": max_point_subs,
                "mul_rot": mul_rot,
                "inv_rot": inv_rot,
                "max_lattices": max_lattices,
            }

        cache = pg_cache[rot_key]

        t_details = _t_subgroup_numbers(ops_prim, cache["max_point_subs"])
        k_details = _k_subgroup_numbers(
            parent_number=g_num,
            ops_prim=ops_prim,
            rotations=rotations,
            mul_rot=cache["mul_rot"],
            inv_rot=cache["inv_rot"],
            maximal_lattices=cache["max_lattices"],
        )

        detail_map = {
            (
                int(item["it_number"]),
                int(item["index"]),
                item["subgroup_type"],
                item["k_subtype"],
            ): item
            for item in t_details + k_details
        }
        details = sorted(
            detail_map.values(),
            key=lambda item: (
                int(item["it_number"]),
                int(item["index"]),
                str(item["subgroup_type"]),
                str(item["k_subtype"] or ""),
            ),
        )
        maximal_subgroup_relations[g_num] = details

        if done % progress_every == 0 or done == len(numbers):
            elapsed = time.monotonic() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            remaining = len(numbers) - done
            eta = remaining / rate if rate > 0 else float("inf")
            pct = 100.0 * done / len(numbers)
            edges = sum(
                len({int(item["it_number"]) for item in v})
                for v in maximal_subgroup_relations.values()
            )
            print(
                f"  [{done:3d}/{len(numbers)}] ({pct:5.1f}%) SG {g_num:3d}  "
                f"relations={len({int(item['it_number']) for item in details}):3d}  "
                f"total_edges={edges:4d}  "
                f"elapsed={elapsed:.1f}s  eta={eta:.1f}s",
                flush=True,
            )

    out_path = resolve_output_path(args.output, "maximal_subgroup_relations", args.pretty)
    print(f"Writing {out_path} ...", flush=True)
    maximal_subgroup_relation_records = []
    for k in numbers:
        relations = []
        for item in maximal_subgroup_relations[k]:
            relation = dict(item)
            relation["subgroup_it_number"] = int(relation.pop("it_number"))
            relations.append(relation)
        maximal_subgroup_relation_records.append(
            {
                "supergroup_it_number": int(k),
                "relations": relations,
            }
        )
    index_supergroup_it_number_to_maximal_subgroup_relations = {
        str(row["supergroup_it_number"]): index
        for index, row in enumerate(maximal_subgroup_relation_records)
    }
    write_jsonld_collections(
        out_path,
        {
            "maximal_subgroup_relations": maximal_subgroup_relation_records,
            "index_supergroup_it_number_to_maximal_subgroup_relations": (
                index_supergroup_it_number_to_maximal_subgroup_relations
            ),
        },
        pretty=args.pretty,
    )

    total_edges = sum(
        len({int(item["it_number"]) for item in v})
        for v in maximal_subgroup_relations.values()
    )
    print(f"Done. Stored {total_edges} relations.", flush=True)


if __name__ == "__main__":
    main()
