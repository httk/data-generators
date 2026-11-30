"""baernighausen_examples.py

Simple demonstration of baernighausen_step().

Usage:
    source .venv/bin/activate
    PYTHONPATH=src python baernighausen_examples.py

The subgroup classes are formed with the affine-normalizer cosets in
``data/affine_normalizer_cosets.json.gz``, so that file has to be built first
(``make data/affine_normalizer_cosets.json.gz``).
"""

from data_generators.baernighausen import baernighausen_step

SUBGROUP_TYPES = {"t": "translationengleiche (t)", "k": "klassengleiche (k)"}
K_SUBTYPES = {
    "loss_of_centering_translation": "centring translations lost, conventional cell kept",
    "enlarged_unit_cell": "enlarged conventional cell",
}


def describe_subgroup_type(record):
    """Text for the t/k classification; the identity and general subgroups have none."""
    subgroup_type = record.get("subgroup_type")
    if subgroup_type is None:
        if record["index"] == 1:
            return "none: the identity embedding H = G"
        return "none: general subgroup (translations and point symmetry are both reduced)"
    text = SUBGROUP_TYPES[subgroup_type]
    if record.get("k_subtype"):
        text += f", {K_SUBTYPES[record['k_subtype']]}"
    return text


def show(from_sg, to_sg, label=""):
    print(f"\n{'='*60}")
    print(f"  G = SG {from_sg}  →  H = SG {to_sg}  {label}")
    print(f"{'='*60}")

    results = baernighausen_step(from_sg, to_sg)

    if not results:
        print("  (no subgroup relationship found)")
        return

    for i, r in enumerate(results):
        print(f"\n  Transform #{i+1}")
        print(f"    index            : {r['index']}")
        print(f"    subgroup type    : {describe_subgroup_type(r)}")
        if 'conjugacy_class' in r:
            print(f"    subgroup class   : {r['conjugacy_class']}  ({r['n_conjugate_subgroups']} conjugate subgroups)")
        print(f"    transformation P : {r['pmat']}")
        print(f"    origin shift p   : {[str(v) for v in r['pvec']]}")
        print("    Wyckoff splitting:")
        for g_letter, h_list in sorted(r['wyckoff_splitting'].items()):
            pieces = ", ".join(f"{hl} ({expr})" for hl, expr, _affine in h_list)
            print(f"      G-{g_letter}  →  {pieces}")


# 1. Same space group — trivial identity embedding
show(123, 123, "(P4/mmm → P4/mmm, same SG)")

# 2. t-subgroup (translationengleiche): same lattice, reduced point symmetry
#    P4/mmm (123) is a supergroup of P4/m (83); index 2
show(123, 83, "(P4/mmm → P4/m, t-subgroup, index 2)")

# 3. t-subgroup: Pm-3m (221) → P4/mmm (123); index 3
show(221, 123, "(Pm-3m → P4/mmm, t-subgroup, index 3)")

# 4. k-subgroup (klassengleiche): same point group, primitive cell changes
#    Fm-3m (225) → Pm-3m (221) by removing F-centering; index 4
show(225, 221, "(Fm-3m → Pm-3m, k-subgroup, index 4)")

# 5. k-subgroup: I4/mmm (139) → P4/mmm (123); index 2
show(139, 123, "(I4/mmm → P4/mmm, k-subgroup, index 2)")

# 6. Two classes of maximal subgroups of the same type and index:
#    Pnma (62) has the index-2 subgroups P2_1/n11 and P112_1/a, both P2_1/c (14)
show(62, 14, "(Pnma → P2_1/c, two non-equivalent t-subgroups, index 2)")

# 7. Not a subgroup — returns empty list
show(225, 229, "(Fm-3m → Im-3m: no embedding within the searched bounds)")
