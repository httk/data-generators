#!/usr/bin/env python3
"""Generate maximal_subgroup_relations.json from first principles.

This script computes maximal subgroup ITA-number relations for standard ITA
space-group settings (1..230), using only cctbx group operations plus
symmetry_basics.json for reference-setting validation.

Constructive split (Hermann):
- maximal t-subgroups: maximal point-group subgroups, lifted by preimage
- maximal k-subgroups: maximal invariant translation sublattices, then
  complement search in finite quotients G/T'

The explicit construction lives in ``subgroup_embedding.py``.  Every
constructed subgroup is assigned a space-group type; a subgroup that cannot be
classified raises an error instead of being dropped, so the table cannot lose
relations silently.

Maximal k-subgroups are enumerated for the indices 2, 3, 4, 5, 7 and 9
(``subgroup_embedding.MAXIMAL_K_INDICES``).  Isomorphic maximal subgroups of
higher prime index exist for every space group and are outside this table.

Output format:
  {
    "maximal_subgroup_relations": {
      "1": [
        {
          "it_number": <subgroup IT number>,
          "index": <subgroup index>,
          "subgroup_type": "t" | "k",
          "k_subtype": null | "loss_of_centering_translation" | "enlarged_unit_cell",
          "n_subgroup_conjugacy_classes": <number of conjugacy classes of such subgroups>
        }
      ],
      ...
    }
  }
"""

import argparse
import multiprocessing as mp
import os
import time
from functools import lru_cache
from pathlib import Path

from cctbx import sgtbx

from data_generators.json_io import (
    load_symmetry_basics,
    resolve_output_path,
    write_jsonld_collections,
)
from data_generators.subgroup_embedding import (
    MAXIMAL_K_INDICES,
    ParentGroup,
    classify_subgroup,
    conjugation_orbits,
    subgroup_index,
    subgroup_kind,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MAXIMAL_INDEX_SET = MAXIMAL_K_INDICES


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
# Per-group construction
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _standard_lattice_translation_count(number):
    return int(sgtbx.space_group_info(number=number).group().n_ltr())


def _k_subtype(parent_number, subgroup_number, index):
    """Distinguish loss of centring translations (ITA IIa) from an enlarged conventional cell (IIb).

    Both groups are taken in their standard settings.  The point groups of a
    klassengleiche pair agree, so the ratio of the conventional cell volumes is
    ``index * n_ltr(H) / n_ltr(G)``: the subgroup keeps the conventional cell
    and only loses centring translations exactly when that ratio is 1.
    """
    parent_n_ltr = _standard_lattice_translation_count(int(parent_number))
    subgroup_n_ltr = _standard_lattice_translation_count(int(subgroup_number))
    if int(index) * subgroup_n_ltr == parent_n_ltr:
        return "loss_of_centering_translation"
    return "enlarged_unit_cell"


def maximal_subgroup_relation_details(parent_number):
    """Return the sorted maximal-subgroup relations of one space-group type.

    All maximal subgroups are constructed explicitly, grouped into conjugacy
    classes under the parent group, and one representative per class is
    classified (the type is a class invariant).  The conjugation step also
    checks that the enumeration is closed under conjugation by the parent.

    Each relation carries ``n_subgroup_conjugacy_classes``, the number of
    conjugacy classes (under the parent group) of maximal subgroups of that
    type and index.  It equals the number of Bärnighausen records published
    for the relation.
    """
    parent = ParentGroup.from_it_number(int(parent_number))
    subgroups = parent.maximal_subgroups(_MAXIMAL_INDEX_SET)
    labels = conjugation_orbits(subgroups, parent.conjugation_generators())
    relation_of_class: dict[int, tuple[int, int, str, str | None]] = {}
    for label, subgroup in zip(labels, subgroups):
        if label in relation_of_class:
            continue
        # classify_subgroup raises if the subgroup cannot be classified.
        number = int(classify_subgroup(subgroup))
        kind = subgroup_kind(parent.as_subgroup, subgroup)
        if kind not in ("t", "k"):
            raise RuntimeError(f"SG {parent_number}: maximal subgroup is neither translationengleich nor klassengleich")
        index = int(subgroup_index(parent.as_subgroup, subgroup))
        relation_of_class[label] = (
            number,
            index,
            kind,
            _k_subtype(parent_number, number, index) if kind == "k" else None,
        )
    n_classes: dict[tuple[int, int, str, str | None], int] = {}
    for relation in relation_of_class.values():
        n_classes[relation] = n_classes.get(relation, 0) + 1
    return [
        {
            "it_number": number,
            "index": index,
            "subgroup_type": kind,
            "k_subtype": k_subtype,
            "n_subgroup_conjugacy_classes": n_classes[(number, index, kind, k_subtype)],
        }
        for number, index, kind, k_subtype in sorted(
            n_classes, key=lambda item: (item[0], item[1], item[2], item[3] or "")
        )
    ]


def _worker(parent_number):
    return parent_number, maximal_subgroup_relation_details(parent_number)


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
        "--it-number",
        action="append",
        type=int,
        default=[],
        help="Debug: restrict to this supergroup ITA number (repeatable)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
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
    numbers = tuple(n for n in range(1, nmax + 1) if not args.it_number or n in set(args.it_number))
    progress_every = max(1, args.progress_every)
    workers = max(1, min(int(args.workers), len(numbers)))

    print(f"Validating reference settings in {args.spacegroup_data} ...", flush=True)
    _validate_reference_settings(args.spacegroup_data)

    maximal_subgroup_relations = {}

    t0 = time.monotonic()
    pool = mp.Pool(processes=workers) if workers > 1 else None
    try:
        # imap (ordered) keeps progress output and result order independent of worker timing.
        iterator = pool.imap(_worker, numbers) if pool is not None else map(_worker, numbers)
        for done, (g_num, details) in enumerate(iterator, 1):
            maximal_subgroup_relations[g_num] = details
            if done % progress_every == 0 or done == len(numbers):
                elapsed = time.monotonic() - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                remaining = len(numbers) - done
                eta = remaining / rate if rate > 0 else float("inf")
                pct = 100.0 * done / len(numbers)
                entries = sum(len(v) for v in maximal_subgroup_relations.values())
                print(
                    f"  [{done:3d}/{len(numbers)}] ({pct:5.1f}%) SG {g_num:3d}  "
                    f"relations={len({int(item['it_number']) for item in details}):3d}  "
                    f"total_entries={entries:4d}  "
                    f"elapsed={elapsed:.1f}s  eta={eta:.1f}s",
                    flush=True,
                )
    finally:
        if pool is not None:
            pool.close()
            pool.join()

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
        str(row["supergroup_it_number"]): index for index, row in enumerate(maximal_subgroup_relation_records)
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

    total_pairs = sum(len({int(item["it_number"]) for item in v}) for v in maximal_subgroup_relations.values())
    total_entries = sum(len(v) for v in maximal_subgroup_relations.values())
    print(f"Done. Stored {total_entries} relations for {total_pairs} (supergroup, subgroup) pairs.", flush=True)


if __name__ == "__main__":
    main()
