#!/usr/bin/env python3
"""Generate the same-space-group affine-image files for IT standard settings.

An affine image of a space group ``G`` is a transformation ``X`` with
``X^-1 G X <= G`` (see ``same_space_group_affine_images_std.py`` for the
Euclidean-normalizer double-coset construction and deduplication).  The table
is published as two files, keeping the two triclinic space-group types (whose
unconstrained sublattice tables are the largest) separate from IT 3-230:

- ``same_space_group_affine_images_std.json.gz``: IT numbers 3-230,
- ``same_space_group_affine_images_triclinic_std.json.gz``: IT numbers 1-2.

Inputs are the standard-setting isomorphic-subgroup table and the
reference-setting index of ``symmetry_basics``; the Euclidean normalizer of
each reference setting is computed from cctbx exactly as for the
``euclidean_normalizer`` section of ``transformations_hm_entry``.  The
composed files are not inputs.

A collection cannot be called ``same_space_group_affine_images_std``: that is
the httk-schemas name of the per-space-group image record (the ``FIELD``
below), so the collections are named ``..._per_it_number`` like the one of
``transformations_std``.

Output shape (``<collection>`` is ``same_space_group_affine_images_per_it_number``
or ``same_space_group_affine_images_triclinic_per_it_number``)::

    {
      "data": {
        "<collection>": [
          {
            "it_number": 3,
            "same_space_group_affine_images_std": {
              "it_number": 3,
              "hall": "<reference_hall_entry>",
              "affine_images": [{"affine_transformation": {"matrix": ..., "vector": ...}}, ...]
            }
          }
        ]
      },
      "indicies": {
        "index_it_number_to_<collection>": { ... }
      }
    }
"""

# cctbx must be imported before numpy; this intentional order conflicts with isort.
# ruff: noqa: I001
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from pathlib import Path

from cctbx import sgtbx  # must be imported before numpy

from data_generators.affine_transformation import normalize_affine_tree
from data_generators.generate_transformations_hm_entry import (
    _euclidean_normalizer_payload,
    _format_vector,
)
from data_generators.json_io import (
    load_json,
    load_symmetry_basics,
    resolve_output_path,
    std_to_hall_from_symmetry_basics,
    write_jsonld_collections,
)
from data_generators.same_space_group_affine_images_std import (
    build_affine_images_for_reference_setting,
)
from data_generators.symmetry_helpers import centering_offsets as _centering_offsets

_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _ROOT / "data"
_BUILD_DATA_DIR = _ROOT / "build-data"

# Record field holding the image section; the name of its httk-schemas definition.
FIELD = "same_space_group_affine_images_std"
TRICLINIC_IT_NUMBERS = (1, 2)
# dataset stem (file name without extension) -> IT numbers it covers
DATASETS: dict[str, tuple[int, ...]] = {
    "same_space_group_affine_images_std": tuple(ita for ita in range(1, 231) if ita not in TRICLINIC_IT_NUMBERS),
    "same_space_group_affine_images_triclinic_std": TRICLINIC_IT_NUMBERS,
}
# dataset stem -> name of its record collection under ``data``
COLLECTIONS: dict[str, str] = {
    "same_space_group_affine_images_std": "same_space_group_affine_images_per_it_number",
    "same_space_group_affine_images_triclinic_std": "same_space_group_affine_images_triclinic_per_it_number",
}


def index_name(stem: str) -> str:
    """Name of the IT-number index of dataset ``stem``."""
    return f"index_it_number_to_{COLLECTIONS[stem]}"


def dataset_for_it_number(ita: int) -> str:
    """Stem of the file that holds the affine images of IT number ``ita``."""
    for stem, it_numbers in DATASETS.items():
        if int(ita) in it_numbers:
            return stem
    raise KeyError(f"Not an IT number: {ita!r}")


def affine_images_section(ita: int, hall: str, isomorphic_subgroups: dict) -> dict:
    """Image section of one IT number, in the published (list) form."""
    sgi = sgtbx.space_group_info(symbol=f"Hall: {hall.replace('_', ' ')}")
    if int(sgi.type().number()) != int(ita):
        raise ValueError(f"Hall entry {hall!r} is space group {sgi.type().number()}, expected {ita}")
    centering = [_format_vector(vec) for vec in _centering_offsets(sgi.type().group())]
    section = build_affine_images_for_reference_setting(
        ita,
        hall,
        _euclidean_normalizer_payload(sgi),
        centering,
        isomorphic_subgroups,
    )
    return normalize_affine_tree(section)


def _worker(task):
    ita, hall, isomorphic_subgroups = task
    return ita, affine_images_section(ita, hall, isomorphic_subgroups)


def build_rows(it_numbers, std_to_hall: dict, isomorphic_subgroups_std: dict, workers: int = 1) -> list[dict]:
    """Records ``{"it_number", FIELD}`` for ``it_numbers``, in that order."""
    tasks = [(int(ita), std_to_hall[str(int(ita))], isomorphic_subgroups_std[str(int(ita))]) for ita in it_numbers]
    workers = max(1, min(int(workers), len(tasks)))
    if workers == 1:
        results = [_worker(task) for task in tasks]
    else:
        with mp.Pool(processes=workers) as pool:
            # Ordered map: the output order does not depend on worker timing.
            results = pool.map(_worker, tasks, chunksize=1)
    return [{"it_number": ita, FIELD: section} for ita, section in results]


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(DATASETS),
        help="Dataset to emit; repeat for both (default: both)",
    )
    parser.add_argument(
        "--isomorphic-subgroups-std",
        type=Path,
        default=_BUILD_DATA_DIR / "isomorphic_subgroups_std.json.gz",
        help="Path to isomorphic_subgroups_std.json.gz (falls back to .json if present)",
    )
    parser.add_argument(
        "--symmetry-basics",
        type=Path,
        default=_DATA_DIR / "symmetry_basics.json.gz",
        help="Path to symmetry_basics.json.gz (falls back to .json if present)",
    )
    parser.add_argument("--output-dir", type=Path, default=_DATA_DIR, help="Directory for the generated files")
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser.parse_args()


def main():
    args = _parse_args()
    for stem in args.dataset or list(DATASETS):
        # Inputs are (re)loaded per output so that each file records its own provenance.
        print(f"Loading {args.isomorphic_subgroups_std} ...", flush=True)
        isomorphic_subgroups_std = load_json(args.isomorphic_subgroups_std)
        print(f"Loading {args.symmetry_basics} ...", flush=True)
        std_to_hall = std_to_hall_from_symmetry_basics(load_symmetry_basics(args.symmetry_basics))

        it_numbers = DATASETS[stem]
        started = time.time()
        print(f"Building affine images for {len(it_numbers)} IT numbers ({stem}) ...", flush=True)
        rows = build_rows(it_numbers, std_to_hall, isomorphic_subgroups_std, workers=args.workers)
        n_images = sum(len(row[FIELD]["affine_images"]) for row in rows)

        out_path = resolve_output_path(args.output_dir / stem, stem, args.pretty)
        print(f"Writing {out_path} ...", flush=True)
        index = {str(row["it_number"]): position for position, row in enumerate(rows)}
        write_jsonld_collections(
            out_path,
            {COLLECTIONS[stem]: rows, index_name(stem): index},
            pretty=args.pretty,
            ensure_ascii=False,
        )
        print(
            f"Wrote {out_path} ({len(rows)} IT entries, {n_images} affine images, {time.time() - started:.1f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
