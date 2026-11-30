#!/usr/bin/env python3
"""Publish canonical standard-setting concern datasets from build-data inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from data_generators.affine_transformation import (
    normalize_affine_tree,
    target_transform_groups,
)
from data_generators.json_io import (
    load_json,
    resolve_output_path,
    write_jsonld_collections,
)

_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _ROOT / "data"
_BUILD_DATA_DIR = _ROOT / "build-data"

_DATASETS = {
    "baernighausen_std": ("baernighausen", "baernighausen_std.json.gz", target_transform_groups),
    "backward_lift_criteria_std": (
        "backward_lift_criteria",
        "backward_lift_criteria_std.json.gz",
        target_transform_groups,
    ),
    "isomorphic_subgroups_std": ("isomorphic_subgroups", "isomorphic_subgroups_std.json.gz", normalize_affine_tree),
    "continuous_euclidean_normalizer_std": (
        "continuous_normalizer",
        "continuous_euclidean_normalizer_std.json.gz",
        lambda value: value,
    ),
}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=sorted(_DATASETS),
        help="Dataset to emit; repeat for multiple datasets (default: all)",
    )
    parser.add_argument("--output-dir", type=Path, default=_DATA_DIR, help="Directory for generated JSON files")
    parser.add_argument("--build-data-dir", type=Path, default=_BUILD_DATA_DIR)
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    return parser.parse_args()


def main():
    args = _parse_args()
    selected = args.dataset or list(_DATASETS)
    for stem in selected:
        field, filename, normalize = _DATASETS[stem]
        input_path = args.build_data_dir / filename
        print(f"Loading {input_path} ...", flush=True)
        entries = load_json(input_path)
        rows = []
        for ita in sorted(entries, key=lambda key: int(key)):
            if normalize is target_transform_groups:
                section = normalize(entries[ita], "target_it_number")
            else:
                section = normalize(entries[ita])
            rows.append({"it_number": int(ita), field: section})

        out_path = resolve_output_path(
            args.output_dir / stem,
            stem,
            args.pretty,
        )
        index = {str(row["it_number"]): position for position, row in enumerate(rows)}
        write_jsonld_collections(
            out_path,
            {stem: rows, f"index_it_number_to_{stem}": index},
            pretty=args.pretty,
            ensure_ascii=False,
            dataset_types={stem: "transformations"},
        )
        print(f"Wrote {out_path} ({len(rows)} IT entries)", flush=True)


if __name__ == "__main__":
    main()
