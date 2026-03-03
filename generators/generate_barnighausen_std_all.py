#!/usr/bin/env python3
"""Generate the full exact standard-setting candidate lists for Bärnighausen.

This tool is the stable source of truth for rebuilding
``barnighausen_ITA_editorial_choices.json`` after the search algorithm changes.
Unlike ``generate_barnighausen_hall.py``, it stays entirely in the standard
ITA settings and exports *every* exact ``(P, p)`` candidate, in deterministic
order, for every successful searched ITA index level of every maximal-subgroup
pair.

The output intentionally contains more data than the normal generator:
``barnighausen_step()`` emits only the single chosen representative per index,
while ``barnighausen_choice_pairs()`` emits the full exact choice list that the
editorial rank table indexes into.

Because the raw exact candidate corpus is very large, the file is written in a
pooled format:
- one global matrix pool
- one global origin-shift pool
- one global exact ``(P, p)`` pair pool referencing those two pools
- per-``(from_ita, to_ita, index)`` lists that store only integer indices into
  that exact-pair pool

This avoids repeating the same exact rational strings millions of times.

Output format
-------------
The generated JSON has the shape

    {
      "format_version": 1,
      "matrices": [ ... ],
      "shifts": [ ... ],
      "choice_pairs": [[<matrix_idx>, <shift_idx>], ...],
      "choice_lists": [[<choice_pair_idx>, ...], ...],
      "pairs": {
        "<from_ita>": {
          "<to_ita>": {
            "<index>": <choice_list_idx>
          }
        }
      }
    }

All numbers are serialized as exact strings so the downstream editorial-file
builder can reconstruct them as ``Fraction`` values without ambiguity.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import gzip
from pathlib import Path


_GEN_DIR = Path(__file__).resolve().parent
_ROOT = _GEN_DIR.parent
_DATA_DIR = _ROOT / "data"

sys.path.insert(0, str(_ROOT))

from generators.barnighausen import barnighausen_choice_pairs


def _parse_args():
    """Parse CLI options for the standard-setting exact-candidate export."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate the full exact standard-setting Bärnighausen candidate "
            "lists used to rebuild the ITA editorial rank table."
        )
    )
    parser.add_argument(
        "--relations",
        type=Path,
        default=_DATA_DIR / "maximal_subgroup_relations.json",
        help=(
            "Path to maximal_subgroup_relations.json "
            f"(default: {_DATA_DIR / 'maximal_subgroup_relations.json'})"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DATA_DIR / "barnighausen_std_all.json.gz",
        help=(
            "Output path for the exact candidate export "
            f"(default: {_DATA_DIR / 'barnighausen_std_all.json.gz'})"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="Worker processes to use (default: all available CPUs)",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print the JSON output instead of writing compact JSON",
    )
    return parser.parse_args()


def _normalize_matrix_key(P):
    """Convert one matrix into a hashable exact-string key."""
    return tuple(
        tuple(str(value) for value in row)
        for row in P
    )


def _normalize_shift_key(p):
    """Convert one origin shift into a hashable exact-string key."""
    return tuple(str(value) for value in p)


def _normalize_choice_pairs(choice_pairs):
    """Convert one exact candidate list into compact hashable exact-string pairs."""
    return [
        (_normalize_matrix_key(P), _normalize_shift_key(p))
        for P, p in choice_pairs
    ]


def _intern_matrix(matrix_key, matrix_ids, matrix_pool):
    """Return the global matrix-pool index for one normalized matrix."""
    matrix_idx = matrix_ids.get(matrix_key)
    if matrix_idx is None:
        matrix_idx = len(matrix_pool)
        matrix_ids[matrix_key] = matrix_idx
        matrix_pool.append([list(row) for row in matrix_key])
    return matrix_idx


def _intern_shift(shift_key, shift_ids, shift_pool):
    """Return the global shift-pool index for one normalized origin shift."""
    shift_idx = shift_ids.get(shift_key)
    if shift_idx is None:
        shift_idx = len(shift_pool)
        shift_ids[shift_key] = shift_idx
        shift_pool.append(list(shift_key))
    return shift_idx


def _intern_choice_pair(choice_pair, matrix_ids, matrix_pool,
                        shift_ids, shift_pool, pair_ids, pair_pool):
    """Return the global exact-pair index for one normalized ``(P, p)`` pair."""
    pair_idx = pair_ids.get(choice_pair)
    if pair_idx is not None:
        return pair_idx

    matrix_key, shift_key = choice_pair
    matrix_idx = _intern_matrix(matrix_key, matrix_ids, matrix_pool)
    shift_idx = _intern_shift(shift_key, shift_ids, shift_pool)

    pair_idx = len(pair_pool)
    pair_ids[choice_pair] = pair_idx
    pair_pool.append([matrix_idx, shift_idx])
    return pair_idx


def _intern_choice_list(choice_pair_indices, choice_list_ids, choice_list_pool):
    """Return the global exact-choice-list index for one ordered candidate list."""
    choice_list_idx = choice_list_ids.get(choice_pair_indices)
    if choice_list_idx is None:
        choice_list_idx = len(choice_list_pool)
        choice_list_ids[choice_pair_indices] = choice_list_idx
        choice_list_pool.append(list(choice_pair_indices))
    return choice_list_idx


def _process_from_ita(work_item):
    """Compute all exact standard-setting candidate lists for one ``from_ita``."""
    from_ita, to_itas = work_item
    row = {}
    for to_ita in to_itas:
        choice_map = barnighausen_choice_pairs(from_ita, to_ita)
        if not choice_map:
            continue
        row[str(to_ita)] = {
            str(index): _normalize_choice_pairs(choice_map[index])
            for index in sorted(choice_map)
        }
    return from_ita, row


def _ordered_pair_work(relations):
    """Return sorted ``(from_ita, [to_itas...])`` work items."""
    work = []
    for from_key in sorted(relations, key=int):
        to_itas = sorted(int(value) for value in relations[from_key])
        if to_itas:
            work.append((int(from_key), to_itas))
    return work


def main():
    """Load maximal-subgroup pairs, export exact candidate lists, and write JSON."""
    args = _parse_args()

    print(f"Loading {args.relations} ...", flush=True)
    with args.relations.open(encoding="utf-8") as f:
        relations = json.load(f)

    work = _ordered_pair_work(relations)
    total = len(work)
    workers = max(1, int(args.workers))
    print(
        f"Computing exact standard-setting candidate lists for {total} "
        f"ITA supergroup buckets using {workers} worker(s) ...",
        flush=True,
    )

    started = time.time()
    pairs = {}
    matrix_ids = {}
    matrix_pool = []
    shift_ids = {}
    shift_pool = []
    pair_ids = {}
    pair_pool = []
    choice_list_ids = {}
    choice_list_pool = []

    if workers == 1:
        iterator = map(_process_from_ita, work)
    else:
        pool = mp.Pool(processes=workers)
        iterator = pool.imap_unordered(_process_from_ita, work)

    try:
        for done, (from_ita, row) in enumerate(iterator, 1):
            if row:
                compressed_row = {}
                for to_ita, index_map in row.items():
                    compressed_row[to_ita] = {
                        index: _intern_choice_list(
                            tuple(
                                _intern_choice_pair(
                                    choice_pair,
                                    matrix_ids, matrix_pool,
                                    shift_ids, shift_pool,
                                    pair_ids, pair_pool,
                                )
                                for choice_pair in choice_pairs
                            ),
                            choice_list_ids,
                            choice_list_pool,
                        )
                        for index, choice_pairs in index_map.items()
                    }
                pairs[str(from_ita)] = compressed_row
            elapsed = time.time() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            remaining = total - done
            eta = remaining / rate if rate > 0 else float("inf")
            print(
                f"  processed {done}/{total} from_ita={from_ita} "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )
    finally:
        if workers != 1:
            pool.close()
            pool.join()

    payload = {
        "format_version": 2,
        "matrices": matrix_pool,
        "shifts": shift_pool,
        "choice_pairs": pair_pool,
        "choice_lists": choice_list_pool,
        "pairs": {
            key: pairs[key]
            for key in sorted(pairs, key=int)
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {args.output} ...", flush=True)
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(args.output, "wt", encoding="utf-8") as f:
        dump_kwargs = {"indent": 2} if args.pretty else {"separators": (",", ":")}
        json.dump(payload, f, **dump_kwargs)
        f.write("\n")

    elapsed = time.time() - started
    print(f"Done in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
