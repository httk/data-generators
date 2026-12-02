"""Generate ``spacegroup_symbols.json.gz`` from ``symbols_source.json``.

Each public row describes one cctbx/ITA Hall setting.  Besides the Hall and
Hermann-Mauguin fields, a row carries ``inferred``: true when the symbol
table (ITA Table 1.5.4.4) has no row of its own for this exact setting, so
that the symbols were synthesized from a sibling setting of the same
space-group type: origin choice 1 where the standard setting uses origin
choice 2, rhombohedral axes, and Hall settings that the table collapses into
one row.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cctbx import sgtbx

from data_generators.json_io import (
    _build_jsonld_header,
    _inject_collection_terms,
    load_json,
    resolve_output_path,
    write_json,
)

SYMBOLS_JSONLD_CONTEXT = None


def _iterator_n_c(symbol) -> str:
    ext = symbol.extension() or ""
    if ext == "\x00":
        ext = ""
    qual = symbol.qualifier() or ""
    suffix = ext + qual
    return f"{symbol.number()}:{suffix}" if suffix else str(symbol.number())


def _hall_key_to_ascii(hall_key: str) -> str:
    tokens = hall_key.replace("_", " ").split()
    if not tokens:
        return hall_key

    first = tokens[0]
    if first.startswith("-"):
        tokens[0] = "-" + first[1:].upper()
    else:
        tokens[0] = first.upper()

    parts: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("("):
            inner = [token.lstrip("(")]
            while not inner[-1].endswith(")"):
                i += 1
                inner.append(tokens[i])
            inner[-1] = inner[-1].rstrip(")")
            parts.append("(" + " ".join(inner) + ")")
        else:
            parts.append(token)
        i += 1
    return " ".join(parts)


def _build_nc_metadata() -> dict[str, dict[str, object]]:
    """Per ``n:c`` label metadata from the cctbx iterator.

    ``setting_it_nc_aliases`` lists the other ``n:c`` labels that share the
    same Hall symbol (three SG 68 origin-choice-1 settings have two labels).
    """
    out: dict[str, dict[str, object]] = {}
    labels_by_hall: dict[str, list[str]] = {}
    for symbol in sgtbx.space_group_symbol_iterator():
        nc = _iterator_n_c(symbol)
        hall_key = symbol.hall().strip().replace(" ", "_").lower()
        labels_by_hall.setdefault(hall_key, []).append(nc)
        out[nc.lower()] = {
            "setting_it_nc": nc,
            "hall_entry": hall_key,
            "hall": _hall_key_to_ascii(hall_key),
            "it_number": int(symbol.number()),
        }
    for metadata in out.values():
        labels = labels_by_hall[str(metadata["hall_entry"])]
        metadata["setting_it_nc_aliases"] = [nc for nc in labels if nc != metadata["setting_it_nc"]]
    return out


def _raw_hm_value(row: dict, new_key: str, legacy_key: str) -> str:
    value = row.get(new_key)
    if value is None:
        value = row.get(legacy_key)
    text = str(value).strip() if value is not None else ""
    if not text:
        raise ValueError(f"Missing {new_key} in raw row: {row!r}")
    return text


def _optional_raw_hm_value(row: dict, new_key: str, legacy_key: str) -> str | None:
    value = row.get(new_key)
    if value is None:
        value = row.get(legacy_key)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _raw_inferred(row: dict) -> bool:
    """The ``inferred`` flag of a ``symbols_source.json`` row (every row has one)."""
    value = row.get("inferred")
    if not isinstance(value, bool):
        raise TypeError(f"inferred must be a boolean in raw row: {row!r}")
    return value


def _first_nonempty_line(text: str | None) -> str | None:
    if not text:
        return None
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return None


def _build_items(raw_rows: list[dict]) -> list[dict[str, object]]:
    nc_metadata = _build_nc_metadata()
    out: list[dict[str, object]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            raise TypeError(f"Expected raw row to be an object, got: {row!r}")
        nc = str(row.get("n:c", "")).strip()
        if not nc:
            raise ValueError(f"Raw row missing n:c: {row!r}")
        metadata = nc_metadata.get(nc.lower())
        if metadata is None:
            raise ValueError(f"No cctbx Hall metadata found for n:c={nc!r}")
        item = {
            "setting_it_nc": metadata["setting_it_nc"],
            "hall_entry": metadata["hall_entry"],
            "hall": metadata["hall"],
            "it_number": metadata["it_number"],
            "hm_entry": _raw_hm_value(row, "hm_entry", "hm_entry"),
            "hm_short": _raw_hm_value(row, "hm_symbol_short", "hm_short"),
            "hm_full": _raw_hm_value(row, "hm_symbol_full", "hm_full"),
            "hm_extended": _raw_hm_value(row, "hm_symbol_extended", "hm_extended"),
            "inferred": _raw_inferred(row),
        }
        hm_entry_aliases = row.get("hm_entry_aliases")
        if hm_entry_aliases is not None:
            if not isinstance(hm_entry_aliases, list):
                raise TypeError(f"hm_entry_aliases must be a list in raw row: {row!r}")
            item["hm_entry_aliases"] = [str(alias) for alias in hm_entry_aliases]
        setting_it_nc_aliases = metadata["setting_it_nc_aliases"]
        if setting_it_nc_aliases:
            item["setting_it_nc_aliases"] = list(setting_it_nc_aliases)  # type: ignore[call-overload]
        if bool(setting_it_nc_aliases) != bool(hm_entry_aliases):
            raise ValueError(f"Setting-label aliases and H-M entry aliases disagree for n:c={nc!r}")

        hm_extended_old = _optional_raw_hm_value(row, "hm_symbol_extended_old", "hm_extended_old")
        if hm_extended_old is not None:
            item["hm_extended_old"] = hm_extended_old
            first_line_old = _first_nonempty_line(hm_extended_old)
            hm_short_old = _optional_raw_hm_value(row, "hm_symbol_short_old", "hm_short_old") or first_line_old
            hm_full_old = _optional_raw_hm_value(row, "hm_symbol_full_old", "hm_full_old")
            if hm_full_old is None:
                if 47 <= int(metadata["it_number"]) <= 74:
                    raise ValueError(f"Missing hm_symbol_full_old for class-mmm row n:c={nc!r}")
                hm_full_old = first_line_old
            if hm_short_old is not None:
                item["hm_short_old"] = hm_short_old
            if hm_full_old is not None:
                item["hm_full_old"] = hm_full_old

        # The pre-2002 symbols of the alias labels, parallel to hm_entry_aliases
        # (the three space group 68 origin-choice-1 settings).
        old_alias_lists = {
            field: row.get(raw_key)
            for field, raw_key in (
                ("hm_short_old_aliases", "hm_symbol_short_old_aliases"),
                ("hm_full_old_aliases", "hm_symbol_full_old_aliases"),
                ("hm_extended_old_aliases", "hm_symbol_extended_old_aliases"),
            )
        }
        present = {field: values for field, values in old_alias_lists.items() if values is not None}
        if present:
            if "hm_extended_old" not in item or len(present) != len(old_alias_lists):
                raise ValueError(f"Incomplete pre-2002 alias symbols for n:c={nc!r}: {sorted(present)}")
            for field, values in present.items():
                if not isinstance(values, list) or len(values) != len(item.get("hm_entry_aliases", [])):
                    raise ValueError(f"{field} of n:c={nc!r} is not parallel to hm_entry_aliases: {values!r}")
                item[field] = [str(value).strip() for value in values]
        elif "hm_extended_old" in item and hm_entry_aliases:
            raise ValueError(f"Missing pre-2002 alias symbols for the alias labels of n:c={nc!r}")

        out.append(item)
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).with_name("symbols_source.json"),
        help="Input raw HM symbols JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=("Output path (default: spacegroup_symbols.json.gz, " "or spacegroup_symbols.json with --pretty)."),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Write indented, uncompressed JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    raw_rows = load_json(args.input)
    if not isinstance(raw_rows, list):
        raise TypeError(f"Expected a JSON list in {args.input}")
    items = _build_items(raw_rows)

    out_path = resolve_output_path(args.output, "spacegroup_symbols", args.pretty)
    payload = _build_jsonld_header(
        out_path,
        context=SYMBOLS_JSONLD_CONTEXT,
        title="Hall/ITA Space-Group Symbols",
        description=(
            "Standard crystallographic symbols based on International Tables for "
            "Crystallography (2016). Volume A, Space-group symmetry. ISBN: "
            "978-0-470-97423-0, https://doi.org/10.1107/97809553602060000114, "
            "table 1.5.4.4, with Hall symbols validated against International Tables for Crystallography "
            "(2006). Volume B, Reciprocal space.  ISBN: 978-0-7923-6592-1, "
            "https://doi.org/10.1107/97809553602060000102, table A1.4.2.7."
        ),
        dataset_id=None,
    )
    index_hall_entry_to_spacegroup_symbols = {str(item["hall_entry"]): index for index, item in enumerate(items)}
    index_setting_it_nc_to_spacegroup_symbols: dict[str, int] = {}
    for index, item in enumerate(items):
        nc_aliases_obj = item.get("setting_it_nc_aliases", [])
        nc_aliases = nc_aliases_obj if isinstance(nc_aliases_obj, list) else []
        for setting_it_nc in [str(item["setting_it_nc"]), *nc_aliases]:
            previous = index_setting_it_nc_to_spacegroup_symbols.setdefault(str(setting_it_nc), index)
            if previous != index:
                raise RuntimeError(
                    f"Conflicting spacegroup-symbol index for setting_it_nc {setting_it_nc!r}: {previous} vs {index}"
                )
    index_hm_entry_to_spacegroup_symbols: dict[str, int] = {}
    for index, item in enumerate(items):
        aliases_obj = item.get("hm_entry_aliases", [])
        aliases = aliases_obj if isinstance(aliases_obj, list) else []
        for hm_entry in [str(item["hm_entry"]), *aliases]:
            previous = index_hm_entry_to_spacegroup_symbols.setdefault(str(hm_entry), index)
            if previous != index:
                raise RuntimeError(
                    f"Conflicting spacegroup-symbol index for hm_entry {hm_entry!r}: {previous} vs {index}"
                )
    payload["@context"] = _inject_collection_terms(
        payload["@context"],
        {"spacegroup_symbols": items},
    )
    payload["data"] = {"spacegroup_symbols": items}
    payload["indicies"] = {
        "index_hall_entry_to_spacegroup_symbols": (index_hall_entry_to_spacegroup_symbols),
        "index_hm_entry_to_spacegroup_symbols": index_hm_entry_to_spacegroup_symbols,
        "index_setting_it_nc_to_spacegroup_symbols": (index_setting_it_nc_to_spacegroup_symbols),
    }
    write_json(out_path, payload, pretty=args.pretty, ensure_ascii=False)
    print(f"Wrote {out_path} ({len(items)} space-group symbol rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
