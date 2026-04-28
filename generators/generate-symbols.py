"""generate-symbols.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cctbx import sgtbx

from json_io import (
    ANYTERIAL_SYMMETRY_PROPERTY_BASE,
    _add_fallback_context_terms,
    _build_jsonld_header,
    load_json,
    resolve_output_path,
    write_json,
)


OPTIMADE_STRUCTURES_CONTEXT_URL = (
    "https://schemas.optimade.org/json-ld/v1.3/nodetypes/optimade/structures.json"
)

SYMBOLS_JSONLD_CONTEXT = [
    OPTIMADE_STRUCTURES_CONTEXT_URL,
    {
        "hall": (
            "https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/"
            "space_group_symbol_hall"
        ),
        "hm_short": (
            "https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/"
            "space_group_symbol_hermann_mauguin"
        ),
        "hm_extended": (
            "https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/"
            "space_group_symbol_hermann_mauguin_extended"
        ),
        "it_number": (
            "https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/"
            "space_group_it_number"
        ),
        "hm_full": (
            "https://www.iucr.org/__data/iucr/cifdic_html/2/cif_sym.dic/"
            "Ispace_group.name_H-M_full.html"
        ),
        "setting_it_nc": f"{ANYTERIAL_SYMMETRY_PROPERTY_BASE}setting_it_nc",
        "items": f"{ANYTERIAL_SYMMETRY_PROPERTY_BASE}items",
    },
]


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
    out: dict[str, dict[str, object]] = {}
    for symbol in sgtbx.space_group_symbol_iterator():
        nc = _iterator_n_c(symbol)
        hall_key = symbol.hall().strip().replace(" ", "_").lower()
        out[nc.lower()] = {
            "setting_it_nc": nc,
            "hall": _hall_key_to_ascii(hall_key),
            "it_number": int(symbol.number()),
        }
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
            "hall": metadata["hall"],
            "it_number": metadata["it_number"],
            "hm_short": _raw_hm_value(row, "hm_symbol_short", "hm_short"),
            "hm_full": _raw_hm_value(row, "hm_symbol_full", "hm_full"),
            "hm_extended": _raw_hm_value(row, "hm_symbol_extended", "hm_extended"),
        }

        hm_extended_old = _optional_raw_hm_value(
            row, "hm_symbol_extended_old", "hm_extended_old"
        )
        if hm_extended_old is not None:
            item["hm_extended_old"] = hm_extended_old
            first_line_old = _first_nonempty_line(hm_extended_old)
            hm_short_old = _optional_raw_hm_value(
                row, "hm_symbol_short_old", "hm_short_old"
            ) or first_line_old
            hm_full_old = _optional_raw_hm_value(
                row, "hm_symbol_full_old", "hm_full_old"
            ) or first_line_old
            if hm_short_old is not None:
                item["hm_short_old"] = hm_short_old
            if hm_full_old is not None:
                item["hm_full_old"] = hm_full_old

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
        help="Output path (default: symbols.json.gz, or symbols.json with --pretty).",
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

    out_path = resolve_output_path(args.output, "symbols", args.pretty)
    payload = _build_jsonld_header(
        out_path,
        context=SYMBOLS_JSONLD_CONTEXT,
        title="Hall/ITA HM Symbols",
        description=(
            "Standard crystallographic symbols based on International Tables for "
            "Crystallography (2016). Volume A, Space-group symmetry. ISBN: "
            "978-0-470-97423-0, https://doi.org/10.1107/97809553602060000114, "
            "table 1.5.4.4, with Hall symbols validated against International Tables for Crystallography "
            "(2006). Volume B, Reciprocal space.  ISBN: 978-0-7923-6592-1, "
            "https://doi.org/10.1107/97809553602060000102, table A1.4.2.7."
        ),
        dataset_id="urn:data-generators:symbols",
    )
    payload["items"] = items
    payload["@context"] = _add_fallback_context_terms(payload["@context"], payload)
    write_json(out_path, payload, pretty=args.pretty, ensure_ascii=False)
    print(f"Wrote {out_path} ({len(items)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
