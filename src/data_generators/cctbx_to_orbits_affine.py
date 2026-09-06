import argparse

from cctbx import sgtbx

from data_generators.generate_basics_hall import (
    E_GLIDE_RENAMES,
    _affine_sort_key,
    _canonicalize_affine,
    oriented_sitesym,
    simplify_wyckoff,
)
from data_generators.json_io import resolve_output_path, write_json


def _legacy_affine(aff):
    """Return the legacy numeric affine matrix shape used by spgpinfo."""
    return [[float(value) for value in row] for row in aff]


# -------------------------------------------------------------
# Hard-coded relations between ITA number and spglib hall index
# -------------------------------------------------------------

HALL_NUMBERS = {
    1: 1,
    2: 2,
    3: 3,
    4: 6,
    5: 9,
    6: 18,
    7: 21,
    8: 30,
    9: 39,
    10: 57,
    11: 60,
    12: 63,
    13: 72,
    14: 81,
    15: 90,
    16: 108,
    17: 109,
    18: 112,
    19: 115,
    20: 116,
    21: 119,
    22: 122,
    23: 123,
    24: 124,
    25: 125,
    26: 128,
    27: 134,
    28: 137,
    29: 143,
    30: 149,
    31: 155,
    32: 161,
    33: 164,
    34: 170,
    35: 173,
    36: 176,
    37: 182,
    38: 185,
    39: 191,
    40: 197,
    41: 203,
    42: 209,
    43: 212,
    44: 215,
    45: 218,
    46: 221,
    47: 227,
    48: 229,
    49: 230,
    50: 234,
    51: 239,
    52: 245,
    53: 251,
    54: 257,
    55: 263,
    56: 266,
    57: 269,
    58: 275,
    59: 279,
    60: 284,
    61: 290,
    62: 292,
    63: 298,
    64: 304,
    65: 310,
    66: 313,
    67: 316,
    68: 323,
    69: 334,
    70: 336,
    71: 337,
    72: 338,
    73: 341,
    74: 343,
    75: 349,
    76: 350,
    77: 351,
    78: 352,
    79: 353,
    80: 354,
    81: 355,
    82: 356,
    83: 357,
    84: 358,
    85: 360,
    86: 362,
    87: 363,
    88: 365,
    89: 366,
    90: 367,
    91: 368,
    92: 369,
    93: 370,
    94: 371,
    95: 372,
    96: 373,
    97: 374,
    98: 375,
    99: 376,
    100: 377,
    101: 378,
    102: 379,
    103: 380,
    104: 381,
    105: 382,
    106: 383,
    107: 384,
    108: 385,
    109: 386,
    110: 387,
    111: 388,
    112: 389,
    113: 390,
    114: 391,
    115: 392,
    116: 393,
    117: 394,
    118: 395,
    119: 396,
    120: 397,
    121: 398,
    122: 399,
    123: 400,
    124: 401,
    125: 403,
    126: 405,
    127: 406,
    128: 407,
    129: 409,
    130: 411,
    131: 412,
    132: 413,
    133: 415,
    134: 417,
    135: 418,
    136: 419,
    137: 421,
    138: 423,
    139: 424,
    140: 425,
    141: 427,
    142: 429,
    143: 430,
    144: 431,
    145: 432,
    146: 433,
    147: 435,
    148: 436,
    149: 438,
    150: 439,
    151: 440,
    152: 441,
    153: 442,
    154: 443,
    155: 444,
    156: 446,
    157: 447,
    158: 448,
    159: 449,
    160: 450,
    161: 452,
    162: 454,
    163: 455,
    164: 456,
    165: 457,
    166: 458,
    167: 460,
    168: 462,
    169: 463,
    170: 464,
    171: 465,
    172: 466,
    173: 467,
    174: 468,
    175: 469,
    176: 470,
    177: 471,
    178: 472,
    179: 473,
    180: 474,
    181: 475,
    182: 476,
    183: 477,
    184: 478,
    185: 479,
    186: 480,
    187: 481,
    188: 482,
    189: 483,
    190: 484,
    191: 485,
    192: 486,
    193: 487,
    194: 488,
    195: 489,
    196: 490,
    197: 491,
    198: 492,
    199: 493,
    200: 494,
    201: 496,
    202: 497,
    203: 499,
    204: 500,
    205: 501,
    206: 502,
    207: 503,
    208: 504,
    209: 505,
    210: 506,
    211: 507,
    212: 508,
    213: 509,
    214: 510,
    215: 511,
    216: 512,
    217: 513,
    218: 514,
    219: 515,
    220: 516,
    221: 517,
    222: 519,
    223: 520,
    224: 522,
    225: 523,
    226: 524,
    227: 526,
    228: 528,
    229: 529,
    230: 530,
}


def short_hm_symbol(number):
    """Convert to short Hermann-Mauguin symbol matching ITA conventions."""
    sgi = sgtbx.space_group_info(number=number)
    raw = sgi.type().lookup_symbol()
    # Strip trailing origin choice suffix like ":2"
    if ":" in raw:
        raw = raw[: raw.index(":")]
    parts = raw.split()
    # For non-triclinic/non-trigonal, remove standalone "1" entries
    # (triclinic "P 1" → "P1"; trigonal keep "1"s to distinguish settings)
    if not (number <= 2 or 143 <= number <= 167):
        parts = [p for p in parts if p != "1"]
    symbol = "".join(parts)
    return E_GLIDE_RENAMES.get(symbol, symbol)


def wyckoff_for_space_group(number: int):
    """Return the legacy floating-point orbit format for one standard setting."""
    sgi = sgtbx.space_group_info(number=number)
    sg_type = sgi.type()
    sg = sg_type.group()
    wt = sgi.wyckoff_table()

    out = {
        "symbol": short_hm_symbol(number),
        "hall_symbol": HALL_NUMBERS[number],
    }

    exact_affines = {}
    for i in range(wt.size()):
        wp = wt.position(i)
        letter = wp.letter()
        if letter == "@":
            letter = "α"

        # Legacy compatibility file: keep the old ITA/special_op representative
        # definition of first_orbit rather than the ASU-canonicalized branch used
        # in symmetry_basics.json.gz.
        first_orbit, affines, hasfreedom, _ = simplify_wyckoff(wp, sg)
        exact_affines[letter] = affines
        sitesym = oriented_sitesym(number, wp, sg)

        out[letter] = {
            "multiplicity": wp.multiplicity(),
            "sitesym": sitesym,
            "hasfreedom": hasfreedom,
            "first_orbit": first_orbit,
            "affine": [_legacy_affine(aff) for aff in affines],
        }

    # SG 224: cctbx and ITA assign opposite letters for WP i vs j
    if number == 224 and "i" in out and "j" in out:
        out["i"], out["j"] = out["j"], out["i"]

    # SG 98 WP e: old_data uses -x,x,0 sign convention (opposite of all other
    # space groups with the same form type). Flip to match, then re-sort.
    if number == 98 and "e" in out:
        wp_e = out["e"]
        wp_e["first_orbit"] = "-x,x,0"
        affines = exact_affines["e"]
        for aff in affines:
            for row in range(3):
                aff[row][0] = -aff[row][0]
        wp_e["affine"] = [
            _legacy_affine(a) for a in sorted((_canonicalize_affine(aff) for aff in affines), key=_affine_sort_key)
        ]

    return out


def all_space_groups():
    """Return all 230 legacy standard-setting records."""
    return {str(n): wyckoff_for_space_group(n) for n in range(1, 231)}


def _parse_args():
    parser = argparse.ArgumentParser(description="Generate cctbx Wyckoff orbit affine data.")
    parser.add_argument(
        "--output",
        default=None,
        help=("Output path (default: spgpinfo_sitesym_orbits_affine.json.gz, " "or .json with --pretty)"),
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Write indented, uncompressed JSON.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cctbx_data = all_space_groups()
    out_path = resolve_output_path(args.output, "spgpinfo_sitesym_orbits_affine", args.pretty)
    write_json(out_path, cctbx_data, pretty=args.pretty, ensure_ascii=False)
