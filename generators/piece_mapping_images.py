"""Tabulate piece-local parent->subgroup mapping images for standard transforms."""

from __future__ import annotations

from .backward_lift_criteria import build_piece_role_image, role_id_for_piece


def generate_piece_mapping_images_for_transform(supergroup_info, subgroup_info, transform_entry, canonical_orbit_origins):
    output = {}
    for parent_label, split_pieces in transform_entry["wyckoff_splitting"].items():
        parent_first_orbit = supergroup_info["wyckoff"][parent_label]["first_orbit"]
        parent_orbit_affines = supergroup_info["wyckoff"][parent_label]["orbit_affine"]
        origin_rows = sorted(
            canonical_orbit_origins[parent_label],
            key=lambda row: row["piece_index"],
        )
        piece_rows = []
        for row in origin_rows:
            piece_index = int(row["piece_index"])
            options = []
            for orbit_idx in row["supergroup_orbit_indices"]:
                role_image = build_piece_role_image(
                    parent_first_orbit=parent_first_orbit,
                    split_pieces=split_pieces,
                    piece_index=piece_index,
                    subgroup_wyckoff=subgroup_info["wyckoff"],
                    parent_orbit_index=int(orbit_idx),
                    parent_orbit_affines=parent_orbit_affines,
                )
                options.append(
                    {
                        "supergroup_orbit_index": int(orbit_idx),
                        "image_3d_matrix": role_image.image_3d.matrix,
                        "image_3d_offset": role_image.image_3d.offset,
                    }
                )
            piece_rows.append(
                {
                    "piece_index": piece_index,
                    "role": [row["subgroup_label"], role_id_for_piece(split_pieces, piece_index)],
                    "subgroup_label": row["subgroup_label"],
                    "supergroup_orbit_options": options,
                }
            )
        output[parent_label] = piece_rows
    return output
