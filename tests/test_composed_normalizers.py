"""Composed normalizers retain the canonical translation torsion cosets."""

from cctbx import sgtbx  # noqa: F401

from data_generators import generate_affine_normalizer_cosets as canonical
from data_generators.generate_transformations_hm_entry import _extract_for_hall

import numpy as np


def test_composed_and_canonical_cosets_agree(monkeypatch):
    identity_candidates = [np.eye(3, dtype=int)]
    monkeypatch.setattr(canonical, '_SIGNED_PERMS', identity_candidates)
    monkeypatch.setattr(canonical, '_BOUNDED_AFFINE_LINEAR_PARTS', identity_candidates)
    for hall, expected_nontrivial in [('-P_1', 7), ('P_2y', 3)]:
        row = canonical._compute_cosets_for_hall(hall, {})
        euclidean, orthogonal, affine, _ = _extract_for_hall(hall, row)
        assert euclidean['n_pointgroup_symops'] == euclidean['n_linear_parts']
        for payload, key in [(orthogonal, 'orthogonal_affine_normalizer_cosets'), (affine, 'affine_normalizer_cosets')]:
            assert payload['n_symops'] == expected_nontrivial
            assert [{k: v for k, v in op.items() if k != 'operation_kind'} for op in payload['symops']] == row[key]
