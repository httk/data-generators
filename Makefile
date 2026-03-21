PYTHON ?= python3
ITA_EDITORIAL_SOURCE ?= ../barnighausen_ITA_editorial_choices.generated.json
ITA_EDITORIAL_TARGET := generators/barnighausen_ITA_editorial_choices.json

.PHONY: data clean format format-check typecheck_pyright typecheck lint

data: data/symmetry_basics.json.gz data/symbols.json.gz data/maximal_subgroup_relations.json.gz data/barnighausen_std.json.gz data/backward_lift_criteria_std.json.gz data/barnighausen_std_canonical_orbit_origins.json.gz data/barnighausen_std_piece_mapping_images.json.gz data/cell_commensurator_std.json.gz data/euclidian_normalizer.json.gz data/continuous_euclidian_normalizer_hall.json.gz data/ita_to_hall_entry.json.gz data/spglib_settings.json.gz data/hall_to_ita_standard_transform.json.gz data/same_group_affine_images_std.json.gz data/pointgroup_basics.json.gz data/affine_normalizer_cosets.json.gz

clean:
	find . -name "*.pyc" -print0 | xargs -0 rm -f
	find . -name "*~" -print0 | xargs -0 rm -f
	find . -name "__pycache__" -print0 | xargs -0 rm -rf
	rm -f */*.json*

data/spgpinfo_sitesym_orbits_affine.json.gz:
	cd data && $(PYTHON) ../generators/cctbx_to_orbits_affine.py

#echo '7ebc884a5f76eacdc511ff41573cfec15fa4f0d3a640ab16a78dca55963f19ef data/spgpinfo_sitesym_orbits_affine.json' | sha256sum -c -

data/symmetry_basics.json.gz: data/pointgroup_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_basics_hall.py

data/symbols.json.gz:
	cd data && $(PYTHON) ../generators/generate-symbols.py

data/maximal_subgroup_relations.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_maximal_subgroup_relations.py

$(ITA_EDITORIAL_TARGET): $(ITA_EDITORIAL_SOURCE)
	cp $(ITA_EDITORIAL_SOURCE) $(ITA_EDITORIAL_TARGET)

data/barnighausen_std.json.gz: $(ITA_EDITORIAL_TARGET) data/maximal_subgroup_relations.json.gz
	cd data && $(PYTHON) ../generators/generate_barnighausen_std.py

data/backward_lift_criteria_std.json.gz: data/barnighausen_std.json.gz data/ita_to_hall_entry.json.gz data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_backward_lift_criteria_std.py

data/barnighausen_std_canonical_orbit_origins.json.gz: data/barnighausen_std.json.gz data/ita_to_hall_entry.json.gz data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_barnighausen_std_canonical_orbit_origins.py

data/barnighausen_std_piece_mapping_images.json.gz: data/barnighausen_std.json.gz data/barnighausen_std_canonical_orbit_origins.json.gz data/ita_to_hall_entry.json.gz data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_barnighausen_std_piece_mapping_images.py

data/cell_commensurator_std.json.gz:
	cd data && $(PYTHON) ../generators/generate_cell_commensurator_std.py

data/cell_commensurator_hall.json.gz:
	cd data && $(PYTHON) ../generators/generate_cell_commensurator_hall.py

data/euclidian_normalizer.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_euclidian_normalizer.py

data/continuous_euclidian_normalizer_hall.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_continuous_euclidian_normalizer_hall.py

data/ita_to_hall_entry.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_ita_to_hall_entry.py

data/spglib_settings.json.gz:
	cd data && $(PYTHON) ../generators/generate_spglib_settings.py

data/hall_to_ita_standard_transform.json.gz: data/symmetry_basics.json.gz data/ita_to_hall_entry.json.gz
	cd data && $(PYTHON) ../generators/generate_hall_to_ita_standard_transform.py

data/same_group_affine_images_std.json.gz: data/euclidian_normalizer.json.gz data/hall_to_ita_standard_transform.json.gz data/ita_to_hall_entry.json.gz
	cd data && $(PYTHON) ../generators/generate_same_group_affine_images_std.py

data/pointgroup_basics.json.gz:
	cd data && $(PYTHON) ../generators/generate_pointgroup_basics.py

data/affine_normalizer_cosets.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_affine_normalizer_cosets.py

format:
	$(PYTHON) -m ruff check generators --select F401 --fix
	$(PYTHON) -m isort generators
	$(PYTHON) -m black generators

format-check:
	$(PYTHON) -m ruff check generators
	$(PYTHON) -m isort --check-only generators
	$(PYTHON) -m black --check generators

typecheck_pyright:
	$(PYTHON) -m pyright

typecheck:
	$(PYTHON) -m mypy

lint:
	$(PYTHON) -m ruff check generators
