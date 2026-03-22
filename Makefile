PYTHON ?= python3
ITA_EDITORIAL_TARGET := generators/barnighausen_ITA_editorial_choices.json
BUILD_DATA_DIR := build-data

.PHONY: data clean format format-check typecheck_pyright typecheck lint

data: data/symmetry_basics.json.gz data/symbols.json.gz data/maximal_subgroup_relations.json.gz data/transformations_hall.json.gz data/transformations_std.json.gz data/std_to_hall_entry.json.gz data/spglib_settings.json.gz data/hall_to_ita_standard_transform.json.gz data/same_group_affine_images_std.json.gz data/affine_normalizer_cosets.json.gz

clean:
	find . -name "*.pyc" -print0 | xargs -0 rm -f
	find . -name "*~" -print0 | xargs -0 rm -f
	find . -name "__pycache__" -print0 | xargs -0 rm -rf
	rm -f data/*.json*
	rm -f $(BUILD_DATA_DIR)/*.json*

$(BUILD_DATA_DIR):
	mkdir -p $(BUILD_DATA_DIR)

data/spgpinfo_sitesym_orbits_affine.json.gz:
	cd data && $(PYTHON) ../generators/cctbx_to_orbits_affine.py

#echo '7ebc884a5f76eacdc511ff41573cfec15fa4f0d3a640ab16a78dca55963f19ef data/spgpinfo_sitesym_orbits_affine.json' | sha256sum -c -

$(BUILD_DATA_DIR)/pointgroup_basics.json.gz: | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_pointgroup_basics.py --output ../$(BUILD_DATA_DIR)/pointgroup_basics.json.gz

data/symmetry_basics.json.gz: generators/symbols-raw.json generators/hall_aliases.json $(BUILD_DATA_DIR)/pointgroup_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_basics_hall.py --pointgroup-basics ../$(BUILD_DATA_DIR)/pointgroup_basics.json.gz

data/symbols.json.gz: generators/symbols-raw.json
	cd data && $(PYTHON) ../generators/generate-symbols.py

data/maximal_subgroup_relations.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_maximal_subgroup_relations.py

$(BUILD_DATA_DIR)/barnighausen_std.json.gz: $(ITA_EDITORIAL_TARGET) data/maximal_subgroup_relations.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_barnighausen_std.py --output ../$(BUILD_DATA_DIR)/barnighausen_std.json.gz

$(BUILD_DATA_DIR)/barnighausen_hall.json.gz: $(ITA_EDITORIAL_TARGET) data/maximal_subgroup_relations.json.gz data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_barnighausen_hall.py --output ../$(BUILD_DATA_DIR)/barnighausen_hall.json.gz

$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz: $(BUILD_DATA_DIR)/barnighausen_std.json.gz data/std_to_hall_entry.json.gz data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_backward_lift_criteria_std.py \
		--barnighausen-std ../$(BUILD_DATA_DIR)/barnighausen_std.json.gz \
		--output ../$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz

$(BUILD_DATA_DIR)/cell_commensurator_std.json.gz: | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_cell_commensurator_std.py --output ../$(BUILD_DATA_DIR)/cell_commensurator_std.json.gz

$(BUILD_DATA_DIR)/cell_commensurator_hall.json.gz: | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_cell_commensurator_hall.py --output ../$(BUILD_DATA_DIR)/cell_commensurator_hall.json.gz

$(BUILD_DATA_DIR)/continuous_euclidian_normalizer_hall.json.gz: data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_continuous_euclidian_normalizer_hall.py --output ../$(BUILD_DATA_DIR)/continuous_euclidian_normalizer_hall.json.gz

data/transformations_hall.json.gz: data/symmetry_basics.json.gz $(BUILD_DATA_DIR)/continuous_euclidian_normalizer_hall.json.gz $(BUILD_DATA_DIR)/cell_commensurator_hall.json.gz $(BUILD_DATA_DIR)/barnighausen_hall.json.gz
	cd data && $(PYTHON) ../generators/generate_transformations_hall.py \
		--continuous-euclidian-normalizer ../$(BUILD_DATA_DIR)/continuous_euclidian_normalizer_hall.json.gz \
		--cell-commensurator ../$(BUILD_DATA_DIR)/cell_commensurator_hall.json.gz \
		--barnighausen ../$(BUILD_DATA_DIR)/barnighausen_hall.json.gz

$(BUILD_DATA_DIR)/continuous_euclidian_normalizer_std.json.gz: data/transformations_hall.json.gz data/std_to_hall_entry.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_continuous_euclidian_normalizer_std.py \
		--transformations-hall transformations_hall.json.gz \
		--std-to-hall std_to_hall_entry.json.gz \
		--output ../$(BUILD_DATA_DIR)/continuous_euclidian_normalizer_std.json.gz

data/transformations_std.json.gz: $(BUILD_DATA_DIR)/barnighausen_std.json.gz $(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz $(BUILD_DATA_DIR)/cell_commensurator_std.json.gz $(BUILD_DATA_DIR)/continuous_euclidian_normalizer_std.json.gz data/transformations_hall.json.gz data/std_to_hall_entry.json.gz
	cd data && $(PYTHON) ../generators/generate_transformations_std.py \
		--barnighausen-std ../$(BUILD_DATA_DIR)/barnighausen_std.json.gz \
		--backward-lift-criteria-std ../$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz \
		--cell-commensurator-std ../$(BUILD_DATA_DIR)/cell_commensurator_std.json.gz \
		--continuous-euclidian-normalizer-std ../$(BUILD_DATA_DIR)/continuous_euclidian_normalizer_std.json.gz \
		--transformations-hall transformations_hall.json.gz \
		--std-to-hall std_to_hall_entry.json.gz

data/std_to_hall_entry.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_std_to_hall_entry.py

data/spglib_settings.json.gz:
	cd data && $(PYTHON) ../generators/generate_spglib_settings.py

data/hall_to_ita_standard_transform.json.gz: data/symmetry_basics.json.gz data/std_to_hall_entry.json.gz
	cd data && $(PYTHON) ../generators/generate_hall_to_ita_standard_transform.py

data/same_group_affine_images_std.json.gz: data/transformations_hall.json.gz data/transformations_std.json.gz data/hall_to_ita_standard_transform.json.gz data/std_to_hall_entry.json.gz
	cd data && $(PYTHON) ../generators/generate_same_group_affine_images_std.py \
		--transformations-std transformations_std.json.gz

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
