PYTHON ?= python3
IT_EDITORIAL_TARGET := generators/baernighausen_IT_editorial_choices.json
BUILD_DATA_DIR := build-data
SCHEMA_DIR := schemas

.PHONY: data schemas validate test clean format format-check typecheck_pyright typecheck lint

data: data/symmetry_basics.json.gz data/spacegroup_symbols.json.gz data/maximal_subgroup_relations.json.gz data/transformations_hall.json.gz data/transformations_std.json.gz data/std_to_hall_entry.json.gz data/spglib_default_settings.json.gz data/hall_to_it_std_transform.json.gz data/same_space_group_affine_images_std.json.gz data/affine_normalizer_cosets.json.gz

schemas:
	mkdir -p $(SCHEMA_DIR)
	@for f in data/*.json data/*.json.gz; do \
		[ -e "$$f" ] || continue; \
		name=$$(basename "$$f"); \
		stem=$${name%.json.gz}; \
		stem=$${stem%.json}; \
		$(PYTHON) generators/jsonld_to_schema.py "$$f" \
			--output "$(SCHEMA_DIR)/$$stem.schema.json" \
			--schema-base https://schemas.anyterial.se/v0.1; \
	done

validate: schemas
	$(PYTHON) generators/validate_dataset_schemas.py

test:
	$(PYTHON) -m pytest

clean:
	find . -name "*.pyc" -print0 | xargs -0 rm -f
	find . -name "*~" -print0 | xargs -0 rm -f
	find . -name "__pycache__" -print0 | xargs -0 rm -rf
	rm -f data/*.json*
	rm -f $(BUILD_DATA_DIR)/*.json*
	rm -f $(SCHEMA_DIR)/*.schema.json

$(BUILD_DATA_DIR):
	mkdir -p $(BUILD_DATA_DIR)

data/spgpinfo_sitesym_orbits_affine.json.gz:
	cd data && $(PYTHON) ../generators/cctbx_to_orbits_affine.py

#echo '7ebc884a5f76eacdc511ff41573cfec15fa4f0d3a640ab16a78dca55963f19ef data/spgpinfo_sitesym_orbits_affine.json' | sha256sum -c -

$(BUILD_DATA_DIR)/point_group_basics.json.gz: | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_point_group_basics.py --output ../$(BUILD_DATA_DIR)/point_group_basics.json.gz

data/symmetry_basics.json.gz: generators/symbols_source.json generators/hall_aliases.json $(BUILD_DATA_DIR)/point_group_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_basics_hall.py --point-group-basics ../$(BUILD_DATA_DIR)/point_group_basics.json.gz

data/spacegroup_symbols.json.gz: generators/symbols_source.json
	cd data && rm -f symbols.json symbols.json.gz && $(PYTHON) ../generators/generate-symbols.py

data/maximal_subgroup_relations.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_maximal_subgroup_relations.py

$(BUILD_DATA_DIR)/baernighausen_std.json.gz: $(IT_EDITORIAL_TARGET) data/maximal_subgroup_relations.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_baernighausen_std.py --output ../$(BUILD_DATA_DIR)/baernighausen_std.json.gz

$(BUILD_DATA_DIR)/baernighausen_hall.json.gz: $(IT_EDITORIAL_TARGET) data/maximal_subgroup_relations.json.gz data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_baernighausen_hall.py --output ../$(BUILD_DATA_DIR)/baernighausen_hall.json.gz

$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz: $(BUILD_DATA_DIR)/baernighausen_std.json.gz data/std_to_hall_entry.json.gz data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_backward_lift_criteria_std.py \
		--baernighausen-std ../$(BUILD_DATA_DIR)/baernighausen_std.json.gz \
		--output ../$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz

$(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz: | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_isomorphic_subgroups_std.py --output ../$(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz

$(BUILD_DATA_DIR)/isomorphic_subgroups_hall.json.gz: | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_isomorphic_subgroups_hall.py --output ../$(BUILD_DATA_DIR)/isomorphic_subgroups_hall.json.gz

$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz: data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_continuous_euclidean_normalizer_hall.py --output ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz

data/transformations_hall.json.gz: data/symmetry_basics.json.gz $(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz $(BUILD_DATA_DIR)/isomorphic_subgroups_hall.json.gz $(BUILD_DATA_DIR)/baernighausen_hall.json.gz
	cd data && $(PYTHON) ../generators/generate_transformations_hall.py \
		--continuous-euclidean-normalizer ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz \
		--isomorphic-subgroups ../$(BUILD_DATA_DIR)/isomorphic_subgroups_hall.json.gz \
		--baernighausen ../$(BUILD_DATA_DIR)/baernighausen_hall.json.gz

$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz: data/transformations_hall.json.gz data/std_to_hall_entry.json.gz | $(BUILD_DATA_DIR)
	cd data && $(PYTHON) ../generators/generate_continuous_euclidean_normalizer_std.py \
		--transformations-hall transformations_hall.json.gz \
		--std-to-hall std_to_hall_entry.json.gz \
		--output ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz

data/transformations_std.json.gz: $(BUILD_DATA_DIR)/baernighausen_std.json.gz $(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz $(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz $(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz data/transformations_hall.json.gz data/std_to_hall_entry.json.gz
	cd data && $(PYTHON) ../generators/generate_transformations_std.py \
		--baernighausen-std ../$(BUILD_DATA_DIR)/baernighausen_std.json.gz \
		--backward-lift-criteria-std ../$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz \
		--isomorphic-subgroups-std ../$(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz \
		--continuous-euclidean-normalizer-std ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz \
		--transformations-hall transformations_hall.json.gz \
		--std-to-hall std_to_hall_entry.json.gz

data/std_to_hall_entry.json.gz: data/symmetry_basics.json.gz
	cd data && $(PYTHON) ../generators/generate_std_to_hall_entry.py

data/spglib_default_settings.json.gz:
	cd data && $(PYTHON) ../generators/generate_spglib_default_settings.py

data/hall_to_it_std_transform.json.gz: data/symmetry_basics.json.gz data/std_to_hall_entry.json.gz
	cd data && $(PYTHON) ../generators/generate_hall_to_it_std_transform.py

data/same_space_group_affine_images_std.json.gz: data/transformations_hall.json.gz data/transformations_std.json.gz data/hall_to_it_std_transform.json.gz data/std_to_hall_entry.json.gz
	cd data && $(PYTHON) ../generators/generate_same_space_group_affine_images_std.py \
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
