.DEFAULT_GOAL := data-json
PYTHON ?= python3
SRC_DIR := $(CURDIR)/src
RUN_MODULE := PYTHONPATH="$(SRC_DIR)$(if $(PYTHONPATH),:$(PYTHONPATH))" $(PYTHON) -m
IT_EDITORIAL_TARGET := src/data_generators/baernighausen_IT_editorial_choices.json
BUILD_DATA_DIR := build-data
SCHEMA_DIR := schemas
# Checked-out httk-schemas definitions (git submodule). They determine the
# JSON-LD @context of every output and the dataset schemas.
HTTK_SCHEMA_DEFS := dependencies/schemas/httk-schemas/defs/v0.1
HTTK_SCHEMA_SOURCES := $(wildcard $(HTTK_SCHEMA_DEFS)/datasets/*.json \
	$(HTTK_SCHEMA_DEFS)/properties/spacegroups/*.json \
	$(HTTK_SCHEMA_DEFS)/properties/pointgroups/*.json \
	$(HTTK_SCHEMA_DEFS)/properties/transformations/*.json \
	$(HTTK_SCHEMA_DEFS)/properties/symmetry/*.json)
# Not a JSON-LD dataset and not part of the published interface (see below).
LEGACY_DATA_STEM := spgpinfo_sitesym_orbits_affine
JSON_ARTIFACTS := \
	data/symmetry_basics.json.gz \
	data/symmetry_basics_hm_entry.json.gz \
	data/spacegroup_symbols.json.gz \
	data/maximal_subgroup_relations.json.gz \
	data/transformations_hm_entry.json.gz \
	data/transformations_std.json.gz \
	data/affine_normalizer_cosets.json.gz \
	data/spacegroup_setting_transforms.json.gz \
	data/baernighausen_std.json.gz \
	data/backward_lift_criteria_std.json.gz \
	data/isomorphic_subgroups_std.json.gz \
	data/continuous_euclidean_normalizer_std.json.gz \
	data/same_space_group_affine_images_std.json.gz \
	data/same_space_group_affine_images_triclinic_std.json.gz
SQLAR_ARTIFACTS := $(JSON_ARTIFACTS:.json.gz=.sqlar)

# Every generator output depends on source and bundled inputs, including shared
# arithmetic/serialization helpers and the schema definitions. Conservative
# invalidation prevents stale tables. The same file set enters the source
# fingerprint recorded in every output (json_io._source_fingerprint).
GENERATOR_SOURCES := $(wildcard src/data_generators/*.py src/data_generators/*.json) pyproject.toml Makefile $(HTTK_SCHEMA_SOURCES)
BUILD_JSON_ARTIFACTS := $(addprefix $(BUILD_DATA_DIR)/,point_group_basics.json.gz baernighausen_std.json.gz baernighausen_hall.json.gz backward_lift_criteria_std.json.gz isomorphic_subgroups_std.json.gz isomorphic_subgroups_hall.json.gz continuous_euclidean_normalizer_hall.json.gz continuous_euclidean_normalizer_std.json.gz)
$(JSON_ARTIFACTS) $(BUILD_JSON_ARTIFACTS) data/spgpinfo_sitesym_orbits_affine.json.gz: $(GENERATOR_SOURCES)

.PHONY: data data-json remove-compat-splits check-submodule schemas validate validate-json test clean format format-check typecheck_pyright typecheck lint

# `data-json` builds the JSON-LD files only; `data` additionally builds their
# SQLite-archive twins, which needs the `sqlar` extra (httk-core).
data-json: check-submodule remove-compat-splits $(JSON_ARTIFACTS)

data: data-json $(SQLAR_ARTIFACTS)

check-submodule:
	@test -d $(HTTK_SCHEMA_DEFS)/properties/spacegroups || { \
		echo "error: the httk-schemas submodule is not checked out ($(HTTK_SCHEMA_DEFS) is missing)."; \
		echo "       Run: git submodule update --init --recursive"; \
		exit 1; }

remove-compat-splits:
	rm -f data/std_to_hall_entry.json data/std_to_hall_entry.json.gz
	rm -f data/spglib_default_settings.json data/spglib_default_settings.json.gz
	rm -f data/hall_to_it_std_transform.json data/hall_to_it_std_transform.json.gz
	rm -f data/transformations_hall.json data/transformations_hall.json.gz

# Regenerate every dataset schema. Schemas from an earlier run are removed
# first and any failure aborts, so a stale schema can never be validated against.
schemas: check-submodule
	mkdir -p $(SCHEMA_DIR)
	rm -f $(SCHEMA_DIR)/*.schema.json
	@set -e; for f in data/*.json data/*.json.gz; do \
		[ -e "$$f" ] || continue; \
		name=$$(basename "$$f"); \
		stem=$${name%.json.gz}; \
		stem=$${stem%.json}; \
		if [ "$$stem" = "$(LEGACY_DATA_STEM)" ]; then \
			echo "Skipping legacy file without a schema: $$f"; \
			continue; \
		fi; \
		$(RUN_MODULE) data_generators.jsonld_to_schema "$$f" \
			--output "$(SCHEMA_DIR)/$$stem.schema.json" \
			--schema-base https://schemas.httk.org/defs/v0.1; \
	done

# Release gate for the JSON-LD files: strict dataset schemas, index integrity,
# provenance (current sources, dependency versions and input checksums), and
# the JSON-LD round trip (expansion followed by compaction returns the file;
# a deterministic sample of each file, `--full` checks every value).
validate-json: schemas
	$(RUN_MODULE) data_generators.validate_dataset_schemas --check-provenance
	$(RUN_MODULE) data_generators.validate_jsonld_roundtrip --directory data --directory $(BUILD_DATA_DIR)

# Full release gate: `validate-json` plus the SQLite-archive twins written by
# `make data`. Fails if the twins or the `sqlar` extra are missing.
validate: validate-json
	$(RUN_MODULE) data_generators.validate_sqlar_twins

test:
	PYTHONPATH="$(SRC_DIR)$(if $(PYTHONPATH),:$(PYTHONPATH))" $(PYTHON) -m pytest

# Only this repository's own sources are swept; virtual environments and the
# schema submodule are left alone.
clean:
	find src tests -name "*.pyc" -print0 | xargs -0 rm -f
	find src tests -name "*~" -print0 | xargs -0 rm -f
	find src tests -name "__pycache__" -print0 | xargs -0 rm -rf
	rm -f ./*~
	rm -f data/*.json*
	rm -f data/*.sqlar
	rm -f $(BUILD_DATA_DIR)/*.json*
	rm -f $(SCHEMA_DIR)/*.schema.json

$(BUILD_DATA_DIR):
	mkdir -p $(BUILD_DATA_DIR)

# Legacy datafile, intentionally NOT part of the `data` target. It is kept only
# to feed a legacy downstream system and must be built on demand:
#   make data/spgpinfo_sitesym_orbits_affine.json.gz
# Do not add it to `data` or treat it as part of the current public interface.
data/spgpinfo_sitesym_orbits_affine.json.gz:
	cd data && $(RUN_MODULE) data_generators.cctbx_to_orbits_affine

#echo '7ebc884a5f76eacdc511ff41573cfec15fa4f0d3a640ab16a78dca55963f19ef data/spgpinfo_sitesym_orbits_affine.json' | sha256sum -c -

$(BUILD_DATA_DIR)/point_group_basics.json.gz: | $(BUILD_DATA_DIR)
	cd data && $(RUN_MODULE) data_generators.generate_point_group_basics --output ../$(BUILD_DATA_DIR)/point_group_basics.json.gz

data/symmetry_basics.json.gz: src/data_generators/symbols_source.json src/data_generators/hall_aliases.json $(BUILD_DATA_DIR)/point_group_basics.json.gz
	cd data && $(RUN_MODULE) data_generators.generate_basics_hall --point-group-basics ../$(BUILD_DATA_DIR)/point_group_basics.json.gz

data/symmetry_basics_hm_entry.json.gz: data/symmetry_basics.json.gz
	cd data && $(RUN_MODULE) data_generators.generate_symmetry_basics_hm_entry --symmetry-basics symmetry_basics.json.gz

data/spacegroup_symbols.json.gz: src/data_generators/symbols_source.json
	cd data && rm -f symbols.json symbols.json.gz && $(RUN_MODULE) data_generators.generate_symbols

data/maximal_subgroup_relations.json.gz: data/symmetry_basics.json.gz
	cd data && $(RUN_MODULE) data_generators.generate_maximal_subgroup_relations

$(BUILD_DATA_DIR)/baernighausen_std.json.gz: $(IT_EDITORIAL_TARGET) data/maximal_subgroup_relations.json.gz | $(BUILD_DATA_DIR)
	cd data && $(RUN_MODULE) data_generators.generate_baernighausen_std --output ../$(BUILD_DATA_DIR)/baernighausen_std.json.gz

$(BUILD_DATA_DIR)/baernighausen_hall.json.gz: $(IT_EDITORIAL_TARGET) data/maximal_subgroup_relations.json.gz data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(RUN_MODULE) data_generators.generate_baernighausen_hall --output ../$(BUILD_DATA_DIR)/baernighausen_hall.json.gz

$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz: $(BUILD_DATA_DIR)/baernighausen_std.json.gz data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(RUN_MODULE) data_generators.generate_backward_lift_criteria_std \
		--baernighausen-std ../$(BUILD_DATA_DIR)/baernighausen_std.json.gz \
		--output ../$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz

$(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz: | $(BUILD_DATA_DIR)
	cd data && $(RUN_MODULE) data_generators.generate_isomorphic_subgroups_std --output ../$(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz

$(BUILD_DATA_DIR)/isomorphic_subgroups_hall.json.gz: $(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(RUN_MODULE) data_generators.generate_isomorphic_subgroups_hall \
		--isomorphic-subgroups-std ../$(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz \
		--output ../$(BUILD_DATA_DIR)/isomorphic_subgroups_hall.json.gz

$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz: data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(RUN_MODULE) data_generators.generate_continuous_euclidean_normalizer_hall --output ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz

data/transformations_hm_entry.json.gz: data/symmetry_basics.json.gz data/affine_normalizer_cosets.json.gz $(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz $(BUILD_DATA_DIR)/isomorphic_subgroups_hall.json.gz $(BUILD_DATA_DIR)/baernighausen_hall.json.gz
	cd data && rm -f transformations_hall.json transformations_hall.json.gz && $(RUN_MODULE) data_generators.generate_transformations_hm_entry \
		--continuous-euclidean-normalizer ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz \
		--isomorphic-subgroups ../$(BUILD_DATA_DIR)/isomorphic_subgroups_hall.json.gz \
		--baernighausen ../$(BUILD_DATA_DIR)/baernighausen_hall.json.gz

$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz: $(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz data/symmetry_basics.json.gz | $(BUILD_DATA_DIR)
	cd data && $(RUN_MODULE) data_generators.generate_continuous_euclidean_normalizer_std \
		--continuous-euclidean-normalizer-hall ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_hall.json.gz \
		--symmetry-basics symmetry_basics.json.gz \
		--output ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz

data/transformations_std.json.gz: $(BUILD_DATA_DIR)/baernighausen_std.json.gz $(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz $(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz $(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz data/transformations_hm_entry.json.gz data/symmetry_basics.json.gz
	cd data && $(RUN_MODULE) data_generators.generate_transformations_std \
		--baernighausen-std ../$(BUILD_DATA_DIR)/baernighausen_std.json.gz \
		--backward-lift-criteria-std ../$(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz \
		--isomorphic-subgroups-std ../$(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz \
		--continuous-euclidean-normalizer-std ../$(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz \
		--transformations-hm-entry transformations_hm_entry.json.gz \
		--symmetry-basics symmetry_basics.json.gz

data/affine_normalizer_cosets.json.gz: data/symmetry_basics.json.gz
	cd data && $(RUN_MODULE) data_generators.generate_affine_normalizer_cosets

data/spacegroup_setting_transforms.json.gz: data/symmetry_basics.json.gz src/data_generators/generate_spacegroup_setting_transforms.py
	$(RUN_MODULE) data_generators.generate_spacegroup_setting_transforms --symmetry-basics data/symmetry_basics.json.gz --output $@

data/baernighausen_std.json.gz: $(BUILD_DATA_DIR)/baernighausen_std.json.gz src/data_generators/generate_std_concern_datasets.py
	$(RUN_MODULE) data_generators.generate_std_concern_datasets --dataset baernighausen_std --output-dir data --build-data-dir $(BUILD_DATA_DIR)

data/backward_lift_criteria_std.json.gz: $(BUILD_DATA_DIR)/backward_lift_criteria_std.json.gz src/data_generators/generate_std_concern_datasets.py
	$(RUN_MODULE) data_generators.generate_std_concern_datasets --dataset backward_lift_criteria_std --output-dir data --build-data-dir $(BUILD_DATA_DIR)

data/isomorphic_subgroups_std.json.gz: $(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz src/data_generators/generate_std_concern_datasets.py
	$(RUN_MODULE) data_generators.generate_std_concern_datasets --dataset isomorphic_subgroups_std --output-dir data --build-data-dir $(BUILD_DATA_DIR)

data/continuous_euclidean_normalizer_std.json.gz: $(BUILD_DATA_DIR)/continuous_euclidean_normalizer_std.json.gz src/data_generators/generate_std_concern_datasets.py
	$(RUN_MODULE) data_generators.generate_std_concern_datasets --dataset continuous_euclidean_normalizer_std --output-dir data --build-data-dir $(BUILD_DATA_DIR)

# Same-space-group affine images, IT 3-230 and (in a file of its own, because
# it is several times larger) IT 1-2. Each rule builds only its own IT numbers.
data/same_space_group_affine_images_std.json.gz data/same_space_group_affine_images_triclinic_std.json.gz: $(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz data/symmetry_basics.json.gz src/data_generators/generate_same_space_group_affine_images_std.py
	$(RUN_MODULE) data_generators.generate_same_space_group_affine_images_std \
		--dataset $(patsubst data/%.json.gz,%,$@) \
		--isomorphic-subgroups-std $(BUILD_DATA_DIR)/isomorphic_subgroups_std.json.gz \
		--symmetry-basics data/symmetry_basics.json.gz \
		--output-dir data

data/%.sqlar: data/%.json.gz src/data_generators/jsonld_to_sqlar.py
	$(RUN_MODULE) data_generators.jsonld_to_sqlar $<

format:
	$(PYTHON) -m ruff check src tests --select F401 --fix
	$(PYTHON) -m isort src tests
	$(PYTHON) -m black src tests

format-check:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m isort --check-only src tests
	$(PYTHON) -m black --check src tests

typecheck_pyright:
	$(PYTHON) -m pyright

typecheck:
	$(PYTHON) -m mypy

lint:
	$(PYTHON) -m ruff check src tests
