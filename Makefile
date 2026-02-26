PYTHON ?= python3

data: data/spgpinfo_sitesym_orbits_affine.json data/spacegroup_data.json data/group_to_subgroup_map.json data/barnighausen_hall.json

clean:
	find . -name "*.pyc" -print0 | xargs -0 rm -f
	find . -name "*~" -print0 | xargs -0 rm -f
	find . -name "__pycache__" -print0 | xargs -0 rm -rf

data/spgpinfo_sitesym_orbits_affine.json:
	cd data && $(PYTHON) ../generators/cctbx_to_orbits_affine.py

#echo '7ebc884a5f76eacdc511ff41573cfec15fa4f0d3a640ab16a78dca55963f19ef data/spgpinfo_sitesym_orbits_affine.json' | sha256sum -c -

data/spacegroup_data.json:
	cd data && $(PYTHON) ../generators/extract_spacegroup_data.py

data/group_to_subgroup_map.json: data/spacegroup_data.json
	cd data && $(PYTHON) ../generators/generate_group_to_subgroup_map.py

data/barnighausen_hall.json: data/spacegroup_data.json data/group_to_subgroup_map.json
	cd data && $(PYTHON) ../generators/generate_barnighausen_hall.py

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
