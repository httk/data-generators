from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
GOOD_DATASET = ROOT / "data" / "symmetry_basics.json.gz"


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    return env


def _load_json_gz(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json_gz(path: Path, value: dict) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)


def _generate_schema(temp_data: Path, schema_path: Path) -> None:
    schema_result = subprocess.run(
        [
            sys.executable,
            "-m",
            "data_generators.jsonld_to_schema",
            str(temp_data),
            "--output",
            str(schema_path),
        ],
        cwd=ROOT,
        env=_subprocess_env(),
        check=False,
        capture_output=True,
        text=True,
    )
    assert schema_result.returncode == 0, schema_result.stderr or schema_result.stdout
    assert schema_path.exists()


def _run_validator(data_dir: Path, schema_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "data_generators.validate_dataset_schemas",
            "--data-dir",
            str(data_dir),
            "--schema-dir",
            str(schema_dir),
            "--file",
            "symmetry_basics.json.gz",
        ],
        cwd=ROOT,
        env=_subprocess_env(),
        check=False,
        capture_output=True,
        text=True,
    )


def test_schema_validator_rejects_type_change(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()

    temp_data = data_dir / "symmetry_basics.json.gz"
    shutil.copy2(GOOD_DATASET, temp_data)

    schema_path = schema_dir / "symmetry_basics.schema.json"
    _generate_schema(temp_data, schema_path)

    dataset = _load_json_gz(temp_data)
    spacegroup = dataset["data"]["spacegroups"][0]
    original_value = spacegroup["centering_translations_xyz"][0]
    assert isinstance(original_value, str)
    spacegroup["centering_translations_xyz"][0] = 0.0
    _write_json_gz(temp_data, dataset)

    validation_result = _run_validator(data_dir, schema_dir)

    assert validation_result.returncode != 0
    combined_output = validation_result.stdout + validation_result.stderr
    assert "symmetry_basics.json.gz" in combined_output
    assert "Total failures:" in combined_output


def test_schema_validator_rejects_indicies_type_change(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()

    temp_data = data_dir / "symmetry_basics.json.gz"
    shutil.copy2(GOOD_DATASET, temp_data)

    schema_path = schema_dir / "symmetry_basics.schema.json"
    _generate_schema(temp_data, schema_path)

    dataset = _load_json_gz(temp_data)
    indicies = dataset["indicies"]["index_hall_entry_to_spacegroups"]
    first_key = next(iter(indicies))
    assert isinstance(indicies[first_key], int)
    indicies[first_key] = "0"
    _write_json_gz(temp_data, dataset)

    validation_result = _run_validator(data_dir, schema_dir)

    assert validation_result.returncode != 0
    combined_output = validation_result.stdout + validation_result.stderr
    assert "symmetry_basics.json.gz" in combined_output
    assert "Total failures:" in combined_output
