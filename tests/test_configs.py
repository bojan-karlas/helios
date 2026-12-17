"""Config generation + safety tests.

Guards two invariants:
* ``configs/default.yaml`` is in sync with the stage signatures (run
  ``make configs`` if this fails).
* Committed configs never reference a real dataset (no ``dataset:`` block).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from helios.config.introspect import build_default_config
from helios.config.stage_config import load_stage_params

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "configs"
DEFAULT_YAML = CONFIGS_DIR / "default.yaml"


def test_default_config_is_in_sync() -> None:
    committed = yaml.safe_load(DEFAULT_YAML.read_text())
    assert committed == build_default_config(), (
        "configs/default.yaml is stale; run `make configs` to regenerate it."
    )


@pytest.mark.parametrize("key", ["patch_px", "target_mpp", "mitosis_only"])
def test_old_cell_stage_mitosis_settings_have_explicit_migration_error(tmp_path, key):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"prep": {"cells": {key: 0.25}}}))
    with pytest.raises(ValueError, match="moved to prep mitoses"):
        load_stage_params("prep", "cells", config_path=config)


def test_committed_configs_have_no_dataset_block() -> None:
    for path in CONFIGS_DIR.rglob("*.yaml"):
        data = yaml.safe_load(path.read_text())
        if isinstance(data, dict):
            assert "dataset" not in data, (
                f"{path.relative_to(ROOT)} must not reference a dataset; "
                "dataset blocks belong only in gitignored user --config files."
            )


def test_artifact_registry_matches_spec_roles_and_paths() -> None:
    spec = yaml.safe_load((ROOT / "dev/notes/agent/pipeline-spec.yaml").read_text())
    registry = yaml.safe_load((CONFIGS_DIR / "artifacts.yaml").read_text())["artifacts"]
    assert registry == {
        a["id"]: {
            "title": a.get("title"),
            "key": a.get("key", []) or [],
            "format": a.get("format", "bundle"),
            "path": a.get("path"),
            "role": a["role"],
        }
        for a in spec["artifacts"]
    }
