"""Shared fixtures for tests/eval (rootless tests: no __init__.py)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "contract_fixture"


@pytest.fixture(scope="session")
def contract_fixture_dir() -> Path:
    """Hand-written 1-question dataset (q01: 141 variants, 170 cells) following dataset_schema v1.1."""
    return CONTRACT_FIXTURE


@pytest.fixture(scope="session")
def contract_ds(contract_fixture_dir):
    from catbias_eval.dataset import load_dataset

    return load_dataset(contract_fixture_dir)


@pytest.fixture(scope="session")
def standin_dir() -> Path:
    """``outputs/standin/v2`` (built via ``catbias_eval.sim.standin_dataset`` if needed), else skip."""
    d = REPO_ROOT / "outputs" / "standin" / "v2"
    if (d / "catbias_v2.parquet").exists():
        return d
    if importlib.util.find_spec("catbias_eval.sim.standin_dataset") is None:
        pytest.skip("catbias_eval.sim.standin_dataset not available")
    subprocess.run([sys.executable, "-m", "catbias_eval.sim.standin_dataset"], cwd=REPO_ROOT, check=True)
    if not (d / "catbias_v2.parquet").exists():
        pytest.skip("stand-in dataset could not be built")
    return d


def pytest_configure(config):
    """Register Lead A's custom markers (pyproject is owned by Lead B)."""
    config.addinivalue_line("markers", "embeddings: loads real embedding models (CPU/GPU, slow)")
    config.addinivalue_line("markers", "slow: long-running test (calibration, multi-seed acceptance)")
