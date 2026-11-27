"""Every module in the project skeleton imports (torch-free stubs) and every config parses."""

import importlib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted(
    ".".join(p.relative_to(ROOT).with_suffix("").parts)
    for p in (ROOT / "src").rglob("*.py")
    if p.name != "__init__.py"
)


@pytest.mark.parametrize("mod", MODULES)
def test_imports(mod):
    importlib.import_module(mod)


@pytest.mark.parametrize("cfg", sorted((ROOT / "configs").rglob("*.yaml")), ids=lambda p: p.name)
def test_configs_parse(cfg):
    assert isinstance(yaml.safe_load(cfg.read_text(encoding="utf-8")), dict)
