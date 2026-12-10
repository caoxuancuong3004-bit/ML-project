"""Every module in the project skeleton imports (torch-free stubs) and every config parses."""

import importlib
from pathlib import Path

import pytest
import yaml

OPTIONAL_DEPS = {"torch", "transformers"}
ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted(
    ".".join(p.relative_to(ROOT).with_suffix("").parts)
    for p in (ROOT / "src").rglob("*.py")
    if p.name != "__init__.py"
)


@pytest.mark.parametrize("mod", MODULES)
def test_imports(mod):
    try:
        importlib.import_module(mod)
    except ModuleNotFoundError as e:  # model code needs torch; CI light install may lack it
        if e.name in OPTIONAL_DEPS:
            pytest.skip(f"{mod} needs {e.name}")
        raise


@pytest.mark.parametrize("cfg", sorted((ROOT / "configs").rglob("*.yaml")), ids=lambda p: p.name)
def test_configs_parse(cfg):
    assert isinstance(yaml.safe_load(cfg.read_text(encoding="utf-8")), dict)
