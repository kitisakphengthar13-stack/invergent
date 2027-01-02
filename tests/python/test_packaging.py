import importlib.metadata
import importlib.util
import runpy
from pathlib import Path

import pytest


def test_conflicting_distributions(monkeypatch):
    spec = importlib.util.find_spec("invergent")

    if spec is not None and spec.submodule_search_locations is not None:
        initializer = Path(spec.origin)
    else:
        # Source builds import the extension directly.
        initializer = Path(__file__).resolve().parents[2] / "python/invergent/__init__.py"

    distribution = importlib.metadata.distribution

    def installed_distribution(name):
        if name in ("invergent", "invergent-cu13"):
            return object()
        return distribution(name)

    monkeypatch.setattr(importlib.metadata, "distribution", installed_distribution)

    with pytest.raises(ImportError, match="cannot be installed together"):
        runpy.run_path(str(initializer))
