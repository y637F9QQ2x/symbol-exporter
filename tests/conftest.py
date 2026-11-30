"""Test bootstrap.

The fake ``binaryninja`` package must win every import, so any real Binary
Ninja modules are dropped from ``sys.modules`` and the fake's directory is put
at the front of ``sys.path`` here, at conftest import time, before any test
module imports the plugin.  The repository root (which contains the plugin
package directory) follows.
"""

from __future__ import annotations

import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FAKE_BN = os.path.join(HERE, "fake_binaryninja")

for _name in [name for name in sys.modules if name == "binaryninja" or name.startswith("binaryninja.")]:
    del sys.modules[_name]
for _path in (ROOT, FAKE_BN):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import binaryninja  # noqa: E402  (must resolve to the fake package)
import pytest  # noqa: E402

assert getattr(binaryninja, "IS_FAKE", False), "tests must run against the fake binaryninja package"
assert os.path.dirname(os.path.dirname(os.path.abspath(binaryninja.__file__))) == FAKE_BN

#: Seed shared by every randomised test so failures are reproducible.
SEED = 42


@pytest.fixture(autouse=True)
def _fresh_fake_binaryninja():
    """Reset recorded fake-BN state around every test."""
    binaryninja._reset()
    yield
    binaryninja._reset()


@pytest.fixture
def bn():
    return binaryninja


@pytest.fixture
def rng():
    return random.Random(SEED)
