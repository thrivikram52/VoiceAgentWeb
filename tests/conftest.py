"""Shared fixtures.

Tests used to monkeypatch each module's `STATE` constant. They cannot any more,
and should not want to: state is per-child now, so a test that wants isolated
state should ask for an isolated *child*. That is also what the code does, which
means the fixture exercises the real path instead of a parallel one.
"""

import pytest

from server import kids


@pytest.fixture
def kid(tmp_path, monkeypatch):
    """A registered child whose whole world is a temporary directory."""
    monkeypatch.setattr(kids, "ROOT", tmp_path / "kids")
    monkeypatch.setattr(kids, "REGISTRY", tmp_path / "kids.json")
    return kids.add(name="Test Child", born="2019-04", gender="boy")


@pytest.fixture
def two_kids(tmp_path, monkeypatch):
    """Two children in the same house. For proving they cannot see each other."""
    monkeypatch.setattr(kids, "ROOT", tmp_path / "kids")
    monkeypatch.setattr(kids, "REGISTRY", tmp_path / "kids.json")
    return (kids.add(name="Alpha", born="2019-04", gender="boy"),
            kids.add(name="Beta", born="2021-09", gender="girl"))
