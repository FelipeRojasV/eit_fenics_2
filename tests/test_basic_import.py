"""Pruebas básicas de importación del paquete."""

import eit_lib


def test_package_imports():
    assert eit_lib is not None


def test_version_is_string():
    assert isinstance(eit_lib.__version__, str)
    parts = eit_lib.__version__.split(".")
    assert len(parts) >= 2
    assert all(p.isdigit() for p in parts[:2])
