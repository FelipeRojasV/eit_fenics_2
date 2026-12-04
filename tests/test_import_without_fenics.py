"""Verifica la importación independiente de FEniCS."""

import subprocess
import sys
import textwrap


def test_import_without_fenics():
    script = textwrap.dedent("""
        import sys

        blocked = {"fenics", "dolfin", "ufl", "ffc", "petsc4py"}

        class BlockFEniCS:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in blocked:
                    raise ImportError(fullname)
                return None

        sys.meta_path.insert(0, BlockFEniCS())

        import eit_lib

        assert eit_lib.__version__ == "0.1.0"

        try:
            import fenics
        except ImportError:
            pass
        else:
            raise AssertionError("El bloqueo no funcionó")

        print("OK")
    """)

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout
