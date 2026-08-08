import os
from pathlib import Path
import subprocess
import sys


def test_serial_modules_import_without_scalapack4py():
    repository = Path(__file__).resolve().parents[2]
    asi_source = Path(os.environ.get("ASI4PY_SOURCE", repository.parent / "asi" / "pyasi" / "src"))
    pythonpath = os.pathsep.join((str(repository), str(asi_source)))
    program = r"""
import importlib.abc
import sys

class BlockScalapack(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'scalapack4py' or fullname.startswith('scalapack4py.'):
            raise ModuleNotFoundError(fullname)
        return None

sys.meta_path.insert(0, BlockScalapack())
import asi4py.pyasi
import embasi.embedding
import embasi.atoms_embedding_asi
import embasi.asi_default_callbacks
import embasi.diis
import embasi.ks_array
assert asi4py.pyasi.ScaLAPACK4py is None
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = pythonpath
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", program],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert result.returncode == 0, result.stdout + result.stderr
