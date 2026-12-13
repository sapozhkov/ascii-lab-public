"""Load the depth rasterizer for the whale mesh."""

import ctypes
import hashlib
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def rasterizer():
    source = Path(__file__).with_name("triangles.c")
    version = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / f"whale-depth-{version}.so"
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            compiled = Path(folder) / path.name
            subprocess.run(["cc", "-shared", "-fPIC", "-O3", str(source),
                            "-o", str(compiled), "-lm"], check=True)
            compiled.replace(path)
    library = ctypes.CDLL(str(path))
    raster = library.rasterize
    floating = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    byte = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    raster.argtypes = [floating, byte, byte, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       floating, byte, byte]
    raster.restype = None
    return raster
