"""Shared provenance for the book's runnable labs; no fitting or data changes."""
from pathlib import Path
import hashlib
import platform
import sys
from importlib.metadata import version, PackageNotFoundError

def installed_version(package):
    try:return version(package)
    except PackageNotFoundError:return None


def with_environment(record, script):
    """Return a JSON-ready record with the implementation and runtime identified."""
    return {**record, 'environment': {
        'python': platform.python_version(), 'python_implementation': platform.python_implementation(),
        'platform': platform.platform(), 'numpy': installed_version('numpy'), 'matplotlib': installed_version('matplotlib'),
        'default_rng_bit_generator': type(sys.modules['numpy'].random.default_rng(0).bit_generator).__name__ if 'numpy' in sys.modules else None,
        'script': Path(script).name, 'script_sha256': hashlib.sha256(Path(script).read_bytes()).hexdigest(),
        'provenance_helper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'floating_point': 'NumPy float64 / Python binary64 float; platform math library for math.exp',
    }}
