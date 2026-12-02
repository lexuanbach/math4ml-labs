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


def configure_plot_fonts():
    """Use the manuscript's T1 Latin Modern text and math through LaTeX.

    Requires latex, dvipng, and the lmodern/type1cm/type1ec TeX packages.
    No silent font fallback: missing tools should be fixed before rendering.
    """
    import shutil
    import matplotlib as mpl
    missing = [name for name in ('latex', 'dvipng') if shutil.which(name) is None]
    if missing:
        raise RuntimeError('Book-font rendering requires ' + ', '.join(missing)
                           + '; install the TeX dependencies in README.md.')
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Computer Modern Roman'],
        'text.usetex': True,
        'text.latex.preamble': r"""
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\DeclareUnicodeCharacter{03BB}{\ensuremath{\lambda}}
\DeclareUnicodeCharacter{03C3}{\ensuremath{\sigma}}
\DeclareUnicodeCharacter{03C6}{\ensuremath{\phi}}
\DeclareUnicodeCharacter{03C1}{\ensuremath{\rho}}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{2264}{\ensuremath{\leq}}
\DeclareUnicodeCharacter{221A}{\ensuremath{\surd}}
\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}
\DeclareUnicodeCharacter{00B2}{\ensuremath{{}^2}}
\DeclareUnicodeCharacter{2081}{\ensuremath{{}_1}}
\DeclareUnicodeCharacter{2082}{\ensuremath{{}_2}}
""",
    })
