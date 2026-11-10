"""Herschel: open-source chemometrics for spectroscopy.

Submodules load on first use, so ``import herschel.runtime`` needs NumPy only.
"""

from importlib import import_module

__version__ = "0.0.1.dev0"

_ATTRIBUTES = {
    "Axis": "._axis",
    "SpectralPipeline": ".pipeline",
    "Diagnostics": ".pipeline",
    "save_model": ".modelfile",
    "dumps_model": ".modelfile",
}
_SUBMODULES = ("diagnostics", "metrics", "modelfile", "models", "pipeline", "preprocessing",
               "runtime", "validation")

__all__ = ["__version__", *_ATTRIBUTES, *_SUBMODULES]


def __getattr__(name):
    if name in _ATTRIBUTES:
        return getattr(import_module(_ATTRIBUTES[name], __name__), name)
    if name in _SUBMODULES:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module 'herschel' has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
