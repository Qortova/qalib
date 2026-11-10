"""Latent-variable models: PCA, PLS, PCR and PLS-DA."""

from ._base import ConvergenceError
from ._pca import PCA
from ._pls import PCR, PLS
from ._plsda import PLSDA

__all__ = ["PCA", "PCR", "PLS", "PLSDA", "ConvergenceError"]
