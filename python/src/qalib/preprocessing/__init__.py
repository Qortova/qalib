"""Spectral preprocessing as scikit-learn transformers."""

from ._region import RegionSelect
from ._savgol import SavitzkyGolay
from ._scaling import Autoscale, MeanCenter
from ._scatter import MSC, SNV, Detrend

__all__ = ["MSC", "SNV", "Autoscale", "Detrend", "MeanCenter", "RegionSelect", "SavitzkyGolay"]
