"""Modal Residual Flow Matching, independent of application-specific data."""

from .adaptation import (
    AdaptationFit,
    ScaleTransportAdapter,
    bures_transport_matrix,
)
from .gaussian_reference import GaussianReference
from .residual_flow import MoRF, MoRFConfig
from .types import PosteriorSamples

__all__ = [
    "AdaptationFit",
    "GaussianReference",
    "MoRF",
    "MoRFConfig",
    "PosteriorSamples",
    "ScaleTransportAdapter",
    "bures_transport_matrix",
]
