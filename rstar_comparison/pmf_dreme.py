"""Compatibility imports for callers of the former shared INR module."""

from .dreme import DREMEConfig, DREMEModel, ProjectionEncoder, fit_dreme
from .pmf_stinr import PMFSTINRConfig, PMFSTINRModel, TemporalINR, fit_pmf_stinr
from .shared.spline_inr import HashEncoding, Sine, SpatialINR, SplineMotion
