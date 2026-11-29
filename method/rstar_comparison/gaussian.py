"""Compatibility imports for callers of the former radiative Gaussian module."""

from .pmf_stgr import MotionEncoder, PMFSTGR, PMFSTGRConfig, fit_pmf_stgr
from .shared.gaussian_ops import Detector, RadiativeGaussians, VoxelGrid, gaussian_line_integrals
from .tg_field import HashEncoding, ResidualFlow, TGDeformation, TGField, TGFieldConfig, fit_tg_field
