"""Foveal re-encoding (FoRE) for frozen vision backbones."""

from .api import FoRE, load_fore
from .model import FoREModulator

__all__ = ["FoRE", "FoREModulator", "load_fore"]
