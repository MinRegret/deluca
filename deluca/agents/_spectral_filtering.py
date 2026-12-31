"""Compatibility import for the original DeLuca predictor."""

from deluca.predictors import SpectralFiltering
from deluca.agents.core import AgentRegistry

AgentRegistry["SpectralFiltering"] = SpectralFiltering

__all__ = ["SpectralFiltering"]
