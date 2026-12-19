"""State-space (Markovian) Gaussian processes for GPJax.

See plans/2026-04-21-state-space-gps-design.md for the full design.
"""

from gpjax.state_space.fit import fit, fit_lbfgs, fit_scipy
from gpjax.state_space.gps import StateSpaceConjugateModel, StateSpacePrior
from gpjax.state_space.kernels import TruncatedPeriodic, to_sde
from gpjax.state_space.objectives import state_space_mll
from gpjax.state_space.spatiotemporal import (
    SpatioTemporalDataset,
    SpatioTemporalPosterior,
    SpatioTemporalSDE,
    SpatioTemporalVariationalGaussian,
    fit_spatiotemporal,
    pack_spatiotemporal_dataset,
    spatiotemporal_elbo,
)

__all__ = [
    "SpatioTemporalDataset",
    "SpatioTemporalPosterior",
    "SpatioTemporalSDE",
    "SpatioTemporalVariationalGaussian",
    "StateSpaceConjugateModel",
    "StateSpacePrior",
    "TruncatedPeriodic",
    "fit",
    "fit_lbfgs",
    "fit_scipy",
    "fit_spatiotemporal",
    "pack_spatiotemporal_dataset",
    "spatiotemporal_elbo",
    "state_space_mll",
    "to_sde",
]
