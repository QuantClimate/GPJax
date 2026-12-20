"""Internal numeric constants for GPJax, stored as fields of ``Constant``.

What stays where it is used instead is in ``CODING_STANDARDS.md`` ("User
choices are settings or arguments; constants live in one place").
"""

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class _Constant:
    # Time and calendar conversion.

    SECONDS_PER_DAY: float = 86_400.0
    """The number of seconds in a day, used to convert timedeltas to float days."""

    # Generalised extreme value (GEV) distribution and likelihoods.

    EULER_GAMMA: float = 0.5772156649015329
    """The Euler-Mascheroni constant, used in the GEV mean near shape zero."""

    GEV_SERIES_THRESHOLD: float = 0.05
    """Cutoff on ``|xi|`` below which GEV formulas switch to power-series
    expansions around ``xi = 0`` to avoid catastrophic cancellation."""

    GEV_CONTINUATION_LOWER_U: float = -5.0
    """Lower reduced-variate junction ``u_lo`` for smooth GEV support continuation."""

    GEV_CONTINUATION_UPPER_T: float = 1e-2
    """Upper support-margin coefficient ``t_hi / (1 + xi)`` for smooth GEV
    support continuation when ``xi < 0``."""

    GEV_CDF_UNDERFLOW_U: float = -8.0
    """Reduced-variate cutoff below which ``exp(-exp(-u))`` underflows to zero
    in float64."""

    GEV_SHAPE_LOWER: float = -0.5
    """Default lower bound for the GEV shape parameter ``xi``."""

    GEV_SHAPE_UPPER: float = 0.5
    """Default upper bound for the GEV shape parameter ``xi``, below which the
    variance is finite."""

    INV_PROBIT_JITTER: float = 1e-3
    """Margin that keeps :func:`gpjax.likelihoods.inv_probit` strictly inside
    ``(0, 1)``."""

    # Kernels and state-space numerical guards.

    EUCLIDEAN_DISTANCE_FLOOR: float = 1e-36
    """Lower bound on squared distance before taking the square root, so the
    gradient stays finite at coincident inputs."""

    ARCCOSINE_JITTER: float = 1e-15
    """Margin that pulls ``cos(theta)`` strictly inside ``(-1, 1)`` before
    ``arccos`` in the arc-cosine kernel."""

    SOBOL_INACTIVE_TOLERANCE: float = 1e-6
    """Threshold below which a kernel lengthscale or variance is treated as
    numerically inactive in OAK Sobol index calculations."""

    NORMALISING_FLOW_SHIFT_OFFSET: float = 1e-3
    """Positive shift added before the log transform when fitting an OAK
    normalising flow."""

    BESSEL_SMALL_ARG_THRESHOLD: float = 1e-8
    """Argument cutoff at or below which scaled modified Bessel functions use
    the small-argument power series instead of Miller's downward recurrence."""

    # OILMM initialisation.

    OILMM_INITIAL_MIXING_STD: float = 0.1
    """Standard deviation of the random unconstrained mixing matrix at OILMM
    initialisation."""

    OILMM_INITIAL_LATENT_NOISE_VARIANCE: float = 1e-2
    """Starting diagonal latent noise variance for OILMM (1% of unit
    observation noise variance, because softplus cannot train from zero)."""

    OILMM_EIGENVALUE_FLOOR: float = 1e-6
    """Lower bound applied to empirical output covariance eigenvalues during
    PCA initialisation of OILMM."""


Constant: Final[_Constant] = _Constant()
"""Internal numeric constants for GPJax."""
