r"""The Gaussian process of the ClimateBench baseline, in GPJax.

The reference (``baseline_models/ClimateBenchGP_tas.ipynb`` in
https://github.com/duncanwp/ClimateBench) fits one GPflow ``GPR`` to a matrix
``Y`` with one column for each grid cell. All columns share the kernel, the
constant mean and the noise variance. In GPJax, a ``Dataset`` whose ``y`` has
one column for each grid cell gives the same model: the columns are
independent outputs of one exact Gaussian process (see
:class:`gpjax.conditioning.ExactPosterior`).

The kernel is a sum of four Matérn-3/2 kernels, one for each group of inputs:

.. math::

    k(x, x') = k_{\mathrm{CO_2}}(x_0, x'_0) + k_{\mathrm{CH_4}}(x_1, x'_1)
        + k_{\mathrm{BC}}(x_{2:7}, x'_{2:7}) + k_{\mathrm{SO_2}}(x_{7:12}, x'_{7:12}),

where the black carbon and sulphur dioxide kernels have one lengthscale for
each principal component. The starting values are those of GPflow: variance
1 and lengthscale 1 for each kernel, a constant mean of 0 and a noise variance
of 1.
"""

import equinox as eqx
import gpjax as gpx
import jax
import jax.numpy as jnp
import numpy as np

CO2_COLUMNS = [0]
CH4_COLUMNS = [1]
BLACK_CARBON_COLUMNS = [2, 3, 4, 5, 6]
SULPHUR_DIOXIDE_COLUMNS = [7, 8, 9, 10, 11]

REFERENCE_MAX_ITERS = 1000
"""The iteration limit of the reference's L-BFGS-B run (``maxiter=1000``)."""


def climatebench_kernel() -> gpx.kernels.SumKernel:
    """The sum of four Matérn-3/2 kernels over the input groups of the reference."""
    return (
        gpx.kernels.Matern32(active_dims=CO2_COLUMNS)
        + gpx.kernels.Matern32(active_dims=CH4_COLUMNS)
        + gpx.kernels.Matern32(
            active_dims=BLACK_CARBON_COLUMNS,
            lengthscale=jnp.ones(len(BLACK_CARBON_COLUMNS)),
        )
        + gpx.kernels.Matern32(
            active_dims=SULPHUR_DIOXIDE_COLUMNS,
            lengthscale=jnp.ones(len(SULPHUR_DIOXIDE_COLUMNS)),
        )
    )


def climatebench_model() -> gpx.gps.ConjugateModel:
    """The reference model before the fit: the kernel, a constant mean and Gaussian noise."""
    prior = gpx.gps.Prior(
        mean_function=gpx.mean_functions.Constant(0.0),
        kernel=climatebench_kernel(),
    )
    return prior * gpx.likelihoods.Gaussian(obs_stddev=1.0)


def number_of_trainable_values(model: eqx.Module) -> int:
    """The number of scalar values that the fit optimises. The reference has 18."""
    return sum(leaf.size for leaf in jax.tree.leaves(eqx.filter(model, eqx.is_array)))


def negative_log_marginal_likelihood(
    model: gpx.gps.ConjugateModel, data: gpx.Dataset
) -> jax.Array:
    """The objective of the fit, in nats; lower is better.

    With one column for each grid cell, this is the sum over the cells of the
    negative log marginal likelihood of each cell. GPflow's
    ``model.training_loss`` is the same quantity.
    """
    return -gpx.objectives.conjugate_mll(model, data)


def fit_climatebench_model(
    model: gpx.gps.ConjugateModel,
    data: gpx.Dataset,
    max_iters: int = REFERENCE_MAX_ITERS,
    verbose: bool = True,
) -> tuple[gpx.gps.ConjugateModel, jax.Array]:
    """Fit the hyperparameters with SciPy's L-BFGS-B, as the reference does.

    Args:
        model: The model before the fit.
        data: The standardised training inputs and outputs.
        max_iters: The iteration limit of L-BFGS-B.
        verbose: Whether ``fit_scipy`` prints its summary line.

    Returns:
        The fitted model and the objective at each iteration.
    """
    return gpx.fit_scipy(
        model=model,
        objective=negative_log_marginal_likelihood,
        train_data=data,
        max_iters=max_iters,
        verbose=verbose,
    )


def predict_observations(
    model: gpx.gps.ConjugateModel, data: gpx.Dataset, inputs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The predictive mean and standard deviation of the observations.

    This is GPflow's ``model.predict_y``: the noise variance is part of the
    predictive variance. All grid cells have the same predictive variance.

    Args:
        model: The fitted model.
        data: The standardised training inputs and outputs, with ``Q`` columns.
        inputs: Shape ``(T, D)``: the standardised inputs of the new years.

    Returns:
        The mean and the standard deviation, each with shape ``(T, Q)``, in
        the standardised unit of the outputs.
    """
    test_inputs = jnp.asarray(inputs, dtype=jnp.float64)
    latent = model.condition(data)(test_inputs, covariance="diagonal")
    observed = model.likelihood.predict(latent)
    number_of_years = test_inputs.shape[0]
    number_of_outputs = data.y.shape[1]
    mean = observed.mean.reshape(number_of_outputs, number_of_years).T
    variance = observed.variance.reshape(number_of_outputs, number_of_years).T
    return np.asarray(mean), np.sqrt(np.asarray(variance))
