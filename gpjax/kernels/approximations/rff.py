"""Compute Random Fourier Feature (RFF) kernel approximations."""

import equinox as eqx
import jax.random as jr
from jaxtyping import Float

from gpjax.kernels.base import AbstractKernel, val
from gpjax.kernels.computations import BasisFunctionComputation
from gpjax.kernels.stationary.base import StationaryKernel
from gpjax.typing import (
    Array,
    KeyArray,
)


class RFF(AbstractKernel):
    r"""Computes an approximation of the kernel using Random Fourier Features.

    All stationary kernels are equivalent to the Fourier transform of a probability
    distribution. We call the corresponding distribution the spectral density. Using
    a finite number of basis functions, we can compute the spectral density using a
    Monte-Carlo approximation. This is done by sampling from the spectral density and
    computing the Fourier transform of the samples. The kernel is then approximated by
    the inner product of the Fourier transform of the samples with the Fourier
    transform of the data.

    The key reference for this implementation is the following papers:
    - 'Random Features for Large-Scale Kernel Machines' by Rahimi and Recht (2008).
    - 'On the Error of Random Fourier Features' by Sutherland and Schneider (2015).
    """

    base_kernel: StationaryKernel
    num_basis_fns: int = eqx.field(static=True)
    frequencies: Float[Array, "M D"] | None

    def __init__(
        self,
        base_kernel: StationaryKernel,
        num_basis_fns: int = 50,
        frequencies: Float[Array, "M D"] | None = None,
        compute_engine: BasisFunctionComputation = BasisFunctionComputation(),
        key: KeyArray = jr.key(0),
    ):
        r"""Initialise the RFF kernel.

        Args:
            base_kernel (StationaryKernel): The base kernel to be approximated.
            num_basis_fns (int): The number of basis functions to use in the approximation.
            frequencies (Float[Array, "M D"] | None): The draws from the spectral
                density of the base kernel at lengthscale 1. The features divide the
                inputs by the lengthscale of the base kernel, so the approximation
                follows a change of the lengthscale. If None, the draws are sampled
                from the spectral density of the base kernel.
            compute_engine (BasisFunctionComputation): The computation engine to use for
                the basis function computation.
            key (KeyArray): The random key to use for sampling the frequencies.
        """
        self._check_valid_base_kernel(base_kernel)

        if frequencies is None:
            n_dims = base_kernel.n_dims
            if n_dims is None:
                raise ValueError(
                    "Expected the number of dimensions to be specified for the base kernel. "
                    "Please specify the n_dims argument for the base kernel."
                )
            # Keep draws at lengthscale 1: the spectral density scales them by 1/ℓ.
            frequencies = base_kernel.spectral_density.sample(
                key, (num_basis_fns,)
            ) * val(base_kernel.lengthscale)  # [M, D]

        self.base_kernel = base_kernel
        self.num_basis_fns = num_basis_fns
        self.frequencies = frequencies

        super().__init__(compute_engine=compute_engine)

    def __call__(self, x: Float[Array, "D 1"], y: Float[Array, "D 1"]) -> None:
        """Superfluous for RFFs."""
        raise RuntimeError("RFFs do not have a kernel function.")

    @staticmethod
    def _check_valid_base_kernel(kernel: AbstractKernel):
        r"""Verify that the base kernel is valid for RFF approximation.

        Args:
            kernel (AbstractKernel): The kernel to be checked.
        """
        if not isinstance(kernel, StationaryKernel):
            raise TypeError("RFF can only be applied to stationary kernels.")

        # check that the kernel has a spectral density
        _ = kernel.spectral_density

    def compute_features(self, x: Float[Array, "N D"]) -> Float[Array, "N L"]:
        r"""Compute the features for the inputs.

        Args:
            x: A $N \times D$ array of inputs.

        Returns:
            Float[Array, "N L"]: A $N \times L$ array of features where $L = 2M$.
        """
        return self.compute_engine.compute_features(self, x)
