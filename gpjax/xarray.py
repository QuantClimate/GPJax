# Copyright 2026 The thomaspinder Contributors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
r"""Bridge between labelled xarray data and GPJax.

A GP in GPJax takes a :class:`~gpjax.dataset.Dataset` of flat ``(N, D)`` inputs
and ``(N, P)`` outputs (``P = 1`` for one target variable, ``P > 1`` for
multiple target variables). Gridded data arrives as labelled xarray objects
instead. This module converts between the two at the edges of a workflow and
nowhere else:

.. code-block:: python

    data, spec = from_xarray(ds, target="t2m", inputs=["lat", "lon", "elevation"])
    posterior = model.condition(data)
    test_inputs, test_spec = spec.inputs_for(grid)
    out = test_spec.to_xarray(posterior(test_inputs))

For multi-output models such as :class:`~gpjax.models.OILMMModel` or
:class:`~gpjax.kernels.ICMKernel` with
:class:`~gpjax.likelihoods.MultiOutputGaussian`, pass a sequence of target
names on the same grid (for example, ``target=["u10", "v10"]``). Predictions
use GPJax's blocked order: output ``p`` occupies slice
``[p * M : (p + 1) * M]`` of the length ``P * M`` distribution.

``data`` is an ordinary :class:`~gpjax.dataset.Dataset`. Everything needed to
rebuild the grid lives on the :class:`GridSpec`, which never enters ``fit``,
``condition`` or a traced computation.

Input transforms (:class:`Standardise`, :class:`UnitSphere`, :class:`Cyclic`)
turn the named inputs into the columns of ``X``. The spec records them, fitted on
the training data, and applies the same ones to every new grid. For large grids,
:meth:`GridSpec.predict` gives the predictive mean and variance in chunks of
bounded size, and keeps a Dask-backed grid lazy.

Requires the optional ``xarray`` extra: ``pip install "gpjax[xarray]"``.
"""

import abc
from dataclasses import (
    dataclass,
    field,
    replace,
)
import datetime
import math
import sys
import typing as tp

import jax
import jax.numpy as jnp
from jaxtyping import Float
import lineax as lx
import numpy as np

from gpjax._constants import Constant as C
from gpjax.dataset import Dataset
from gpjax.distributions import GaussianDistribution
from gpjax.typing import (
    Array,
    KeyArray,
)

try:
    import xarray as xr
except ImportError as error:  # pragma: no cover - exercised without the extra
    raise ImportError(
        "gpjax.xarray requires xarray; install it with pip install 'gpjax[xarray]'"
    ) from error


@tp.runtime_checkable
class _CFTimeDatetime(tp.Protocol):
    r"""Structural type for a ``cftime`` datetime object."""

    calendar: str
    year: int
    month: int
    day: int

    def __sub__(self, other: tp.Any) -> datetime.timedelta: ...
    def __lt__(self, other: tp.Any) -> bool: ...


class _AllMissingObject:
    r"""Sentinel for an object-dtype input holding only missing entries."""


Columns = dict[str, np.ndarray]
TimeOrigin = np.datetime64 | _CFTimeDatetime

_ALL_MISSING_OBJECT = _AllMissingObject()


class InputTransform(abc.ABC):
    r"""A map from named input columns to the named columns of ``X``.

    A transform receives the columns in order, keyed by name, and returns a new
    ordered mapping. :func:`from_xarray` calls :meth:`fit` on the training
    columns, and the :class:`GridSpec` then applies the fitted transform to the
    training data and to every new grid, so both see the same encoding.
    Datetime inputs (``datetime64`` or ``cftime``) are already float days since
    their time origin.
    """

    def fit(self, columns: Columns) -> "InputTransform":
        r"""Return this transform fitted to the training ``columns``.

        The default returns the transform unchanged; override it when the
        transform learns a state from the training data.
        """
        return self

    @abc.abstractmethod
    def __call__(self, columns: Columns) -> Columns:
        r"""Transform ``columns`` and return the new ordered columns."""


@dataclass(frozen=True)
class Standardise(InputTransform):
    r"""Centre and scale inputs to zero mean and unit standard deviation.

    The mean and standard deviation come from the training cells. A new grid
    is scaled with the training values, so one lengthscale means the same
    distance in training and in prediction.

    Attributes:
        names: The columns to standardise. ``None`` standardises every column
            present when the transform runs.
        loc: The fitted training mean of each column; ``None`` before fitting.
        scale: The fitted training standard deviation of each column; ``None``
            before fitting.
    """

    names: tp.Sequence[str] | None = None
    loc: dict[str, float] | None = field(default=None, compare=False)
    scale: dict[str, float] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.names, str):
            raise TypeError(
                f"names must be a list of names, e.g. [{self.names!r}], not a string"
            )
        if self.names is not None:
            object.__setattr__(self, "names", tuple(self.names))

    def fit(self, columns: Columns) -> "Standardise":
        r"""Record the mean and standard deviation of each named column.

        Raises:
            ValueError: If a name is not a column, or a column is constant.
        """
        names = self.names if self.names is not None else tuple(columns)
        _require(columns, names, "Standardise")
        loc = {name: float(np.mean(columns[name])) for name in names}
        scale = {name: float(np.std(columns[name])) for name in names}
        constant = [name for name in names if not scale[name] > 0.0]
        if constant:
            raise ValueError(
                f"cannot standardise {constant}: the column is constant over the "
                "training cells"
            )
        return replace(self, names=names, loc=loc, scale=scale)

    def __call__(self, columns: Columns) -> Columns:
        r"""Apply the training mean and standard deviation."""
        if self.loc is None or self.scale is None:
            raise RuntimeError("Standardise must be fitted before it is applied")
        _require(columns, tuple(self.loc), "Standardise")
        return {
            name: (values - self.loc[name]) / self.scale[name]
            if name in self.loc
            else values
            for name, values in columns.items()
        }


@dataclass(frozen=True)
class UnitSphere(InputTransform):
    r"""Map latitude and longitude in degrees to a point on the unit sphere.

    The two columns are replaced, at the position of ``lat``, by
    ``{name}_x = cos(lat) cos(lon)``, ``{name}_y = cos(lat) sin(lon)`` and
    ``{name}_z = sin(lat)``. A stationary kernel on these columns uses the
    chord distance through the sphere, which is valid on the whole globe: it
    has no seam at the antimeridian, no singularity at the poles, and it does
    not stretch distances at high latitudes. A lengthscale is then in Earth
    radii (one radius is about 6371 km).

    Attributes:
        lat: Name of the latitude column, in degrees north.
        lon: Name of the longitude column, in degrees east.
        name: Prefix of the three new columns.
    """

    lat: str = "lat"
    lon: str = "lon"
    name: str = "sphere"

    def __call__(self, columns: Columns) -> Columns:
        r"""Replace ``lat`` and ``lon`` with the three unit-sphere columns.

        Raises:
            ValueError: If a name is not a column, a new column name is already
                taken, or a latitude is outside [-90, 90] degrees.
        """
        _require(columns, (self.lat, self.lon), "UnitSphere")
        lat_degrees = columns[self.lat]
        if np.any(np.abs(lat_degrees[np.isfinite(lat_degrees)]) > 90.0):
            raise ValueError(
                f"{self.lat!r} has values outside [-90, 90]; UnitSphere expects "
                "latitude in degrees north"
            )
        lat = np.deg2rad(lat_degrees)
        lon = np.deg2rad(columns[self.lon])
        sphere = {
            f"{self.name}_x": np.cos(lat) * np.cos(lon),
            f"{self.name}_y": np.cos(lat) * np.sin(lon),
            f"{self.name}_z": np.sin(lat),
        }
        return _substitute(columns, (self.lat, self.lon), sphere)


@dataclass(frozen=True)
class Cyclic(InputTransform):
    r"""Encode a periodic input as a point on a circle.

    The column is replaced by ``{name}_sin`` and ``{name}_cos`` of
    ``2 pi value / period``, so values one period apart get the same encoding.
    Datetime inputs are days since their time origin: ``Cyclic("time", 365.25)``
    encodes the seasonal cycle, and ``Cyclic("lon", 360.0)`` removes the seam
    in longitude. For ``cftime`` calendars, use the calendar year length such as
    ``365.0`` (``noleap``) or ``360.0`` (``360_day``).

    Attributes:
        name: The column to encode.
        period: The period, in the units of the column.
    """

    name: str
    period: float

    def __post_init__(self) -> None:
        if not self.period > 0.0:
            raise ValueError(f"period must be positive, not {self.period}")

    def __call__(self, columns: Columns) -> Columns:
        r"""Replace the column with its sine and cosine.

        Raises:
            ValueError: If the name is not a column, or a new column name is
                already taken.
        """
        _require(columns, (self.name,), "Cyclic")
        phase = 2.0 * np.pi * columns[self.name] / self.period
        circle = {f"{self.name}_sin": np.sin(phase), f"{self.name}_cos": np.cos(phase)}
        return _substitute(columns, (self.name,), circle)


@dataclass(frozen=True, repr=False)
class GridSpec:
    r"""The labelled grid behind a flattened :class:`~gpjax.dataset.Dataset`.

    Row ``i`` of the flattened data is the ``i``-th kept cell of the grid in C
    order over ``dims``. That correspondence, and the encoding of the inputs as
    the columns of ``X``, is all this object records, and all
    :meth:`inputs_for`, :meth:`predict` and :meth:`to_xarray` need.

    For a single-target spec (one variable in :attr:`targets`), the properties
    :attr:`target` and :attr:`target_attrs` return that variable's name and
    attributes directly. For a multi-target spec, use :attr:`targets` and
    :attr:`targets_attrs`.

    Attributes:
        targets: Names of the modelled variables, in column order of ``y``.
        targets_attrs: Mapping from each target name to its attributes
            (``units``, ``long_name``, ...), carried onto predictions.
        inputs: Input names, in the order they are read from the data.
        dims: The grid's dims, in the first target's order.
        coords: The grid's coordinates, used to rebuild labelled output.
        time_origins: For each ``datetime64`` or ``cftime`` input, the
            timestamp encoded as day 0.
        mask: Boolean array over the full grid; ``True`` marks a cell that has a
            row in the flattened data.
        n_dropped: Number of grid cells dropped for containing NaN.
        transforms: The input transforms, fitted on the training cells, that
            turn ``inputs`` into the columns of ``X``.
    """

    targets: tuple[str, ...]
    targets_attrs: dict[str, dict[str, tp.Any]]
    inputs: tuple[str, ...]
    dims: tuple[str, ...]
    coords: tp.Mapping[tp.Hashable, xr.DataArray]
    time_origins: dict[str, TimeOrigin]
    mask: np.ndarray
    n_dropped: int
    transforms: tuple[InputTransform, ...] = ()

    @property
    def target(self) -> str:
        r"""Name of the modelled variable, for a single-target spec.

        Raises:
            ValueError: If this spec has more than one target; read
                :attr:`targets` instead.
        """
        if len(self.targets) != 1:
            raise ValueError(
                f"this spec has {len(self.targets)} targets {self.targets}; "
                "use spec.targets instead of spec.target"
            )
        return self.targets[0]

    @property
    def target_attrs(self) -> dict[str, tp.Any]:
        r"""Attributes of the modelled variable, for a single-target spec.

        Raises:
            ValueError: If this spec has more than one target; read
                :attr:`targets_attrs` instead.
        """
        if len(self.targets) != 1:
            raise ValueError(
                f"this spec has {len(self.targets)} targets {self.targets}; "
                "use spec.targets_attrs instead of spec.target_attrs"
            )
        return self.targets_attrs[self.targets[0]]

    @property
    def num_outputs(self) -> int:
        r"""Number of modelled target variables."""
        return len(self.targets)

    @property
    def n_kept(self) -> int:
        r"""Number of grid cells with a row in the flattened data."""
        return int(self.mask.sum())

    @property
    def columns(self) -> tuple[str, ...]:
        r"""Names of the columns of ``X``, after the input transforms."""
        empty = {name: np.empty(0) for name in self.inputs}
        return tuple(_apply(self.transforms, empty))

    def __repr__(self) -> str:
        r"""Summarise the grid without printing its coordinates or mask."""
        grid = dict(zip(self.dims, self.mask.shape, strict=True))
        columns = "" if self.columns == self.inputs else f", columns={self.columns}"
        target_part = (
            f"target={self.targets[0]!r}"
            if len(self.targets) == 1
            else f"targets={self.targets!r}"
        )
        return (
            f"GridSpec({target_part}, inputs={self.inputs}{columns}, "
            f"grid={grid}, kept={self.n_kept}, dropped={self.n_dropped})"
        )

    def inputs_for(
        self, obj: xr.Dataset | xr.DataArray
    ) -> tuple[Float[Array, "M D"], "GridSpec"]:
        r"""Build prediction inputs on a new grid, encoded as in training.

        The new grid is the broadcast of this spec's inputs as found in ``obj``;
        no target is needed. Its dims follow the training grid's order, with any
        new dims after them. Datetime inputs reuse the training time origins, so
        a date maps to the same number here as it did in training, and the
        fitted input transforms are applied as they were in training. Cells
        where an input is NaN get no row, and come back as NaN from
        :meth:`to_xarray`.

        This builds every row at once. For a large grid, :meth:`predict` gives
        the mean and variance in chunks instead.

        Args:
            obj: Labelled data holding every input named by this spec.

        Returns:
            The ``(M, D)`` prediction inputs and the ``GridSpec`` of the new grid,
            which carries this spec's target names, attributes and transforms.

        Raises:
            ValueError: If an input is missing from ``obj``, or a ``cftime``
                input uses a different calendar from training.
            TypeError: If an input is non-numeric, or does not match its
                training datetime type (``datetime64``, ``cftime``, or numeric).
        """
        dataset, variables, dims = self._grid_of(obj)
        grid = xr.broadcast(*variables)[0].transpose(*dims)
        input_matrix = _input_matrix(
            self.inputs, variables, grid, dims, self.time_origins
        )
        keep = np.isfinite(input_matrix).all(axis=1)
        test_spec = replace(
            self,
            targets_attrs={
                name: dict(attrs) for name, attrs in self.targets_attrs.items()
            },
            dims=dims,
            coords=_grid_coords(dataset, dims),
            mask=keep.reshape(grid.shape),
            n_dropped=int(keep.size - keep.sum()),
        )
        return jnp.asarray(self._encode(input_matrix[keep])), test_spec

    def predict(
        self,
        predict_fn: tp.Callable[[Float[Array, "M D"]], tp.Any],
        obj: xr.Dataset | xr.DataArray,
        *,
        chunk_size: int = 4096,
    ) -> xr.Dataset:
        r"""Predict the mean and variance on a new grid, in chunks.

        The grid is built from ``obj`` as in :meth:`inputs_for`, but the cells
        go to ``predict_fn`` at most ``chunk_size`` at a time. Thus the memory
        that ``predict_fn`` uses, for example a ``chunk_size`` by ``N``
        cross-covariance with ``N`` training points, does not grow with the
        size of the grid. The last chunk is padded to ``chunk_size``, so
        ``predict_fn`` is compiled once, with ``jax.jit``.

        If ``obj`` holds no Dask arrays, the inputs and the result of every cell
        are in memory at the same time. If ``obj`` holds Dask arrays, the result
        is lazy: each Dask block is predicted when it is computed, for example
        by ``.compute()`` or ``to_netcdf``, and only the cells of that block are
        in memory. The blocks follow the Dask chunks of ``obj`` along the grid's
        dims. This is also true when the inputs are index coordinates, which are
        never Dask arrays. Chunk ``obj``, for example with
        ``obj.chunk({"lat": 10})``, to control the size of a block.

        Args:
            predict_fn: Maps ``(M, D)`` inputs to a distribution with ``mean``
                and ``variance`` of shape ``(P * M,)`` in blocked order (output
                ``p`` occupies slice ``[p * M : (p + 1) * M]``, where ``P`` is
                :attr:`num_outputs`), for example
                ``lambda x: posterior(x, covariance="diagonal")``. Use the
                diagonal covariance when the posterior supports it: a dense one
                costs ``(P * chunk_size)**2`` memory and gives the same
                marginals.
            obj: Labelled data holding every input named by this spec.
            chunk_size: The number of cells given to ``predict_fn`` at once.

        Returns:
            An ``xr.Dataset`` holding ``{t}_mean`` and ``{t}_variance`` over
            the grid for each target ``t`` in :attr:`targets`. Cells where an
            input is NaN are NaN.

        Raises:
            ValueError: If ``chunk_size`` is not positive, an input is missing
                from ``obj``, ``predict_fn`` returns the wrong shape, or a
                ``cftime`` input uses a different calendar from training.
            TypeError: If an input is non-numeric, or does not match its
                training datetime type (``datetime64``, ``cftime``, or numeric).
        """
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, not {chunk_size}")
        dataset, variables, dims = self._grid_of(obj)
        grid_inputs = [var.transpose(*dims) for var in xr.broadcast(*variables)]
        chunks = _dask_chunks(dataset)
        if chunks:
            # An input that is not a Dask array (always the case for an index
            # coordinate) gets the chunks of `obj`. Otherwise `apply_ufunc` sees
            # only NumPy inputs and predicts the whole grid now.
            grid_inputs = [
                var
                if var.chunks is not None
                else var.chunk({dim: chunks.get(dim, -1) for dim in dims})
                for var in grid_inputs
            ]
        moments = jax.jit(lambda inputs: _moments(predict_fn(inputs)))
        num_outputs = self.num_outputs

        def predict_block(*blocks: np.ndarray) -> tuple[np.ndarray, ...]:
            columns = [
                _encode(name, block.ravel(), self.time_origins)
                for name, block in zip(self.inputs, blocks, strict=True)
            ]
            input_matrix = np.stack(columns, axis=1)
            keep = np.isfinite(input_matrix).all(axis=1)
            mean = np.full((num_outputs, keep.size), np.nan)
            variance = np.full((num_outputs, keep.size), np.nan)
            if keep.any():
                inputs = self._encode(input_matrix[keep])
                mean[:, keep], variance[:, keep] = _in_chunks(
                    moments, inputs, chunk_size, num_outputs
                )
            shape = blocks[0].shape
            return (
                *(mean[index].reshape(shape) for index in range(num_outputs)),
                *(variance[index].reshape(shape) for index in range(num_outputs)),
            )

        results = xr.apply_ufunc(
            predict_block,
            *grid_inputs,
            output_core_dims=[[] for _ in range(2 * num_outputs)],
            dask="parallelized",
            output_dtypes=[float] * (2 * num_outputs),
        )
        means = results[:num_outputs]
        variances = results[num_outputs:]
        prediction = self._moments_dataset(means, variances)
        return prediction.assign_coords(_grid_coords(dataset, dims))

    def to_xarray(
        self,
        dist: GaussianDistribution,
        *,
        num_samples: int | None = None,
        key: KeyArray | None = None,
    ) -> xr.Dataset:
        r"""Map a predictive distribution back onto the labelled grid.

        For a multi-target spec with ``P = num_outputs`` targets and ``M`` kept
        cells, ``dist`` must have length ``P * M`` in blocked order: output
        ``p`` occupies slice ``[p * M : (p + 1) * M]``, matching
        :class:`~gpjax.models.OILMMPosterior` and
        :class:`~gpjax.likelihoods.MultiOutputGaussian`.

        Args:
            dist: A distribution over exactly the cells this spec kept, in
                blocked flattened order -- e.g. ``posterior(test_inputs)`` for
                inputs built by :meth:`inputs_for`.
            num_samples: If given, return this many joint draws from ``dist``
                instead of its mean and variance. For multi-target specs, draws
                come from the full ``(P * M,)`` distribution so spatial and
                cross-output correlations stay intact.
            key: PRNG key for the draws; required with ``num_samples``.

        Returns:
            By default, an ``xr.Dataset`` holding ``{t}_mean`` and
            ``{t}_variance`` over the grid for each target ``t`` in
            :attr:`targets`. With ``num_samples``, one variable ``{t}`` over
            ``("sample", *dims)`` for each target ``t``. Dropped cells are NaN
            either way.

        Raises:
            ValueError: If ``dist`` does not have length
                ``num_outputs * n_kept``, if ``num_samples`` is given without
                ``key``, or if samples are requested from a distribution
                holding only marginal variances.
        """
        expected = self.num_outputs * self.n_kept
        mean_values = np.atleast_1d(np.asarray(dist.mean))
        n_points = mean_values.shape[0]
        if mean_values.ndim != 1 or n_points != expected:
            if self.num_outputs == 1:
                raise ValueError(
                    f"distribution has {n_points} points but this spec expects "
                    f"{self.n_kept}; was it built from a different grid?"
                )
            raise ValueError(
                f"distribution has {n_points} points but this spec expects "
                f"{expected} ({self.num_outputs} targets x {self.n_kept} kept "
                "cells); was it built from a different grid or number of outputs?"
            )
        if num_samples is not None:
            return self._samples(dist, num_samples, key)
        means = mean_values.reshape(self.num_outputs, self.n_kept)
        variances = np.atleast_1d(np.asarray(dist.variance)).reshape(
            self.num_outputs, self.n_kept
        )
        return self._moments_dataset(
            [self._scatter(means[index], {}) for index in range(self.num_outputs)],
            [self._scatter(variances[index], {}) for index in range(self.num_outputs)],
        )

    def scatter(
        self,
        values: Float[Array, "..."] | np.ndarray,
        *,
        name: str,
        dims: tp.Sequence[str] = (),
        coords: tp.Mapping[str, tp.Any] | None = None,
        attrs: tp.Mapping[str, tp.Any] | None = None,
    ) -> xr.DataArray:
        r"""Place one value for each kept cell onto the labelled grid.

        Use this for a quantity that is computed for each cell from a
        prediction, for example posterior samples of a GEV return level. The
        last axis of ``values`` has one entry for each kept cell, in flattened
        order, as for the inputs from :meth:`inputs_for`. Leading axes, for
        example samples or return periods, become the leading dims.

        Example:
            .. code-block:: python

                x_grid, grid_spec = spec.inputs_for(grid)
                levels = likelihood.return_level_samples(
                    posterior(x_grid), jnp.array([10.0, 100.0]), key=key
                )  # shape (num_samples, 2, N)
                level_map = grid_spec.scatter(
                    levels,
                    name="return_level",
                    dims=("sample", "return_period"),
                    coords={"return_period": [10.0, 100.0]},
                    attrs={"units": "mm"},
                )
                interval = level_map.quantile([0.05, 0.5, 0.95], dim="sample")

        Args:
            values: The values, with the cells on the last axis.
            name: The name of the returned ``DataArray``.
            dims: The names of the leading axes of ``values``, one for each.
            coords: Coordinates for the leading dims, for example
                ``{"return_period": [10.0, 100.0]}``.
            attrs: The attributes of the result, for example the units. There
                are none by default, because the quantity is not always the
                target (a return period is in years, not in the units of the
                data).

        Returns:
            An ``xr.DataArray`` over ``(*dims, *grid dims)``. Cells that this
            spec did not keep are NaN.

        Raises:
            ValueError: If the last axis does not match the number of kept
                cells, or ``dims`` does not name every leading axis.
        """
        values = np.asarray(values)
        n_values = values.shape[-1] if values.ndim else 0
        if n_values != self.n_kept:
            raise ValueError(
                f"values have {n_values} values on the last axis but this spec "
                f"expects {self.n_kept}; were they computed on a different grid?"
            )
        dims = tuple(dims)
        if len(dims) != values.ndim - 1:
            raise ValueError(
                f"values have {values.ndim - 1} leading axes, so dims must name "
                f"{values.ndim - 1}, not {len(dims)} ({dims})"
            )
        grid = self._scatter(values, dict(attrs or {}), dims)
        if coords:
            grid = grid.assign_coords(coords)
        return grid.rename(name)

    def _grid_of(
        self, obj: xr.Dataset | xr.DataArray
    ) -> tuple[xr.Dataset, list[xr.DataArray], tuple[str, ...]]:
        r"""The inputs of this spec in ``obj``, and the dims of their grid.

        The dims follow the training grid's order, with any new dims after them.
        """
        dataset = _as_dataset(obj)
        variables = _resolve(dataset, self.inputs)
        input_dims = dict.fromkeys(dim for var in variables for dim in var.dims)
        dims = tuple(
            [dim for dim in self.dims if dim in input_dims]
            + [dim for dim in input_dims if dim not in self.dims]
        )
        return dataset, variables, dims

    def _encode(self, input_matrix: np.ndarray) -> np.ndarray:
        r"""Apply the fitted transforms to rows of raw inputs."""
        columns = dict(zip(self.inputs, input_matrix.T, strict=True))
        return np.stack(list(_apply(self.transforms, columns).values()), axis=1)

    def _moments_dataset(
        self,
        means: tp.Sequence[xr.DataArray],
        variances: tp.Sequence[xr.DataArray],
    ) -> xr.Dataset:
        r"""Name each target's mean and variance with that target's attributes."""
        data_vars: dict[str, xr.DataArray] = {}
        for name, mean, variance in zip(self.targets, means, variances, strict=True):
            target_attrs = dict(self.targets_attrs[name])
            variance_attrs = dict(target_attrs)
            if "units" in variance_attrs:
                variance_attrs["units"] = f"({variance_attrs['units']})^2"
            mean_da, variance_da = mean.copy(deep=False), variance.copy(deep=False)
            mean_da.attrs, variance_da.attrs = target_attrs, variance_attrs
            data_vars[f"{name}_mean"] = mean_da
            data_vars[f"{name}_variance"] = variance_da
        return xr.Dataset(data_vars)

    def _samples(
        self,
        dist: GaussianDistribution,
        num_samples: int,
        key: KeyArray | None,
    ) -> xr.Dataset:
        r"""Joint draws from ``dist``, scattered onto the grid per target and sample."""
        if key is None:
            raise ValueError("num_samples requires a PRNG key, e.g. key=jr.key(0)")
        if lx.is_diagonal(dist.scale):
            # Independent draws would ignore the spatial correlation, so any
            # aggregate over cells (a region, a portfolio) would be overconfident.
            raise ValueError(
                "this distribution holds only marginal variances, so it cannot "
                'give joint samples; predict with covariance="dense" to keep '
                "the correlation between cells"
            )
        draws = np.asarray(dist.sample(key, (num_samples,))).reshape(
            num_samples, self.num_outputs, self.n_kept
        )
        data_vars: dict[str, xr.DataArray] = {}
        for index, name in enumerate(self.targets):
            attrs = {
                **self.targets_attrs[name],
                "description": "joint posterior predictive draws",
            }
            data_vars[name] = self._scatter(draws[:, index, :], attrs, ("sample",))
        return xr.Dataset(data_vars)

    def _scatter(
        self,
        values: Float[Array, "... N"],
        attrs: dict[str, tp.Any],
        leading_dims: tuple[str, ...] = (),
    ) -> xr.DataArray:
        r"""Place per-kept-cell ``values`` into a NaN-filled labelled grid.

        Any leading axes of ``values`` (e.g. samples) are kept as
        ``leading_dims`` in front of the grid's dims.
        """
        values = np.asarray(values)
        leading_shape = values.shape[:-1]
        grid = np.full((*leading_shape, *self.mask.shape), np.nan)
        grid[..., self.mask] = values
        return xr.DataArray(
            grid, coords=self.coords, dims=(*leading_dims, *self.dims), attrs=attrs
        )


def from_xarray(
    obj: xr.Dataset | xr.DataArray,
    target: str | tp.Sequence[str],
    inputs: tp.Sequence[str],
    *,
    transforms: tp.Sequence[InputTransform] = (),
    dropna: bool = True,
) -> tuple[Dataset, GridSpec]:
    r"""Flatten labelled xarray data into a :class:`~gpjax.dataset.Dataset`.

    Every input is broadcast onto the target grid, so an input on fewer dims
    (e.g. ``elevation(lat, lon)`` for a ``(time, lat, lon)`` target) repeats
    along the rest. Datetime inputs (``datetime64`` or ``cftime``) become float
    days since their earliest timestamp. The ``transforms`` then run in order,
    fitted on the kept cells, to give the columns of ``X``;
    :attr:`GridSpec.columns` names them.

    Pass a single variable name (or a one-element sequence) for a single-output
    dataset with ``y`` of shape ``(N, 1)``. Pass a sequence of variable names
    (for example, ``["u10", "v10"]``) for a multi-output dataset with ``y`` of
    shape ``(N, P)``. All targets must share the same set of dims; any target
    whose dims are in a different order is transposed to match the first
    target's dim order.

    Args:
        obj: The labelled data. A ``DataArray`` must be named and can only
            supply a single target matching its name.
        target: Name of the data variable to model, or a non-empty sequence of
            variable names on the same grid. The first target's dims define the
            grid.
        inputs: Coordinates and/or data variables to use as inputs, in the order
            of the columns of ``X`` before any transforms.
        transforms: Input transforms, such as :class:`Standardise`,
            :class:`UnitSphere` or :class:`Cyclic`, applied in order.
        dropna: Drop grid cells where any target or any input is NaN. When
            ``False``, such cells raise instead.

    Returns:
        The flattened ``Dataset`` (with ``y`` of shape ``(N, P)``) and the
        ``GridSpec`` needed to map predictions back onto the grid.

    Raises:
        ValueError: If a name is missing, ``target`` or ``inputs`` is empty or
            repeats a name, a target also appears in ``inputs``, targets do not
            share the same dims, an input has a dim the targets lack, a
            ``DataArray`` is unnamed or given multiple targets, a ``cftime``
            input mixes calendars, no cells survive NaN handling (or any NaN is
            present when ``dropna=False``), or a transform rejects its columns.
        TypeError: If ``inputs`` is a single string, or a target or an input
            is not numeric (inputs may also be ``datetime64`` or ``cftime``
            datetimes; a ``timedelta64`` is not numeric).
    """
    targets = _normalise_targets(target)
    if isinstance(inputs, str):
        raise TypeError(
            f"inputs must be a list of names, e.g. [{inputs!r}], not a string"
        )
    if not inputs:
        raise ValueError("inputs must name at least one coordinate or variable")
    if len(set(inputs)) != len(inputs):
        raise ValueError(f"inputs {list(inputs)} contain duplicate names")
    overlap = [name for name in targets if name in inputs]
    if overlap:
        if len(overlap) == 1:
            raise ValueError(f"the target {overlap[0]!r} cannot also be an input")
        raise ValueError(f"targets {overlap} cannot also be inputs")
    if isinstance(obj, xr.DataArray) and len(targets) > 1:
        raise ValueError(
            f"a DataArray holds one variable, so it cannot supply multiple "
            f"targets {list(targets)}; pass an xr.Dataset"
        )
    dataset = _as_dataset(obj)
    resolved = _resolve(dataset, [*targets, *inputs])
    raw_targets = resolved[: len(targets)]
    variables = resolved[len(targets) :]
    reference = raw_targets[0]
    dims = tuple(reference.dims)
    aligned_targets = _align_targets(raw_targets, dims)
    time_origins: dict[str, TimeOrigin] = {}
    missing_object_inputs: set[str] = set()
    for name, variable in zip(inputs, variables, strict=True):
        origin = _time_origin(name, variable.values)
        if isinstance(origin, _AllMissingObject):
            missing_object_inputs.add(name)
        elif origin is not None:
            time_origins[name] = origin
    input_matrix = _input_matrix(
        inputs,
        variables,
        reference,
        dims,
        time_origins,
        missing_object_inputs=missing_object_inputs,
    )
    outputs = np.stack(
        [
            _as_float(array.values.ravel(), f"target {name!r}")
            for name, array in zip(targets, aligned_targets, strict=True)
        ],
        axis=1,
    )

    keep = np.isfinite(input_matrix).all(axis=1) & np.isfinite(outputs).all(axis=1)
    n_dropped = int(keep.size - keep.sum())
    if n_dropped and not dropna:
        noun = "the target" if len(targets) == 1 else "a target"
        raise ValueError(
            f"{n_dropped} cell(s) contain NaN in {noun} or an input; pass "
            "dropna=True to drop them"
        )
    if not keep.any():
        raise ValueError("no cells are left once NaN cells are dropped")

    columns = dict(zip(inputs, input_matrix[keep].T, strict=True))
    fitted = []
    for transform in transforms:
        fitted.append(transform.fit(columns))
        columns = fitted[-1](columns)

    data = Dataset(
        X=jnp.asarray(np.stack(list(columns.values()), axis=1)),
        y=jnp.asarray(outputs[keep]),
    )
    spec = GridSpec(
        targets=targets,
        targets_attrs={
            name: dict(array.attrs)
            for name, array in zip(targets, aligned_targets, strict=True)
        },
        inputs=tuple(inputs),
        dims=dims,
        coords=reference.coords,
        time_origins=time_origins,
        mask=keep.reshape(reference.shape),
        n_dropped=n_dropped,
        transforms=tuple(fitted),
    )
    return data, spec


def _apply(transforms: tp.Sequence[InputTransform], columns: Columns) -> Columns:
    r"""Run fitted ``transforms`` over ``columns`` in order."""
    for transform in transforms:
        columns = transform(columns)
    return columns


def _require(columns: Columns, names: tp.Sequence[str], transform: str) -> None:
    r"""Raise if a name that ``transform`` reads is not a column."""
    missing = [name for name in names if name not in columns]
    if missing:
        raise ValueError(
            f"{transform} needs columns {missing}, but the columns are {list(columns)}"
        )


def _substitute(columns: Columns, replaced: tuple[str, ...], new: Columns) -> Columns:
    r"""Swap the ``replaced`` columns for ``new``, at the first one's position."""
    taken = [name for name in new if name in columns and name not in replaced]
    if taken:
        raise ValueError(f"cannot add columns {taken}: the names are already taken")
    out = {}
    for name, values in columns.items():
        if name == replaced[0]:
            out.update(new)
        elif name not in replaced:
            out[name] = values
    return out


def _moments(dist: tp.Any) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
    r"""The mean and marginal variance of a predictive distribution."""
    return dist.mean, dist.variance


def _normalise_targets(target: str | tp.Sequence[str]) -> tuple[str, ...]:
    r"""Validate ``target`` and return it as a non-empty tuple of unique names."""
    if isinstance(target, str):
        return (target,)
    targets = tuple(target)
    if not targets:
        raise ValueError("target must name at least one variable")
    if len(set(targets)) != len(targets):
        raise ValueError(f"target {list(targets)} contains duplicate names")
    return targets


def _align_targets(
    target_arrays: list[xr.DataArray], dims: tuple[str, ...]
) -> list[xr.DataArray]:
    r"""Transpose every target to ``dims``, rejecting targets on a different grid."""
    reference = target_arrays[0]
    dim_set = set(dims)
    aligned = [reference]
    for array in target_arrays[1:]:
        if set(array.dims) != dim_set:
            raise ValueError(
                f"target {array.name!r} has dims {tuple(array.dims)}, which do "
                f"not match the dims {dims} of target {reference.name!r}; every "
                "target must live on the same grid"
            )
        aligned.append(array if tuple(array.dims) == dims else array.transpose(*dims))
    return aligned


def _in_chunks(
    moments: tp.Callable[[Float[Array, "M D"]], tuple[Array, Array]],
    inputs: np.ndarray,
    chunk_size: int,
    num_outputs: int,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Evaluate ``moments`` over ``inputs``, ``chunk_size`` rows at a time.

    The last chunk is padded with copies of its first row, so every call has
    the same shape and a jitted ``moments`` compiles once. Returns mean and
    variance arrays of shape ``(num_outputs, n_rows)``.
    """
    n_rows = inputs.shape[0]
    expected = num_outputs * chunk_size
    means, variances = [], []
    for start in range(0, n_rows, chunk_size):
        chunk = inputs[start : start + chunk_size]
        n_valid = chunk.shape[0]
        if n_valid < chunk_size:
            padding = np.repeat(chunk[:1], chunk_size - n_valid, axis=0)
            chunk = np.concatenate([chunk, padding])
        mean, variance = moments(jnp.asarray(chunk))
        mean = np.atleast_1d(np.asarray(mean))
        variance = np.atleast_1d(np.asarray(variance))
        if mean.shape != (expected,) or variance.shape != (expected,):
            if num_outputs == 1:
                raise ValueError(
                    f"predict_fn returned a mean of shape {mean.shape} and a "
                    f"variance of shape {variance.shape} for {chunk_size} "
                    "inputs; it must return one value per input"
                )
            raise ValueError(
                f"predict_fn returned a mean of shape {mean.shape} and a "
                f"variance of shape {variance.shape} for {chunk_size} inputs "
                f"and {num_outputs} targets; it must return {expected} values "
                "in blocked order"
            )
        means.append(mean.reshape(num_outputs, chunk_size)[:, :n_valid])
        variances.append(variance.reshape(num_outputs, chunk_size)[:, :n_valid])
    return np.concatenate(means, axis=1), np.concatenate(variances, axis=1)


def _as_dataset(obj: xr.Dataset | xr.DataArray) -> xr.Dataset:
    r"""Promote a named ``DataArray`` to a one-variable ``Dataset``."""
    if isinstance(obj, xr.Dataset):
        return obj
    if obj.name is None:
        raise ValueError(
            "a DataArray must have a name to be used as the target; set one with "
            ".rename('name') or pass an xr.Dataset"
        )
    return obj.to_dataset()


def _resolve(dataset: xr.Dataset, names: tp.Sequence[str]) -> list[xr.DataArray]:
    r"""Look up coordinates or data variables by name, reporting every miss."""
    missing = [name for name in names if name not in dataset.variables]
    if missing:
        raise ValueError(
            f"{missing} not found; available coordinates and variables are "
            f"{sorted(map(str, dataset.variables))}"
        )
    return [dataset[name] for name in names]


def _dask_chunks(dataset: xr.Dataset) -> dict[tp.Hashable, tuple[int, ...]]:
    r"""The Dask chunk sizes of each dim of ``dataset``; empty without Dask.

    A dim takes the chunks of the first Dask array that has it.
    """
    chunks: dict[tp.Hashable, tuple[int, ...]] = {}
    for variable in dataset.variables.values():
        if variable.chunks is not None:
            for dim, sizes in zip(variable.dims, variable.chunks, strict=True):
                chunks.setdefault(dim, sizes)
    return chunks


def _grid_coords(
    dataset: xr.Dataset, dims: tuple[str, ...]
) -> dict[tp.Hashable, xr.DataArray]:
    r"""Every coordinate of ``dataset`` that lives on the grid's dims."""
    return {
        name: coord
        for name, coord in dataset.coords.items()
        if set(coord.dims) <= set(dims)
    }


def _is_missing(value: tp.Any) -> bool:
    r"""Return True when ``value`` is ``None`` or a NaN float."""
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(value)
    return False


def _is_cftime(value: tp.Any) -> bool:
    r"""Return True when ``value`` is a ``cftime`` datetime or compatible object."""
    cftime_mod = sys.modules.get("cftime")
    cftime_dt = getattr(cftime_mod, "datetime", None)
    if isinstance(cftime_dt, type) and isinstance(value, cftime_dt):
        return True
    if not (
        isinstance(getattr(value, "calendar", None), str)
        and isinstance(getattr(value, "year", None), int)
        and isinstance(getattr(value, "month", None), int)
        and isinstance(getattr(value, "day", None), int)
    ):
        return False
    try:
        delta = value - value
    except TypeError:
        return False
    return isinstance(delta, datetime.timedelta)


def _first_cftime(values: np.ndarray) -> _CFTimeDatetime | None:
    r"""Return the first ``cftime`` entry in an object array, or ``None``."""
    if values.dtype != object:
        return None
    for value in values.flat:
        if not _is_missing(value):
            return value if _is_cftime(value) else None
    return None


def _earliest(timestamps: np.ndarray) -> np.datetime64:
    r"""Return the earliest non-NaT timestamp, or NaT if there is none."""
    valid = timestamps[~np.isnat(timestamps)]
    return valid.min() if valid.size else np.datetime64("NaT")


def _time_origin(
    name: str, values: np.ndarray
) -> TimeOrigin | _AllMissingObject | None:
    r"""Find the earliest timestamp for a datetime input, or ``None`` if not datetime.

    Returns ``_ALL_MISSING_OBJECT`` when an object array holds only missing
    entries (``None`` or NaN). Raises if a ``cftime`` array mixes calendars or
    mixes ``cftime`` entries with other values.
    """
    if np.issubdtype(values.dtype, np.datetime64):
        return _earliest(values)
    if values.dtype != object:
        return None
    earliest: _CFTimeDatetime | None = None
    for value in values.flat:
        if _is_missing(value):
            continue
        if not _is_cftime(value):
            if earliest is not None:
                raise TypeError(
                    f"input {name!r} mixes cftime datetimes with "
                    f"{type(value).__name__!r}"
                )
            return None
        if earliest is None:
            earliest = value
        else:
            if value.calendar != earliest.calendar:
                raise ValueError(
                    f"input {name!r} mixes cftime calendars "
                    f"{earliest.calendar!r} and {value.calendar!r}"
                )
            earliest = min(earliest, value)
    if earliest is None:
        return _ALL_MISSING_OBJECT
    return earliest


def _input_matrix(
    names: tp.Sequence[str],
    variables: list[xr.DataArray],
    grid: xr.DataArray,
    dims: tuple[str, ...],
    time_origins: dict[str, TimeOrigin],
    *,
    missing_object_inputs: tp.AbstractSet[str] = frozenset(),
) -> np.ndarray:
    r"""Stack ``variables`` into an ``(N, D)`` float matrix over ``grid``."""
    columns = [
        _encode(
            name,
            _column(variable, grid, dims),
            time_origins,
            missing_object_inputs=missing_object_inputs,
        )
        for name, variable in zip(names, variables, strict=True)
    ]
    return np.stack(columns, axis=1)


def _encode_cftime(
    name: str, column: np.ndarray, origin: _CFTimeDatetime
) -> np.ndarray:
    r"""Encode a flat ``cftime`` column as float days since ``origin``."""
    expected_calendar = origin.calendar
    days = np.empty(column.size, dtype=float)
    for i, value in enumerate(column.flat):
        if _is_missing(value):
            days[i] = np.nan
        elif not _is_cftime(value):
            raise TypeError(
                f"input {name!r} was a cftime datetime "
                f"(calendar {expected_calendar!r}) when the spec was built, "
                f"but contains {type(value).__name__!r}"
            )
        elif value.calendar != expected_calendar:
            raise ValueError(
                f"input {name!r} uses cftime calendar {value.calendar!r}, "
                f"but the spec was built with calendar {expected_calendar!r}"
            )
        else:
            days[i] = (value - origin).total_seconds() / C.SECONDS_PER_DAY
    return days


def _encode_with_origin(
    name: str,
    column: np.ndarray,
    origin: TimeOrigin,
    is_datetime64: bool,
) -> np.ndarray:
    r"""Encode a column whose training spec recorded ``origin``."""
    if isinstance(origin, np.datetime64):
        if is_datetime64:
            days = (column - origin) / np.timedelta64(1, "D")
            return np.where(np.isnat(column), np.nan, days)
        sample = _first_cftime(column)
        if sample is not None:
            raise TypeError(
                f"input {name!r} was a datetime64 when the spec was built, "
                f"but is a cftime datetime (calendar {sample.calendar!r}) now; "
                "encode it the same way in both"
            )
        raise TypeError(
            f"input {name!r} was a datetime when the spec was built but "
            "is not a datetime now; encode it the same way in both"
        )

    if is_datetime64:
        raise TypeError(
            f"input {name!r} was a cftime datetime "
            f"(calendar {origin.calendar!r}) when the spec was built, "
            "but is a datetime64 now; encode it the same way in both"
        )
    if column.dtype != object:
        raise TypeError(
            f"input {name!r} was a cftime datetime "
            f"(calendar {origin.calendar!r}) when the spec was built, "
            "but is not a cftime datetime now; encode it the same way in both"
        )
    return _encode_cftime(name, column, origin)


def _encode(
    name: str,
    column: np.ndarray,
    time_origins: dict[str, TimeOrigin],
    *,
    missing_object_inputs: tp.AbstractSet[str] = frozenset(),
) -> np.ndarray:
    r"""Encode one flat input column as floats.

    A datetime input must have a time origin, and an input with a time origin
    must keep the same datetime type (``datetime64`` or ``cftime`` with the
    same calendar). Otherwise the same number would mean different things in
    training and prediction.
    """
    if name in missing_object_inputs:
        return np.full(column.size, np.nan, dtype=float)

    is_datetime64 = np.issubdtype(column.dtype, np.datetime64)
    if name in time_origins:
        return _encode_with_origin(name, column, time_origins[name], is_datetime64)

    if is_datetime64:
        raise TypeError(
            f"input {name!r} was not a datetime when the spec was built but "
            "is a datetime now; encode it the same way in both"
        )
    sample = _first_cftime(column)
    if sample is not None:
        raise TypeError(
            f"input {name!r} was not a datetime when the spec was built but "
            f"is a cftime datetime (calendar {sample.calendar!r}) now; "
            "encode it the same way in both"
        )
    return _as_float(column, f"input {name!r}")


def _column(
    variable: xr.DataArray, grid: xr.DataArray, dims: tuple[str, ...]
) -> np.ndarray:
    r"""Broadcast ``variable`` onto ``grid`` and flatten it in C order over ``dims``.

    A variable on fewer dims than the grid repeats along the missing ones. A
    variable on a dim the grid lacks has no cell to land in, so it is rejected.
    """
    extra_dims = [dim for dim in variable.dims if dim not in dims]
    if extra_dims:
        raise ValueError(
            f"input {variable.name!r} has dims {extra_dims} that the grid "
            f"{dims} does not have"
        )
    return xr.broadcast(grid, variable)[1].transpose(*dims).values.ravel()


def _as_float(values: np.ndarray, description: str) -> np.ndarray:
    r"""Cast numeric or boolean ``values`` to float; reject anything else."""
    is_number = np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.bool_
    )
    # NumPy calls timedelta64 a number, but its integer value has no fixed unit.
    if is_number and not np.issubdtype(values.dtype, np.timedelta64):
        return values.astype(float)
    raise TypeError(
        f"{description} has dtype {values.dtype}, which is not numeric; convert "
        "it to numbers in the unit you want (for example, a timedelta64 to "
        "hours) before calling from_xarray"
    )


__all__ = [
    "Cyclic",
    "GridSpec",
    "InputTransform",
    "Standardise",
    "UnitSphere",
    "from_xarray",
]
