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
and ``(N, 1)`` outputs. Gridded data arrives as labelled xarray objects instead.
This module converts between the two at the edges of a workflow and nowhere
else:

.. code-block:: python

    data, spec = from_xarray(ds, target="t2m", inputs=["lat", "lon", "elevation"])
    posterior = model.condition(data)
    test_inputs, test_spec = spec.inputs_for(grid)
    out = test_spec.to_xarray(posterior(test_inputs))

``data`` is an ordinary :class:`~gpjax.dataset.Dataset`. Everything needed to
rebuild the grid lives on the :class:`GridSpec`, which never enters ``fit``,
``condition`` or a traced computation.

Input transforms (:class:`Standardise`, :class:`UnitSphere`, :class:`Cyclic`)
turn the named inputs into the columns of ``X``. The spec records them, fitted on
the training data, and applies the same ones to every new grid. For large grids,
:meth:`GridSpec.predict` gives the predictive mean and variance in chunks of
bounded size, and keeps a Dask-backed grid lazy.

A gridded value is often the average of a field over its grid cell, not the
value at the centre of the cell. :class:`CellAverage` tells :func:`from_xarray`
to give each cell a support (see :mod:`gpjax.supports`), for a model built with
:class:`gpjax.kernels.Averaged`.

Requires the optional ``xarray`` extra: ``pip install "gpjax[xarray]"``.
"""

import abc
from dataclasses import (
    dataclass,
    field,
    replace,
)
import typing as tp

import jax
import jax.numpy as jnp
from jaxtyping import Float
import lineax as lx
import numpy as np

from gpjax.dataset import Dataset
from gpjax.distributions import GaussianDistribution
from gpjax.supports import pack_supports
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

Columns = dict[str, np.ndarray]


class InputTransform(abc.ABC):
    r"""A map from named input columns to the named columns of ``X``.

    A transform receives the columns in order, keyed by name, and returns a new
    ordered mapping. :func:`from_xarray` calls :meth:`fit` on the training
    columns, and the :class:`GridSpec` then applies the fitted transform to the
    training data and to every new grid, so both see the same encoding.
    Datetime inputs are already float days since their time origin.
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
    in longitude.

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


@dataclass(frozen=True)
class CellAverage:
    r"""Read each grid cell as the average of the field over the cell.

    A gridded value is often a mean over a grid cell: the output of a climate
    model, a satellite product or a regridded analysis. It is not the value at
    the centre of the cell. With a ``CellAverage``, :func:`from_xarray` gives
    each cell a support (see :mod:`gpjax.supports`): quadrature points in the
    cell and one weight for each point, which sum to one. Each row of ``X``
    then holds the support of one cell. Use a model built with
    :class:`gpjax.kernels.Averaged`, which reads these rows.

    The cell of an averaged input goes from its lower bound to its upper
    bound. If the input has a CF ``bounds`` attribute that names a variable of
    the data, the bounds come from that variable. If not, each bound is the
    midpoint between two adjacent values of the input, and the two end cells
    are as wide as the nearest spacing. The points in a cell are Gauss-Legendre
    points. An input that is not averaged has the same value at each point of a
    cell. The input transforms apply to each point.

    The fitted model predicts the field at points. :meth:`GridSpec.predict`
    and :meth:`GridSpec.inputs_for` build points by default, and build the
    cells of the new grid with ``cell_average=True``.

    Attributes:
        names: The inputs that are averaged over a cell, for example
            ``["lat", "lon"]``. Each one must have one dim.
        num_points: The number of points along each averaged input. A cell
            has ``num_points ** len(names)`` points. One point is the centre
            of the cell.
        latitude: The name of the averaged input that is a latitude, in
            degrees north. Its points are weighted by the cosine of their
            latitude, so that the average is over the area of the cell on the
            sphere, and its bounds stay inside [-90, 90]. ``None`` weights a
            cell as a flat rectangle.
    """

    names: tp.Sequence[str]
    num_points: int = 3
    latitude: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.names, str):
            raise TypeError(
                f"names must be a list of names, e.g. [{self.names!r}], not a string"
            )
        names = tuple(self.names)
        if not names:
            raise ValueError("names must name at least one input")
        if len(set(names)) != len(names):
            raise ValueError(f"names {list(names)} contain duplicate names")
        if self.num_points < 1:
            raise ValueError(f"num_points must be positive, not {self.num_points}")
        if self.latitude is not None and self.latitude not in names:
            raise ValueError(
                f"latitude {self.latitude!r} must be one of the names {list(names)}"
            )
        object.__setattr__(self, "names", names)

    @property
    def points_per_cell(self) -> int:
        r"""The number of points in the support of one cell."""
        return self.num_points ** len(self.names)


@dataclass(frozen=True, repr=False)
class GridSpec:
    r"""The labelled grid behind a flattened :class:`~gpjax.dataset.Dataset`.

    Row ``i`` of the flattened data is the ``i``-th kept cell of the grid in C
    order over ``dims``. That correspondence, and the encoding of the inputs as
    the columns of ``X``, is all this object records, and all
    :meth:`inputs_for`, :meth:`predict` and :meth:`to_xarray` need.

    Attributes:
        target: Name of the modelled variable.
        target_attrs: The target's attributes (units, long_name, ...), carried
            onto predictions.
        inputs: Input names, in the order they are read from the data.
        dims: The grid's dims, in the target's order.
        coords: The grid's coordinates, used to rebuild labelled output.
        time_origins: For each datetime input, the timestamp encoded as day 0.
        mask: Boolean array over the full grid; ``True`` marks a cell that has a
            row in the flattened data.
        n_dropped: Number of grid cells dropped for containing NaN.
        transforms: The input transforms, fitted on the training cells, that
            turn ``inputs`` into the columns of ``X``.
        support: The :class:`CellAverage` that the training cells were read
            with, or ``None`` if each cell is a point.
    """

    target: str
    target_attrs: dict[str, tp.Any]
    inputs: tuple[str, ...]
    dims: tuple[str, ...]
    coords: tp.Mapping[tp.Hashable, xr.DataArray]
    time_origins: dict[str, np.datetime64]
    mask: np.ndarray
    n_dropped: int
    transforms: tuple[InputTransform, ...] = ()
    support: CellAverage | None = None

    @property
    def n_kept(self) -> int:
        r"""Number of grid cells with a row in the flattened data."""
        return int(self.mask.sum())

    @property
    def columns(self) -> tuple[str, ...]:
        r"""Names of the columns of ``X``, after the input transforms.

        With a :class:`CellAverage`, these are the columns of one point. A row
        of ``X`` holds them once for each point of the cell, then the weights.
        """
        empty = {name: np.empty(0) for name in self.inputs}
        return tuple(_apply(self.transforms, empty))

    def __repr__(self) -> str:
        r"""Summarise the grid without printing its coordinates or mask."""
        grid = dict(zip(self.dims, self.mask.shape, strict=True))
        columns = "" if self.columns == self.inputs else f", columns={self.columns}"
        support = "" if self.support is None else f", cell_average={self.support.names}"
        return (
            f"GridSpec(target={self.target!r}, inputs={self.inputs}{columns}, "
            f"grid={grid}, kept={self.n_kept}, dropped={self.n_dropped}{support})"
        )

    def inputs_for(
        self, obj: xr.Dataset | xr.DataArray, *, cell_average: bool = False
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
            cell_average: If the training cells were read with a
                :class:`CellAverage`, each row is a point by default, and the
                model predicts the field at that point. With ``True``, each
                row is the support of one cell of the new grid, and the model
                predicts the average over that cell.

        Returns:
            The ``(M, D)`` prediction inputs and the ``GridSpec`` of the new grid,
            which carries this spec's target name, attributes and transforms.

        Raises:
            ValueError: If an input is missing from ``obj``, or ``cell_average``
                is ``True`` for a spec without a :class:`CellAverage`.
            TypeError: If an input is non-numeric, or is a datetime now but was
                not in training (or the reverse).
        """
        dataset, variables, dims = self._grid_of(obj)
        grid = xr.broadcast(*variables)[0].transpose(*dims)
        input_matrix = _input_matrix(variables, grid, dims, self.time_origins)
        keep = np.isfinite(input_matrix).all(axis=1)
        bounds = None
        if cell_average:
            bound_arrays = _bound_arrays(
                dataset, self._cell_average(), self.time_origins
            )
            bounds = _bound_matrix(bound_arrays, grid, dims)
            keep &= np.isfinite(bounds).all(axis=1)
            bounds = bounds[keep]
        test_spec = replace(
            self,
            target_attrs=dict(self.target_attrs),
            dims=dims,
            coords=_grid_coords(dataset, dims),
            mask=keep.reshape(grid.shape),
            n_dropped=int(keep.size - keep.sum()),
        )
        return jnp.asarray(self._encode(input_matrix[keep], bounds)), test_spec

    def predict(
        self,
        predict_fn: tp.Callable[[Float[Array, "M D"]], tp.Any],
        obj: xr.Dataset | xr.DataArray,
        *,
        chunk_size: int = 4096,
        cell_average: bool = False,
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
                and ``variance`` of shape ``(M,)``, for example
                ``lambda x: posterior(x, covariance="diagonal")``. Use the
                diagonal covariance: a dense one costs ``chunk_size**2`` memory
                and gives the same marginals.
            obj: Labelled data holding every input named by this spec.
            chunk_size: The number of cells given to ``predict_fn`` at once.
            cell_average: If the training cells were read with a
                :class:`CellAverage`, the result is the field at the points of
                the grid by default. With ``True``, it is the average over
                each cell of the grid.

        Returns:
            An ``xr.Dataset`` holding ``{target}_mean`` and ``{target}_variance``
            over the grid. Cells where an input is NaN are NaN.

        Raises:
            ValueError: If ``chunk_size`` is not positive, an input is missing
                from ``obj``, ``predict_fn`` returns the wrong shape, or
                ``cell_average`` is ``True`` for a spec without a
                :class:`CellAverage`.
            TypeError: If an input is non-numeric, or is a datetime now but was
                not in training (or the reverse).
        """
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, not {chunk_size}")
        dataset, variables, dims = self._grid_of(obj)
        arrays = list(variables)
        if cell_average:
            # The cell bounds go through `apply_ufunc` with the inputs, so each
            # Dask block gets the bounds of its own cells.
            arrays += _bound_arrays(dataset, self._cell_average(), self.time_origins)
        grid_inputs = [var.transpose(*dims) for var in xr.broadcast(*arrays)]
        num_inputs = len(self.inputs)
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

        def predict_block(*blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            columns = [
                _encode(name, block.ravel(), self.time_origins)
                for name, block in zip(self.inputs, blocks[:num_inputs], strict=True)
            ]
            input_matrix = np.stack(columns, axis=1)
            keep = np.isfinite(input_matrix).all(axis=1)
            bounds = None
            if cell_average:
                bounds = np.stack(
                    [block.ravel() for block in blocks[num_inputs:]], axis=1
                )
                keep &= np.isfinite(bounds).all(axis=1)
                bounds = bounds[keep]
            mean = np.full(keep.size, np.nan)
            variance = np.full(keep.size, np.nan)
            if keep.any():
                inputs = self._encode(input_matrix[keep], bounds)
                mean[keep], variance[keep] = _in_chunks(moments, inputs, chunk_size)
            shape = blocks[0].shape
            return mean.reshape(shape), variance.reshape(shape)

        mean, variance = xr.apply_ufunc(
            predict_block,
            *grid_inputs,
            output_core_dims=[[], []],
            dask="parallelized",
            output_dtypes=[float, float],
        )
        prediction = self._moments_dataset(mean, variance)
        return prediction.assign_coords(_grid_coords(dataset, dims))

    def to_xarray(
        self,
        dist: GaussianDistribution,
        *,
        num_samples: int | None = None,
        key: KeyArray | None = None,
    ) -> xr.Dataset:
        r"""Map a predictive distribution back onto the labelled grid.

        Args:
            dist: A distribution over exactly the cells this spec kept, in
                flattened order -- e.g. ``posterior(test_inputs)`` for inputs
                built by :meth:`inputs_for`.
            num_samples: If given, return this many joint draws from ``dist``
                instead of its mean and variance.
            key: PRNG key for the draws; required with ``num_samples``.

        Returns:
            By default, an ``xr.Dataset`` holding ``{target}_mean`` and
            ``{target}_variance`` over the grid. With ``num_samples``, one
            variable ``{target}`` over ``("sample", *dims)``. Dropped cells are
            NaN either way.

        Raises:
            ValueError: If ``dist`` does not match the number of kept cells, if
                ``num_samples`` is given without ``key``, or if samples are
                requested from a distribution holding only marginal variances.
        """
        n_points = dist.mean.shape[0]
        if n_points != self.n_kept:
            raise ValueError(
                f"distribution has {n_points} points but this spec expects "
                f"{self.n_kept}; was it built from a different grid?"
            )
        if num_samples is not None:
            return self._samples(dist, num_samples, key)
        return self._moments_dataset(
            self._scatter(dist.mean, {}), self._scatter(dist.variance, {})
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

    def _cell_average(self) -> CellAverage:
        r"""The :class:`CellAverage` of this spec; raise if it has none."""
        if self.support is None:
            raise ValueError(
                "cell_average=True needs a spec with a cell average; give "
                "support=CellAverage(...) to from_xarray"
            )
        return self.support

    def _encode(
        self, input_matrix: np.ndarray, bounds: np.ndarray | None = None
    ) -> np.ndarray:
        r"""Apply the fitted transforms to rows of raw inputs.

        With the cell ``bounds`` of each row, a row of the result is the support
        of that cell. Without them, it is a point.
        """
        columns = dict(zip(self.inputs, input_matrix.T, strict=True))
        weights = None
        if bounds is not None:
            columns, weights = _cell_points(self._cell_average(), columns, bounds)
        return _pack(_apply(self.transforms, columns), weights)

    def _moments_dataset(
        self, mean: xr.DataArray, variance: xr.DataArray
    ) -> xr.Dataset:
        r"""Name ``mean`` and ``variance`` after the target, with its attributes."""
        variance_attrs = dict(self.target_attrs)
        if "units" in variance_attrs:
            variance_attrs["units"] = f"({variance_attrs['units']})^2"
        mean, variance = mean.copy(deep=False), variance.copy(deep=False)
        mean.attrs, variance.attrs = dict(self.target_attrs), variance_attrs
        return xr.Dataset(
            {f"{self.target}_mean": mean, f"{self.target}_variance": variance}
        )

    def _samples(
        self,
        dist: GaussianDistribution,
        num_samples: int,
        key: KeyArray | None,
    ) -> xr.Dataset:
        r"""Joint draws from ``dist``, scattered onto the grid per sample."""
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
        attrs = {
            **self.target_attrs,
            "description": "joint posterior predictive draws",
        }
        draws = self._scatter(dist.sample(key, (num_samples,)), attrs, ("sample",))
        return xr.Dataset({self.target: draws})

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
    target: str,
    inputs: tp.Sequence[str],
    *,
    transforms: tp.Sequence[InputTransform] = (),
    support: CellAverage | None = None,
    dropna: bool = True,
) -> tuple[Dataset, GridSpec]:
    r"""Flatten labelled xarray data into a :class:`~gpjax.dataset.Dataset`.

    Every input is broadcast onto the target's grid, so an input on fewer dims
    (e.g. ``elevation(lat, lon)`` for a ``(time, lat, lon)`` target) repeats
    along the rest. Datetime inputs become float days since their earliest
    timestamp. The ``transforms`` then run in order, fitted on the kept cells,
    to give the columns of ``X``; :attr:`GridSpec.columns` names them.

    By default each cell is a point: its target is the value of the field at the
    inputs of the cell. With a ``support``, each cell is an average of the field
    over the cell, and each row of ``X`` holds the support of one cell, for a
    model built with :class:`gpjax.kernels.Averaged`.

    Args:
        obj: The labelled data. A ``DataArray`` must be named, and that name is
            the target.
        target: Name of the data variable to model. Its dims define the grid.
        inputs: Coordinates and/or data variables to use as inputs, in the order
            of the columns of ``X`` before any transforms.
        transforms: Input transforms, such as :class:`Standardise`,
            :class:`UnitSphere` or :class:`Cyclic`, applied in order.
        support: A :class:`CellAverage`, to read each cell as an average over
            the cell. The transforms then apply to each point of a cell.
        dropna: Drop grid cells where the target or any input is NaN. When
            ``False``, such cells raise instead.

    Returns:
        The flattened ``Dataset`` and the ``GridSpec`` needed to map
        predictions back onto the grid.

    Raises:
        ValueError: If a name is missing, ``inputs`` is empty, repeats a name or
            includes the target, an input has a dim the target lacks, a
            ``DataArray`` is unnamed, no cells survive NaN handling (or any
            NaN is present when ``dropna=False``), a transform rejects its
            columns, or the ``support`` names something that is not an input
            or whose cell bounds cannot be found.
        TypeError: If ``inputs`` is a single string, or the target or an input
            is not numeric (inputs may also be ``datetime64``; a
            ``timedelta64`` is not numeric).
    """
    if isinstance(inputs, str):
        raise TypeError(
            f"inputs must be a list of names, e.g. [{inputs!r}], not a string"
        )
    if not inputs:
        raise ValueError("inputs must name at least one coordinate or variable")
    if len(set(inputs)) != len(inputs):
        raise ValueError(f"inputs {list(inputs)} contain duplicate names")
    if target in inputs:
        raise ValueError(f"the target {target!r} cannot also be an input")
    dataset = _as_dataset(obj)
    target_values, *variables = _resolve(dataset, [target, *inputs])
    dims = tuple(target_values.dims)
    time_origins = {
        variable.name: _earliest(variable.values)
        for variable in variables
        if np.issubdtype(variable.dtype, np.datetime64)
    }
    input_matrix = _input_matrix(variables, target_values, dims, time_origins)
    outputs = _as_float(target_values.values.reshape(-1, 1), f"target {target!r}")

    keep = np.isfinite(input_matrix).all(axis=1) & np.isfinite(outputs[:, 0])
    bounds = None
    if support is not None:
        not_inputs = [name for name in support.names if name not in inputs]
        if not_inputs:
            raise ValueError(
                f"the support averages over {not_inputs}, which are not among "
                f"the inputs {list(inputs)}"
            )
        bound_arrays = _bound_arrays(dataset, support, time_origins)
        bounds = _bound_matrix(bound_arrays, target_values, dims)
        keep &= np.isfinite(bounds).all(axis=1)
    n_dropped = int(keep.size - keep.sum())
    if n_dropped and not dropna:
        raise ValueError(
            f"{n_dropped} cell(s) contain NaN in the target or an input; pass "
            "dropna=True to drop them"
        )
    if not keep.any():
        raise ValueError("no cells are left once NaN cells are dropped")

    columns = dict(zip(inputs, input_matrix[keep].T, strict=True))
    weights = None
    if support is not None and bounds is not None:
        columns, weights = _cell_points(support, columns, bounds[keep])
    fitted = []
    for transform in transforms:
        fitted.append(transform.fit(columns))
        columns = fitted[-1](columns)

    data = Dataset(
        X=jnp.asarray(_pack(columns, weights)),
        y=jnp.asarray(outputs[keep]),
    )
    spec = GridSpec(
        target=target,
        target_attrs=dict(target_values.attrs),
        inputs=tuple(inputs),
        dims=dims,
        coords=target_values.coords,
        time_origins=time_origins,
        mask=keep.reshape(target_values.shape),
        n_dropped=n_dropped,
        transforms=tuple(fitted),
        support=support,
    )
    return data, spec


def _apply(transforms: tp.Sequence[InputTransform], columns: Columns) -> Columns:
    r"""Run fitted ``transforms`` over ``columns`` in order."""
    for transform in transforms:
        columns = transform(columns)
    return columns


def _pack(columns: Columns, weights: np.ndarray | None) -> np.ndarray:
    r"""Stack ``columns`` into the rows of ``X``.

    With the ``(cells, points)`` ``weights``, the columns hold one value for
    each point, the points of a cell together, and a row of the result is the
    support of one cell. Without them, a row is a point.
    """
    rows = np.stack(list(columns.values()), axis=1)
    if weights is None:
        return rows
    points = rows.reshape(*weights.shape, rows.shape[1])
    return np.asarray(pack_supports(points, weights))


def _cell_points(
    support: CellAverage, columns: Columns, bounds: np.ndarray
) -> tuple[Columns, np.ndarray]:
    r"""Replace each cell with the quadrature points of its support.

    ``bounds`` holds, for each cell, the lower then the upper bound of each
    averaged input, in the order of ``support.names``.

    Returns:
        The columns with one value for each point, the points of a cell
        together, and the ``(cells, points)`` weights, which sum to one in each
        cell.
    """
    names = tuple(support.names)
    nodes, node_weights = np.polynomial.legendre.leggauss(support.num_points)
    # Row `i` gives, for each point of a cell, which node it uses along the
    # `i`-th averaged input: the points are the tensor product of the nodes.
    node_of_point = np.indices((support.num_points,) * len(names)).reshape(
        len(names), -1
    )
    weights = np.ones((bounds.shape[0], support.points_per_cell))
    points = {}
    for name, values in columns.items():
        if name not in names:
            points[name] = np.repeat(values, support.points_per_cell)
            continue
        position = names.index(name)
        lower, upper = bounds[:, 2 * position], bounds[:, 2 * position + 1]
        centre, half_width = (lower + upper) / 2.0, (upper - lower) / 2.0
        along_name = node_of_point[position]
        cell_points = centre[:, None] + half_width[:, None] * nodes[along_name]
        weights = weights * node_weights[along_name]
        if name == support.latitude:
            weights = weights * np.cos(np.deg2rad(cell_points))
        points[name] = cell_points.ravel()
    return points, weights / weights.sum(axis=1, keepdims=True)


def _bound_arrays(
    dataset: xr.Dataset,
    support: CellAverage,
    time_origins: dict[str, np.datetime64],
) -> list[xr.DataArray]:
    r"""The cell bounds of each averaged input, as floats over its dim.

    The result holds the lower then the upper bound of each name of
    ``support``, in order. A datetime input is in days since its time origin.
    """
    arrays = []
    for name in support.names:
        coordinate = dataset[name]
        if coordinate.ndim != 1:
            raise ValueError(
                f"a cell average needs {name!r} to have one dim, but it has "
                f"dims {coordinate.dims}"
            )
        bounds_name = coordinate.attrs.get("bounds")
        if bounds_name in dataset.variables:
            lower, upper = _stored_bounds(
                name, coordinate, dataset[bounds_name], time_origins
            )
        else:
            centres = _encode(name, coordinate.values, time_origins)
            lower, upper = _midpoint_bounds(name, centres)
        if name == support.latitude:
            lower, upper = np.clip(lower, -90.0, 90.0), np.clip(upper, -90.0, 90.0)
        for side, values in (("lower", lower), ("upper", upper)):
            arrays.append(
                xr.DataArray(
                    values,
                    dims=coordinate.dims,
                    coords=coordinate.coords,
                    name=f"{name}_{side}_bound",
                )
            )
    return arrays


def _stored_bounds(
    name: str,
    coordinate: xr.DataArray,
    stored: xr.DataArray,
    time_origins: dict[str, np.datetime64],
) -> tuple[np.ndarray, np.ndarray]:
    r"""The lower and upper cell bounds that a CF ``bounds`` variable holds."""
    (dim,) = coordinate.dims
    vertex_dims = [other for other in stored.dims if other != dim]
    if (
        dim not in stored.dims
        or len(vertex_dims) != 1
        or stored.sizes[vertex_dims[0]] != 2
    ):
        raise ValueError(
            f"the bounds variable {stored.name!r} of {name!r} must have the dim "
            f"{dim!r} and one more dim of size 2, but it has {dict(stored.sizes)}"
        )
    edges = stored.transpose(dim, vertex_dims[0]).values
    edges = _encode(name, edges.ravel(), time_origins).reshape(-1, 2)
    return edges.min(axis=1), edges.max(axis=1)


def _midpoint_bounds(name: str, centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Cell bounds at the midpoints between adjacent ``centres``.

    The two end cells are as wide as the spacing to their one neighbour.
    """
    steps = np.diff(centres)
    if centres.size < 2 or not (np.all(steps > 0.0) or np.all(steps < 0.0)):
        raise ValueError(
            f"cannot find the cell bounds of {name!r}: it needs two or more "
            "finite values in increasing or decreasing order, or a CF 'bounds' "
            "attribute that names a variable of the data"
        )
    edges = np.concatenate(
        [
            [centres[0] - steps[0] / 2.0],
            centres[:-1] + steps / 2.0,
            [centres[-1] + steps[-1] / 2.0],
        ]
    )
    return np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])


def _bound_matrix(
    bound_arrays: list[xr.DataArray], grid: xr.DataArray, dims: tuple[str, ...]
) -> np.ndarray:
    r"""Broadcast the cell bounds onto ``grid``: one row for each cell."""
    return np.stack([_column(array, grid, dims) for array in bound_arrays], axis=1)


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


def _in_chunks(
    moments: tp.Callable[[Float[Array, "M D"]], tuple[Array, Array]],
    inputs: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Evaluate ``moments`` over ``inputs``, ``chunk_size`` rows at a time.

    The last chunk is padded with copies of its first row, so every call has
    the same shape and a jitted ``moments`` compiles once.
    """
    n_rows = inputs.shape[0]
    means, variances = [], []
    for start in range(0, n_rows, chunk_size):
        chunk = inputs[start : start + chunk_size]
        n_valid = chunk.shape[0]
        if n_valid < chunk_size:
            padding = np.repeat(chunk[:1], chunk_size - n_valid, axis=0)
            chunk = np.concatenate([chunk, padding])
        mean, variance = moments(jnp.asarray(chunk))
        mean = np.asarray(mean).reshape(-1)
        variance = np.asarray(variance).reshape(-1)
        if mean.shape != (chunk_size,) or variance.shape != (chunk_size,):
            raise ValueError(
                f"predict_fn returned a mean of shape {mean.shape} and a variance "
                f"of shape {variance.shape} for {chunk_size} inputs; it must "
                "return one value per input"
            )
        means.append(mean[:n_valid])
        variances.append(variance[:n_valid])
    return np.concatenate(means), np.concatenate(variances)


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


def _earliest(timestamps: np.ndarray) -> np.datetime64:
    r"""The earliest non-NaT timestamp, or NaT if there is none."""
    valid = timestamps[~np.isnat(timestamps)]
    return valid.min() if valid.size else np.datetime64("NaT")


def _input_matrix(
    variables: list[xr.DataArray],
    grid: xr.DataArray,
    dims: tuple[str, ...],
    time_origins: dict[str, np.datetime64],
) -> np.ndarray:
    r"""Stack ``variables`` into an ``(N, D)`` float matrix over ``grid``."""
    columns = [
        _encode(variable.name, _column(variable, grid, dims), time_origins)
        for variable in variables
    ]
    return np.stack(columns, axis=1)


def _encode(
    name: tp.Hashable, column: np.ndarray, time_origins: dict[str, np.datetime64]
) -> np.ndarray:
    r"""Encode one flat input column as floats.

    A datetime input must have a time origin, and an input with a time origin
    must still be a datetime: otherwise the same number would mean different
    things in training and prediction.
    """
    is_datetime = np.issubdtype(column.dtype, np.datetime64)
    if is_datetime != (name in time_origins):
        then, now = ("a", "not a") if name in time_origins else ("not a", "a")
        raise TypeError(
            f"input {name!r} was {then} datetime when the spec was built but "
            f"is {now} datetime now; encode it the same way in both"
        )
    if is_datetime:
        days = (column - time_origins[name]) / np.timedelta64(1, "D")
        return np.where(np.isnat(column), np.nan, days)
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
    "CellAverage",
    "Cyclic",
    "GridSpec",
    "InputTransform",
    "Standardise",
    "UnitSphere",
    "from_xarray",
]
