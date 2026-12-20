"""Matplotlib styling for GPJax figures.

`use_style` applies QuantClimate's "Calibrated Ledger" style when the optional
`qc-core` package is installed, and the Matplotlib style that ships with GPJax
when it is not. It also registers the Calibrated Ledger sequential and
diverging colourmaps (`"ledger_seq"`, `"ledger_seq_r"`, `"ledger_div"`, and
`"ledger_div_r"`) and sets `"ledger_seq"` as the default image colourmap.
Matplotlib is imported only when a function here is called, so it stays an
optional dependency of GPJax.
"""

from pathlib import Path
import typing as tp

__all__ = [
    "LEDGER_DIVERGING_COLORS",
    "LEDGER_INK",
    "LEDGER_SEQUENTIAL_COLORS",
    "STYLE_PATH",
    "register_colormaps",
    "use_style",
]

#: The fallback Matplotlib style file that ships with GPJax.
STYLE_PATH: Path = Path(__file__).with_name("gpjax.mplstyle")

#: Near-black warm umber ink from the Calibrated Ledger palette.
LEDGER_INK: str = "#2a2320"

#: Sequential colour stops from paper through oxblood to ink.
LEDGER_SEQUENTIAL_COLORS: tuple[str, ...] = (
    "#faf9f7",
    "#f4e7e4",
    "#cf918b",
    "#8a332e",
    "#5f231f",
    "#2a2320",
)

#: Diverging colour stops from ledger blue through paper to oxblood.
LEDGER_DIVERGING_COLORS: tuple[str, ...] = (
    "#19477d",
    "#2a72c9",
    "#9ec1ea",
    "#faf9f7",
    "#d49a94",
    "#8a332e",
    "#5f231f",
)


def _import_matplotlib():
    """Import Matplotlib lazily, raising a clear install hint when absent."""
    try:
        import matplotlib as mpl
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError as error:
        raise ImportError(
            "gpjax.plotting needs Matplotlib. Install it with `pip install matplotlib`."
        ) from error
    return mpl, LinearSegmentedColormap


def register_colormaps() -> tuple[str, ...]:
    """Register the Calibrated Ledger colourmaps with Matplotlib.

    Registers four named colourmaps into ``matplotlib.colormaps`` if they are
    not already present:

    - ``"ledger_seq"`` and ``"ledger_seq_r"``: sequential scale from warm paper
      through oxblood to ink, and its reverse.
    - ``"ledger_div"`` and ``"ledger_div_r"``: diverging scale from ledger blue
      through paper to oxblood, and its reverse.

    Repeated calls are idempotent.

    Returns:
        The names of the four registered colourmaps.

    Raises:
        ImportError: If Matplotlib is not installed.
    """
    mpl, linear_segmented = _import_matplotlib()

    specs = (
        ("ledger_seq", LEDGER_SEQUENTIAL_COLORS),
        ("ledger_div", LEDGER_DIVERGING_COLORS),
    )
    names: list[str] = []
    for base_name, colors in specs:
        cmap = linear_segmented.from_list(base_name, list(colors))
        for name, candidate in (
            (base_name, cmap),
            (f"{base_name}_r", cmap.reversed(f"{base_name}_r")),
        ):
            if name not in mpl.colormaps:
                mpl.colormaps.register(candidate, name=name)
            names.append(name)
    return tuple(names)


def use_style() -> tp.Literal["ledger", "gpjax"]:
    """Apply the GPJax plotting style and register Ledger colourmaps globally.

    If ``qc-core`` is installed, this applies its Calibrated Ledger style, which
    also registers the ledger colour names (for example, ``color="oxblood"``).
    Otherwise, it applies the style file at :data:`STYLE_PATH`. In both cases,
    it registers the Calibrated Ledger colourmaps via
    :func:`register_colormaps` and sets ``image.cmap`` to ``"ledger_seq"``.

    Returns:
        The name of the style that was applied: ``"ledger"`` or ``"gpjax"``.

    Raises:
        ImportError: If Matplotlib is not installed.
    """
    mpl, _ = _import_matplotlib()
    from matplotlib import style

    try:
        from qc_core import plotting as qc_plotting
    except ImportError:
        style.use(STYLE_PATH)
        applied: tp.Literal["ledger", "gpjax"] = "gpjax"
    else:
        qc_plotting.use_ledger_style()
        applied = "ledger"

    register_colormaps()
    mpl.rcParams["image.cmap"] = "ledger_seq"
    return applied
