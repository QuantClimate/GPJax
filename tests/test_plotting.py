import sys
import types

import pytest

mpl = pytest.importorskip("matplotlib")

from gpjax import plotting


def test_use_style_applies_ledger_style_when_qc_core_is_installed() -> None:
    pytest.importorskip("qc_core")
    with mpl.rc_context():
        assert plotting.use_style() == "ledger"
        assert mpl.rcParams["figure.facecolor"] == "#faf9f7"
        assert mpl.rcParams["image.cmap"] == "ledger_seq"


def test_use_style_delegates_to_qc_core_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fake_use_ledger_style() -> None:
        nonlocal called
        called = True

    fake_plotting = types.SimpleNamespace(use_ledger_style=fake_use_ledger_style)
    fake_qc_core = types.SimpleNamespace(plotting=fake_plotting)
    monkeypatch.setitem(sys.modules, "qc_core", fake_qc_core)
    monkeypatch.setitem(sys.modules, "qc_core.plotting", fake_plotting)

    with mpl.rc_context():
        assert plotting.use_style() == "ledger"
        assert called is True
        assert mpl.rcParams["image.cmap"] == "ledger_seq"


def test_use_style_falls_back_to_packaged_style_without_qc_core(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A `None` entry in sys.modules makes `import qc_core` raise ImportError.
    monkeypatch.setitem(sys.modules, "qc_core", None)
    expected = mpl.rc_params_from_file(plotting.STYLE_PATH, use_default_template=False)
    with mpl.rc_context():
        assert plotting.use_style() == "gpjax"
        assert mpl.rcParams["axes.prop_cycle"] == expected["axes.prop_cycle"]
        assert mpl.rcParams["image.cmap"] == "ledger_seq"


def test_use_style_raises_clear_error_without_matplotlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match="needs Matplotlib"):
        plotting.use_style()


def test_register_colormaps_is_idempotent_and_registers_all_variants() -> None:
    expected = ("ledger_seq", "ledger_seq_r", "ledger_div", "ledger_div_r")
    assert plotting.register_colormaps() == expected
    # Calling twice must succeed without warnings or errors.
    assert plotting.register_colormaps() == expected
    for name in expected:
        assert name in mpl.colormaps

    seq = mpl.colormaps["ledger_seq"]
    seq_r = mpl.colormaps["ledger_seq_r"]
    assert seq(0.0) == pytest.approx(seq_r(1.0))
    assert seq(1.0) == pytest.approx(seq_r(0.0))


def test_register_colormaps_raises_clear_error_without_matplotlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match="needs Matplotlib"):
        plotting.register_colormaps()


def test_fallback_style_ships_with_the_package() -> None:
    assert plotting.STYLE_PATH.is_file()
