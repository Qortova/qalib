"""Correctness tests for the preprocessing steps.

Two kinds of test: mathematical properties stated in the method's papers, and black-box
comparisons with an independent implementation (SciPy) where conventions coincide.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.signal import savgol_filter

from herschel import Axis
from herschel.preprocessing import (
    MSC,
    SNV,
    Autoscale,
    Detrend,
    MeanCenter,
    RegionSelect,
    SavitzkyGolay,
)
from herschel.preprocessing._savgol import savgol_operators

RNG = np.random.default_rng(20261110)


def spectra(n=12, p=60):
    """Smooth synthetic spectra with offsets and multiplicative scatter."""
    a = np.linspace(0, 1, p)
    base = np.exp(-((a - 0.3) ** 2) / 0.01) + 0.6 * np.exp(-((a - 0.7) ** 2) / 0.02)
    offs = RNG.normal(0, 0.2, (n, 1))
    mult = RNG.uniform(0.7, 1.3, (n, 1))
    return offs + mult * base + RNG.normal(0, 0.01, (n, p))


# ---------------------------------------------------------------- axis


def test_axis_validation():
    with pytest.raises(ValueError, match="strictly"):
        Axis([1, 2, 2, 3])
    with pytest.raises(ValueError, match="unit"):
        Axis([1, 2, 3], unit="Hz")
    ax = Axis([4000, 3998, 3996], unit="cm-1")
    assert ax.mean_spacing() == -2.0 and ax.is_uniform()


# ---------------------------------------------------------------- scaling


def test_mean_center():
    X = spectra()
    Z = MeanCenter().fit_transform(X)
    assert_allclose(Z.mean(axis=0), 0, atol=1e-14)


@pytest.mark.parametrize("ddof", [0, 1])
def test_autoscale(ddof):
    X = spectra()
    Z = Autoscale(ddof=ddof).fit_transform(X)
    assert_allclose(Z.mean(axis=0), 0, atol=1e-13)
    assert_allclose(Z.std(axis=0, ddof=ddof), 1, rtol=1e-12)


def test_autoscale_zero_variance_column_is_left_unscaled():
    X = spectra()
    X[:, 5] = 3.0
    with pytest.warns(UserWarning, match="zero variance"):
        sc = Autoscale().fit(X)
    assert sc.scale_[5] == 1.0
    assert_allclose(sc.transform(X)[:, 5], 0.0)


# ---------------------------------------------------------------- SNV, MSC, detrend


@pytest.mark.parametrize("ddof", [0, 1])
def test_snv_rows_have_zero_mean_unit_sd(ddof):
    Z = SNV(ddof=ddof).fit_transform(spectra())
    assert_allclose(Z.mean(axis=1), 0, atol=1e-13)
    assert_allclose(Z.std(axis=1, ddof=ddof), 1, rtol=1e-12)


def test_snv_constant_spectrum_becomes_zero():
    X = spectra()
    X[2] = 0.4
    with pytest.warns(UserWarning, match="Constant"):
        Z = SNV().fit(X).transform(X)
    assert_allclose(Z[2], 0.0, atol=1e-15)


def test_msc_recovers_reference_exactly():
    ref = spectra(1)[0]
    X = 0.3 + 1.7 * ref[None, :] + np.array([[0.0], [0.1], [-0.2]]) * (1 + 0 * ref)
    Z = MSC(reference=ref).fit_transform(X * np.array([[1.0], [0.8], [1.25]]))
    assert_allclose(Z, np.broadcast_to(ref, Z.shape), rtol=1e-12, atol=1e-12)


def test_msc_mean_reference():
    X = spectra()
    m = MSC().fit(X)
    assert_allclose(m.reference_, X.mean(axis=0))


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_detrend_removes_polynomial_exactly(order):
    wl = np.linspace(1100, 2498, 700)
    z = (wl - wl.mean()) / 700
    trend = sum(RNG.normal() * z**k for k in range(order + 1))
    X = spectra(5, 700) + trend
    d = Detrend(order=order).fit(X, axis=Axis(wl))
    Z = d.transform(X)
    # Result is orthogonal to every polynomial up to `order` and adding one changes nothing.
    assert_allclose(Z @ d.basis_, 0, atol=1e-10)
    assert_allclose(d.transform(X + 5 * trend), Z, atol=1e-10)


# ---------------------------------------------------------------- Savitzky-Golay


@pytest.mark.parametrize("window,polyorder,deriv", [(5, 2, 0), (11, 2, 1), (15, 3, 2), (21, 4, 1),
                                                    (7, 6, 3), (9, 0, 0)])
@pytest.mark.parametrize("edges,scipy_mode", [("interp", "interp"), ("mirror", "mirror"),
                                              ("nearest", "nearest")])
def test_savgol_matches_scipy(window, polyorder, deriv, edges, scipy_mode):
    X = spectra(4, 80)
    delta = 2.0
    ours = SavitzkyGolay(window, polyorder, deriv, delta=delta, edges=edges).fit_transform(X)
    ref = savgol_filter(X, window, polyorder, deriv=deriv, delta=delta, axis=1, mode=scipy_mode)
    assert_allclose(ours, ref, rtol=1e-9, atol=1e-11)


def test_savgol_truncate_drops_edges():
    X = spectra(3, 50)
    sg = SavitzkyGolay(11, 2, 1, edges="truncate").fit(X, axis=Axis(np.arange(1000, 1100, 2.0)))
    Z = sg.transform(X)
    full = SavitzkyGolay(11, 2, 1).fit_transform(X)
    assert Z.shape == (3, 40)
    assert_allclose(Z, full[:, 5:-5], rtol=1e-12)
    assert_allclose(sg.get_axis_out().values, np.arange(1010, 1090, 2.0))


@pytest.mark.parametrize("deriv", [0, 1, 2])
def test_savgol_is_exact_on_polynomials(deriv):
    # A polynomial of degree <= polyorder is reproduced exactly, edges included (interp).
    u = np.arange(40, dtype=float)
    c = np.array([0.5, -0.3, 0.02, 0.001])
    x = np.polyval(c[::-1], u)
    expected = np.polyval(np.polyder(c[::-1], deriv), u)
    out = SavitzkyGolay(9, 3, deriv).fit_transform(x[None, :])[0]
    assert_allclose(out, expected, rtol=1e-9, atol=1e-9)


def test_savgol_derivative_per_axis_unit():
    wl = np.arange(1100.0, 1300.0, 2.0)
    x = 3.0 * wl / 1000.0
    out = SavitzkyGolay(7, 2, 1, delta="axis").fit(x[None, :], axis=wl).transform(x[None, :])
    assert_allclose(out, 3.0 / 1000.0, rtol=1e-10)


def test_savgol_rejects_uneven_axis_and_bad_params():
    wl = np.cumsum(np.linspace(1, 2, 30))
    with pytest.raises(ValueError, match="evenly spaced"):
        SavitzkyGolay(5, 2).fit(np.ones((2, 30)), axis=wl)
    with pytest.raises(ValueError, match="odd"):
        SavitzkyGolay(4, 2).fit(np.ones((2, 30)))
    with pytest.raises(ValueError, match="deriv"):
        SavitzkyGolay(5, 2, deriv=3).fit(np.ones((2, 30)))


# ---------------------------------------------------------------- region selection


def test_region_select_inclusive_bounds_in_axis_units():
    wl = np.arange(1100.0, 1200.0, 2.0)  # 50 points
    X = np.tile(wl, (2, 1))
    rs = RegionSelect([(1110, 1120), (1150, 1146)]).fit(X, axis=Axis(wl))
    assert_allclose(rs.transform(X)[0], [1110, 1112, 1114, 1116, 1118, 1120, 1146, 1148, 1150])
    assert rs.ranges_ == [[5, 11], [23, 26]]
    assert_allclose(rs.get_axis_out().values, rs.transform(X)[0])


def test_region_select_decreasing_axis_and_overlaps():
    wn = np.arange(4000.0, 3900.0, -4.0)
    rs = RegionSelect([(3990, 3970), (3980, 3960)])
    rs.fit(np.zeros((1, wn.size)), axis=Axis(wn, "cm-1"))
    assert_allclose(rs.get_axis_out().values, np.arange(3988.0, 3959.0, -4.0))
    assert rs.ranges_ == [[3, 11]]


def test_region_select_empty_raises():
    with pytest.raises(ValueError, match="no points"):
        RegionSelect([(5000, 6000)]).fit(np.zeros((1, 10)), axis=np.arange(1000.0, 1010.0))


@pytest.mark.parametrize(("window", "polyorder", "deriv"), [(15, 2, 2), (101, 6, 2), (101, 8, 2),
                                                            (201, 8, 0), (201, 8, 1)])
def test_savgol_kernel_is_accurate_for_wide_windows_and_high_orders(window, polyorder, deriv):
    # Defining property, in exact integer arithmetic on the right-hand side: the kernel gives the
    # derivative at 0 of every monomial u^i, i <= polyorder, exactly.
    from math import factorial

    kernel, left, right = savgol_operators(window, polyorder, deriv, 1.0, "interp")
    h = window // 2
    z = np.arange(-h, h + 1) / h
    for i in range(polyorder + 1):
        expected = factorial(deriv) / h**deriv if i == deriv else 0.0
        assert abs(kernel @ z**i - expected) < 1e-12 / h**deriv
        # The edge rows reproduce the same polynomial's derivative at the first and last points.
        d = factorial(i) / factorial(i - deriv) / h**deriv if i >= deriv else 0.0
        size = factorial(polyorder) / factorial(polyorder - deriv) / h**deriv
        assert abs(left[0] @ z**i - d * (-1.0) ** (i - deriv)) < 1e-11 * size
        assert abs(right[-1] @ z**i - d) < 1e-11 * size
