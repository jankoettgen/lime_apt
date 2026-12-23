"""The sign of q is the sign of the curvature, and the fit table gives slope and curvature at the
center of the data (issue #128).

q = (R²quadratic / R²linear − 1)·sign(p2): before, the sign was that of p1, the slope of the parabola at
x = 0 -- a point mostly far outside the data (fields of 20 to 30 V/nm), so the sign depended on where
x = 0 lies, not on the data: shifting every x by a constant could turn it over. A deliberate change of
a result: only the sign of q can change, its magnitude stays.

The slope and curvature at the center, p'(x̄) and p''(x̄) at the mean x̄ of the fitted points, with
their errors from the covariance, say what the data do where they are.
"""

from __future__ import annotations

import numpy as np
import pytest

from lime_apt.analysis import compare


def _q_before(linear, quadratic) -> float:
    """q as computed up to now: the sign of p1."""
    return float((quadratic.r2 / linear.r2 - 1.0) * np.sign(quadratic.coefficients[1]))


def _fits(x, y):
    return compare.poly_fit(x, y, 1), compare.poly_fit(x, y, 2)


NOISE = np.array([0.02, -0.03, 0.01, 0.025, -0.015, -0.02, 0.03, -0.01, 0.005])


def test_convex_data_have_a_positive_q_although_they_rise_and_p1_is_negative():
    x = np.linspace(2.0, 10.0, 9)
    y = 0.1 * x**2 - 0.3 * x + NOISE  # rises over the whole range, bends up
    lin, quad = _fits(x, y)
    assert np.all(np.diff(y) > 0) and quad.coefficients[1] < 0 and quad.coefficients[2] > 0
    assert compare.q_value(lin, quad) > 0


def test_concave_data_have_a_negative_q_although_p1_is_positive():
    x = np.linspace(2.0, 10.0, 9)
    y = -0.1 * x**2 + 3.0 * x + NOISE  # rises over the whole range, bends down
    lin, quad = _fits(x, y)
    assert np.all(np.diff(y) > 0) and quad.coefficients[1] > 0 and quad.coefficients[2] < 0
    assert compare.q_value(lin, quad) < 0


@pytest.mark.parametrize("shift", [-20.0, -3.0, 7.5, 25.0])
def test_q_does_not_change_when_every_x_is_shifted_by_a_constant(shift):
    """The old sign(p1) turned over between these shifts (the slope at x = 0 moves with them)."""
    x = np.linspace(0.0, 10.0, 9)
    y = 0.1 * x**2 - 0.3 * x + NOISE
    q = compare.q_value(*_fits(x, y))
    shifted = compare.q_value(*_fits(x + shift, y))
    assert shifted == pytest.approx(q, rel=1e-9)


@pytest.mark.parametrize("seed", range(8))
def test_the_magnitude_of_q_is_the_one_before(seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(15.0, 35.0, 7))
    y = rng.normal(0.0, 1.0) + rng.normal(0.0, 0.3) * x + rng.normal(0.0, 0.02) * x**2 + rng.normal(0.0, 0.5, 7)
    lin, quad = _fits(x, y)
    assert abs(compare.q_value(lin, quad)) == pytest.approx(abs(_q_before(lin, quad)), rel=1e-12)
    assert np.sign(compare.q_value(lin, quad)) == np.sign(quad.coefficients[2]) == compare.curvature_sign(quad)


def test_slope_and_curvature_at_the_center_are_the_derivatives_at_the_mean_x():
    x = np.linspace(20.0, 30.0, 9)
    y = 2.0 - 0.4 * x + 0.03 * x**2 - 0.0005 * x**3 + NOISE
    for degree in (1, 2, 3):
        fit = compare.poly_fit(x, y, degree)
        d = compare.derivatives_at_center(fit)
        assert d.center == pytest.approx(np.mean(x))
        p = np.polynomial.Polynomial(fit.coefficients)
        assert d.slope == pytest.approx(p.deriv(1)(d.center), rel=1e-9)
        assert d.curvature == pytest.approx(p.deriv(2)(d.center), rel=1e-9, abs=1e-12)
        # errors from the covariance: g^T C g with g the derivative of p'(x̄) (or p''(x̄)) by p0 ... pk
        k = np.arange(degree + 1)
        g1 = np.where(k >= 1, k * d.center ** np.maximum(k - 1, 0), 0.0)
        g2 = np.where(k >= 2, k * (k - 1) * d.center ** np.maximum(k - 2, 0), 0.0)
        assert d.slope_error == pytest.approx(np.sqrt(g1 @ fit.covariance @ g1), rel=1e-6)
        assert d.curvature_error == pytest.approx(np.sqrt(g2 @ fit.covariance @ g2), rel=1e-6, abs=1e-12)
    line = compare.derivatives_at_center(compare.poly_fit(x, y, 1))
    assert line.curvature == 0.0 and line.curvature_error == 0.0


def test_slope_and_curvature_at_the_center_stay_exact_for_x_close_together_far_from_zero():
    """The case where the coefficients in x are huge (p2 ~ 3e14 per (V/nm)²): the derivatives at the
    center come from the fit in the centred variable, not from those coefficients."""
    u = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    x = 23.6673 + 1e-8 * u
    y = 4.97 - 0.1 * u + 0.03 * u**2 + np.array([0.004, -0.006, 0.002, 0.005, -0.003])
    d = compare.derivatives_at_center(compare.poly_fit(x, y, 2))
    exact = np.polynomial.Polynomial.fit(u, y, 2).convert()  # in u = (x - 23.6673) / 1e-8, centred already
    assert d.slope == pytest.approx(exact.deriv(1)(0.0) / 1e-8, rel=1e-6)
    assert d.curvature == pytest.approx(exact.deriv(2)(0.0) / 1e-16, rel=1e-6)


def test_a_fit_through_its_points_has_derivatives_but_no_errors():
    x = np.array([1.0, 2.0, 4.0])
    fit = compare.poly_fit(x, x**2, 2)
    d = compare.derivatives_at_center(fit)
    assert d.slope == pytest.approx(2 * np.mean(x)) and d.curvature == pytest.approx(2.0)
    assert np.isnan(d.slope_error) and np.isnan(d.curvature_error)


def test_the_reference_gives_the_same_q_and_derivatives():
    from lime_apt.reference import compare as reference

    x = np.linspace(18.0, 30.0, 9)
    y = 0.05 * x**2 - 1.0 * x + NOISE
    for sigma in (None, np.full(9, 0.02)):
        lin, quad = compare.poly_fit(x, y, 1, sigma=sigma), compare.poly_fit(x, y, 2, sigma=sigma)
        slow_lin, slow_quad = reference.poly_fit(x, y, 1, sigma=sigma), reference.poly_fit(x, y, 2, sigma=sigma)
        assert compare.q_value(lin, quad) == pytest.approx(reference.q_value(slow_lin, slow_quad), rel=1e-9)
        assert compare.q_value(lin, quad) > 0  # convex; p1 < 0
        for fast, slow in ((lin, slow_lin), (quad, slow_quad)):
            d, r = compare.derivatives_at_center(fast), reference.derivatives_at_center(slow, x)
            assert (d.center, d.slope, d.curvature) == pytest.approx((r["center"], r["slope"], r["curvature"]), rel=1e-8, abs=1e-12)
            assert (d.slope_error, d.curvature_error) == pytest.approx((r["slope_error"], r["curvature_error"]), rel=1e-6, abs=1e-12)
