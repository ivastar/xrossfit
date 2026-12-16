import numpy as np
import pytest
from scipy.optimize import lsq_linear

from xrossfit import JointFitConfig, JointTemplateFitter


@pytest.mark.parametrize("order", [-1, 0, 1, 2])
def test_joint_solver_matches_bounded_reference(order):
    """Compare with the full bounded system in well-scaled units."""
    rng = np.random.default_rng(42)
    n_temp = 5
    design = rng.normal(size=(415, n_temp + order + 1))
    # The polynomial affects only the spectrum. Keep its intercept negative.
    design[:9, n_temp:] = 0
    truth = np.r_[[-0.4, 1.0, 0.1, 0.0, 0.8], -np.ones(order + 1)]
    y = design @ truth + rng.normal(size=len(design))
    lower = np.r_[np.zeros(n_temp), np.full(order + 1, -np.inf)]
    expected = lsq_linear(design, y, bounds=(lower, np.inf), method="bvls", tol=1e-12)
    assert expected.success

    fitter = JointTemplateFitter(JointFitConfig(np.array([1.0]), polynomial_order=order))
    scales = np.r_[np.geomspace(1e12, 1e16, n_temp), np.full(order + 1, 1e19)]
    actual = fitter._solve_linear(design * scales, y, n_temp)
    np.testing.assert_allclose(actual * scales, expected.x, atol=1e-11, rtol=1e-10)
    assert np.all(actual[:n_temp] >= 0)
    if order >= 0:
        assert actual[n_temp] < 0


def test_unconstrained_fit_keeps_signed_templates():
    fitter = JointTemplateFitter(JointFitConfig(np.array([1.0]), non_negative_templates=False))
    y = np.array([-1.0, 2.0, -3.0])
    np.testing.assert_allclose(fitter._solve_linear(np.eye(3), y, 2), y)


@pytest.mark.parametrize("zero_weight", [False, True])
def test_rank_deficient_polynomial(zero_weight):
    # A single valid spectral pixel, or no spectral weight at all.
    design = np.array([[1.0, 0, 0], [1.0, 0, 0], [1.0, 1, 0.5]])
    y = np.array([3.0, 3.0, -1.0])
    if zero_weight:
        design[-1] = 0
        y[-1] = 0
    fitter = JointTemplateFitter(JointFitConfig(np.array([1.0]), polynomial_order=1))
    coeff = fitter._solve_linear(design, y, 1)
    np.testing.assert_allclose(design @ coeff, y, atol=1e-12)
    assert coeff[0] == pytest.approx(3.0)


def test_unobservable_and_degenerate_templates():
    fitter = JointTemplateFitter(JointFitConfig(np.array([1.0])))
    x = np.arange(10.0)
    # One invisible template and one entirely in the polynomial subspace.
    design = np.column_stack((x, np.zeros_like(x), np.ones_like(x), np.ones_like(x)))
    y = 2 * x - 1
    coeff = fitter._solve_linear(design, y, 3)
    assert np.all(coeff[:3] >= 0)
    np.testing.assert_allclose(design @ coeff, y, atol=1e-12)
    np.testing.assert_allclose(fitter._solve_linear(design[:, [0, 1, 3]], y, 2), [2, 0, -1], atol=1e-12)


def test_nnls_failure_preserves_bounds_and_refits_polynomial(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("Maximum number of iterations reached")

    monkeypatch.setattr("xrossfit.fitter.nnls", fail)
    fitter = JointTemplateFitter(JointFitConfig(np.array([1.0])))
    design = np.array([[1.0, 0.0], [1.0, 1.0], [2.0, 1.0]])
    y = np.array([-1.0, -3.0, -4.0])
    # Clipping the unconstrained template coefficient would leave the intercept at -2.
    np.testing.assert_allclose(fitter._solve_linear(design, y, 1), [0, -3.5], atol=1e-12)
