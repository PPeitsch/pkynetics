"""Unit tests for the Friedman method."""

import unittest
import warnings

import numpy as np
import pytest
from scipy.constants import R

from pkynetics.model_free_methods import friedman_method


class TestFriedmanMethod(unittest.TestCase):
    def setUp(self):
        # Generate sample data
        self.e_a_true = 150000  # J/mol
        self.a_true = 1e15  # 1/s
        self.heating_rates = [5, 10, 20]  # K/min
        self.r = 8.314  # Gas constant in J/(mol·K)

        self.temperature_data = []
        self.conversion_data = []

        for beta in self.heating_rates:
            t = np.linspace(400, 800, 1000)
            time = (t - t[0]) / beta
            k = self.a_true * np.exp(-self.e_a_true / (self.r * t))
            alpha = 1 - np.exp(-k * time)

            self.temperature_data.append(t)
            self.conversion_data.append(alpha)

    def test_friedman_method_accuracy(self):
        activation_energy, pre_exp_factor, conv_levels, r_squared = friedman_method(
            self.temperature_data, self.conversion_data, self.heating_rates
        )

        # Check if mean activation_energy is close to true e_a
        relative_error_e_a = (
            abs(np.nanmean(activation_energy) - self.e_a_true) / self.e_a_true
        )
        self.assertLess(relative_error_e_a, 0.1)  # Allow for up to 10% relative error

        # Check if mean ln(pre_exp_factor) is within a reasonable range of true ln(a)
        ln_a_estimated = np.nanmean(np.log(pre_exp_factor))
        ln_a_true = np.log(self.a_true)
        relative_error_ln_a = abs(ln_a_estimated - ln_a_true) / abs(ln_a_true)
        self.assertLess(relative_error_ln_a, 0.2)  # Allow for up to 20% relative error

        # Check if R-squared values are high
        self.assertGreater(np.nanmean(r_squared), 0.95)

        # Print diagnostic information
        print(f"True E_a: {self.e_a_true}")
        print(f"Mean estimated E_a: {np.nanmean(activation_energy)}")
        print(f"Relative error E_a: {relative_error_e_a}")
        print(f"True ln(A): {ln_a_true}")
        print(f"Mean estimated ln(A): {ln_a_estimated}")
        print(f"Relative error ln(A): {relative_error_ln_a}")
        print(f"R-squared: {np.nanmean(r_squared)}")

    def test_friedman_method_with_noise(self):
        # Add noise to conversion data
        np.random.seed(42)  # for reproducibility
        noisy_conversion_data = []
        for conv in self.conversion_data:
            noise = np.random.normal(0, 0.01, size=conv.shape)
            noisy_conv = np.clip(conv + noise, 0, 1)
            noisy_conversion_data.append(noisy_conv)

        activation_energy, pre_exp_factor, conv_levels, r_squared = friedman_method(
            self.temperature_data, noisy_conversion_data, self.heating_rates
        )

        # Check if mean activation_energy is still within a reasonable range
        self.assertGreater(np.nanmean(activation_energy), self.e_a_true * 0.7)
        self.assertLess(np.nanmean(activation_energy), self.e_a_true * 1.3)

        # Check if R-squared values are still relatively high, but lower due to noise
        self.assertGreater(np.nanmean(r_squared), 0.7)

        # Check if we have a reasonable number of valid (non-nan) results
        valid_results = np.sum(np.isfinite(activation_energy))
        self.assertGreaterEqual(valid_results / len(activation_energy), 0.8)

    def test_invalid_input(self):
        # Test with inconsistent number of datasets
        with self.assertRaises(ValueError):
            friedman_method(
                self.temperature_data[:-1], self.conversion_data, self.heating_rates
            )

        # Test with temperature and conversion arrays of different lengths
        invalid_temp_data = self.temperature_data.copy()
        invalid_temp_data[0] = invalid_temp_data[0][:-1]
        with self.assertRaises(ValueError):
            friedman_method(invalid_temp_data, self.conversion_data, self.heating_rates)

        # Test with negative temperature values
        invalid_temp_data = self.temperature_data.copy()
        invalid_temp_data[0][0] = -1
        with self.assertRaises(ValueError):
            friedman_method(invalid_temp_data, self.conversion_data, self.heating_rates)

        # Test with conversion values outside [0, 1]
        invalid_conv_data = self.conversion_data.copy()
        invalid_conv_data[0][0] = 1.1
        with self.assertRaises(ValueError):
            friedman_method(
                self.temperature_data, invalid_conv_data, self.heating_rates
            )


# --- Noisy curves (issue #123) ----------------------------------------------

E_TRUE = 150e3  # J/mol
BETAS = [5.0, 10.0, 20.0, 40.0]  # K/min


def first_order(betas=BETAS, noise=0.0, n_points=8001, order=1, span=(350.0, 750.0)):
    """Curves of the rate equation integrated in temperature, not of an
    approximation to it: first order, or Avrami-Erofeev for ``order`` > 1."""
    rng = np.random.default_rng(0)
    fine = np.linspace(350.0, 750.0, 200001)
    k = 1e12 * 60 * np.exp(-E_TRUE / (R * fine))
    integral = np.concatenate(([0.0], np.cumsum((k[1:] + k[:-1]) / 2 * np.diff(fine))))
    temperature = np.linspace(*span, n_points)
    conversions = [
        np.clip(
            1
            - np.exp(-((np.interp(temperature, fine, integral) / beta) ** order))
            + rng.normal(0, noise, n_points),
            0,
            1,
        )
        for beta in betas
    ]
    return [temperature] * len(betas), conversions


@pytest.mark.parametrize("order", [1, 2])
def test_clean_curves_give_the_exact_energy_without_a_warning(order):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        energy, factor, _, r_squared = friedman_method(*first_order(order=order), BETAS)

    np.testing.assert_allclose(energy, E_TRUE, rtol=0.002)
    assert np.all(factor > 0)
    assert r_squared.min() > 0.9999


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("n_points", [1000, 8001])
def test_a_little_noise_does_not_break_the_energy(order, n_points):
    """It used to come out as nan, or anywhere from negative to twice the
    value, and worse the finer the sampling."""
    energy, _, _, _ = friedman_method(
        *first_order(order=order, noise=0.002, n_points=n_points), BETAS
    )

    np.testing.assert_allclose(energy, E_TRUE, rtol=0.04)


def test_the_run_outside_the_reaction_does_not_matter():
    """The window follows the reaction, not the length of the run."""
    energy, _, _, _ = friedman_method(*first_order(span=(350.0, 1550.0)), BETAS)

    np.testing.assert_allclose(energy, E_TRUE, rtol=0.002)


def test_points_out_of_order_give_the_same_energy():
    temperatures, conversions = first_order(noise=0.002, n_points=500)
    expected = friedman_method(temperatures, conversions, BETAS)[0]

    shuffle = np.random.default_rng(1).permutation(500)
    energy = friedman_method(
        [t[shuffle] for t in temperatures], [c[shuffle] for c in conversions], BETAS
    )[0]

    np.testing.assert_allclose(energy, expected)


def test_levels_a_curve_does_not_reach_are_reported():
    """Two runs stopped halfway: the levels they reach are not affected."""
    temperatures, conversions = first_order()
    for j in (0, 1):
        reached = conversions[j] <= 0.5
        temperatures[j] = temperatures[j][reached]
        conversions[j] = conversions[j][reached]

    with pytest.warns(UserWarning) as caught:
        energy, _, levels, _ = friedman_method(temperatures, conversions, BETAS)

    messages = [str(w.message) for w in caught]
    assert len(messages) == 3
    assert "heating rate 5 gives no reaction rate" in messages[0]
    assert "heating rate 10 gives no reaction rate" in messages[1]
    assert "No activation energy" in messages[2]
    assert np.isnan(energy[levels > 0.5]).all()
    np.testing.assert_allclose(energy[levels < 0.49], E_TRUE, rtol=0.01)


def test_a_curve_that_levels_off_below_one_keeps_its_window_off_the_plateau():
    temperatures, conversions = first_order()
    conversions = [c * 0.5 for c in conversions]

    with pytest.warns(UserWarning):
        energy, _, levels, _ = friedman_method(temperatures, conversions, BETAS)

    np.testing.assert_allclose(energy[levels < 0.49], E_TRUE, rtol=0.01)


def test_a_curve_with_too_few_points_is_reported_not_fatal():
    temperatures, conversions = first_order()
    temperatures = temperatures[:3] + [np.array([500.0, 550.0, 600.0])]
    conversions = conversions[:3] + [np.array([0.0, 0.5, 1.0])]

    with pytest.warns(UserWarning, match="heating rate 40 gives no reaction rate"):
        energy, _, _, _ = friedman_method(temperatures, conversions, BETAS)

    np.testing.assert_allclose(energy, E_TRUE, rtol=0.002)


@pytest.mark.parametrize("window", [0.0, -0.1, 0.6])
def test_an_impossible_window_is_rejected(window):
    with pytest.raises(ValueError, match="conversion_window"):
        friedman_method(*first_order(), BETAS, conversion_window=window)


if __name__ == "__main__":
    unittest.main()
