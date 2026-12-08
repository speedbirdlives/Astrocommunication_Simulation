"""Tests for satellite phase-angle and Lambertian magnitude calculations."""

import unittest

import numpy as np

from models.brightness import (
    DEFAULT_EFFECTIVE_AREA_M2,
    DEFAULT_SCATTER_SIGMA_MAG,
    SOLAR_V_MAGNITUDE,
    calculate_apparent_magnitude,
    calculate_phase_angle,
)


class BrightnessTests(unittest.TestCase):
    def test_phase_angle_uses_sun_satellite_observer_geometry(self):
        satellites = np.array([[7000.0, 0.0, 0.0], [7000.0, 0.0, 0.0]])
        observers = np.array([[8000.0, 0.0, 0.0], [6000.0, 0.0, 0.0]])

        phase = calculate_phase_angle(satellites, [5.0, 0.0, 0.0], observers)

        np.testing.assert_allclose(phase, [0.0, 180.0])

    def test_lambertian_magnitudes_match_paper_equation_at_multiple_phases(self):
        phases_deg = np.array([0.0, 45.0, 90.0, 135.0])
        distance_km = 550.0
        phase_rad = np.deg2rad(phases_deg)
        phase_function = (
            (np.pi - phase_rad) * np.cos(phase_rad) + np.sin(phase_rad)
        )
        expected = SOLAR_V_MAGNITUDE - 2.5 * np.log10(
            (2.0 / (3.0 * np.pi**2))
            * DEFAULT_EFFECTIVE_AREA_M2
            * phase_function
            / (distance_km * 1000.0) ** 2
        )

        actual = calculate_apparent_magnitude(phases_deg, distance_km)

        np.testing.assert_allclose(actual, expected)

    def test_magnitude_follows_inverse_square_distance_term(self):
        near = calculate_apparent_magnitude(60.0, 500.0)
        far = calculate_apparent_magnitude(60.0, 1000.0)

        np.testing.assert_allclose(far - near, 5.0 * np.log10(2.0))

    def test_increasing_effective_area_makes_satellite_brighter(self):
        baseline = calculate_apparent_magnitude(60.0, 550.0, effective_area=0.8)
        doubled_area = calculate_apparent_magnitude(60.0, 550.0, effective_area=1.6)

        np.testing.assert_allclose(doubled_area - baseline, -2.5 * np.log10(2.0))

    def test_gaussian_scatter_is_optional_and_reproducible(self):
        no_scatter = calculate_apparent_magnitude([30.0, 70.0, 120.0], 550.0)
        first = calculate_apparent_magnitude(
            [30.0, 70.0, 120.0], 550.0, scatter=True, random_seed=42
        )
        second = calculate_apparent_magnitude(
            [30.0, 70.0, 120.0], 550.0, scatter=True, random_seed=42
        )

        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.any(first != no_scatter))
        self.assertEqual(DEFAULT_SCATTER_SIGMA_MAG, 0.5)

    def test_phase_function_boundaries_are_handled(self):
        magnitudes = calculate_apparent_magnitude([0.0, 179.999, 180.0], 550.0)

        self.assertTrue(np.isfinite(magnitudes[0]))
        self.assertTrue(np.isfinite(magnitudes[1]))
        self.assertTrue(np.isposinf(magnitudes[2]))
        self.assertGreater(magnitudes[1], magnitudes[0])


if __name__ == "__main__":
    unittest.main()
