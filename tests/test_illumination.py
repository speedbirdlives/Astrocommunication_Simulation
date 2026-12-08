"""Tests for cylindrical Earth-shadow illumination classification."""

import unittest

import numpy as np

from models.illumination import calculate_illumination
from models.orbit import EARTH_RADIUS_KM


class IlluminationTests(unittest.TestCase):
    def test_satellite_toward_sun_is_illuminated(self):
        positions = np.array([[2.0 * EARTH_RADIUS_KM, 0.0, 0.0]])
        np.testing.assert_array_equal(calculate_illumination(positions, [1.0, 0.0, 0.0]), [True])

    def test_satellite_behind_earth_is_shadowed(self):
        positions = np.array([[-2.0 * EARTH_RADIUS_KM, 0.0, 0.0]])
        np.testing.assert_array_equal(calculate_illumination(positions, [4.0, 0.0, 0.0]), [False])

    def test_satellite_outside_shadow_cylinder_is_illuminated(self):
        positions = np.array([[-2.0 * EARTH_RADIUS_KM, EARTH_RADIUS_KM + 1.0, 0.0]])
        np.testing.assert_array_equal(calculate_illumination(positions, [1.0, 0.0, 0.0]), [True])

    def test_shadow_boundary_is_illuminated_but_just_inside_is_shadowed(self):
        positions = np.array(
            [
                [-2.0 * EARTH_RADIUS_KM, EARTH_RADIUS_KM, 0.0],
                [-2.0 * EARTH_RADIUS_KM, EARTH_RADIUS_KM - 1e-3, 0.0],
            ]
        )
        np.testing.assert_array_equal(
            calculate_illumination(positions, [1.0, 0.0, 0.0]),
            [True, False],
        )

    def test_multiple_satellites_are_classified_independently(self):
        positions = np.array(
            [
                [2.0 * EARTH_RADIUS_KM, 0.0, 0.0],
                [-2.0 * EARTH_RADIUS_KM, 0.0, 0.0],
                [-2.0 * EARTH_RADIUS_KM, 2.0 * EARTH_RADIUS_KM, 0.0],
            ]
        )
        result = calculate_illumination(positions, [10.0, 0.0, 0.0])
        np.testing.assert_array_equal(result, [True, False, True])
        self.assertEqual(result.shape, (3,))

    def test_invalid_dimensions_and_zero_sun_direction_are_rejected(self):
        with self.assertRaises(ValueError):
            calculate_illumination(np.array([1.0, 2.0, 3.0]), [1.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            calculate_illumination(np.zeros((1, 3)), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
