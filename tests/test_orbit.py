"""Tests for circular constellation generation and orbital propagation."""

import unittest

import numpy as np

from models.orbit import (
    EARTH_RADIUS_KM,
    generate_constellation,
    propagate_satellites,
)


class OrbitModelTests(unittest.TestCase):
    def test_constellation_orbital_radius_and_even_nodes(self):
        altitude_km = 550.0
        satellites = generate_constellation(4, 8, altitude_km, 53.0, random_seed=11)

        self.assertEqual(len(satellites["semi_major_axis_km"]), 32)
        np.testing.assert_allclose(satellites["semi_major_axis_km"], EARTH_RADIUS_KM + altitude_km)
        np.testing.assert_allclose(
            satellites["ascending_node_deg"].reshape(4, 8)[:, 0],
            [0.0, 90.0, 180.0, 270.0],
        )

        positions = propagate_satellites(satellites, elapsed_seconds=1234.0)
        np.testing.assert_allclose(
            np.linalg.norm(positions, axis=1),
            EARTH_RADIUS_KM + altitude_km,
            rtol=1e-12,
        )

    def test_inclination_is_applied_to_orbital_plane(self):
        satellites = generate_constellation(1, 4, 500.0, 60.0, random_seed=3)
        # At Ω=0, orbital-plane coordinates satisfy z / y = tan(i).
        positions = propagate_satellites(satellites, elapsed_seconds=0.0)
        non_equatorial = np.abs(positions[:, 1]) > 1e-8
        np.testing.assert_allclose(
            positions[non_equatorial, 2] / positions[non_equatorial, 1],
            np.tan(np.deg2rad(60.0)),
            rtol=1e-12,
        )

    def test_rotation_matrix_order_and_mean_motion(self):
        altitude_km = 550.0
        inclination_deg = 60.0
        satellites = generate_constellation(
            1,
            1,
            altitude_km,
            inclination_deg,
            random_seed=7,
        )
        satellites["mean_anomaly_rad"][0] = np.pi / 2.0
        satellites["ascending_node_deg"][0] = 90.0
        semi_major_axis = EARTH_RADIUS_KM + altitude_km
        expected_position = np.array(
            [
                -semi_major_axis * np.cos(np.deg2rad(inclination_deg)),
                0.0,
                semi_major_axis * np.sin(np.deg2rad(inclination_deg)),
            ]
        )

        position = propagate_satellites(satellites, elapsed_seconds=0.0)[0]

        np.testing.assert_allclose(position, expected_position, atol=1e-10)
        np.testing.assert_allclose(
            satellites["mean_motion_rad_s"][0],
            np.sqrt(398600.4418 / semi_major_axis**3),
        )

    def test_positions_change_with_elapsed_time(self):
        satellites = generate_constellation(2, 3, 550.0, 45.0, random_seed=5)
        initial = propagate_satellites(satellites, elapsed_seconds=0.0)
        later = propagate_satellites(satellites, elapsed_seconds=60.0)
        self.assertFalse(np.allclose(initial, later))

    def test_random_seed_reproduces_constellation(self):
        first = generate_constellation(5, 7, 600.0, 53.0, random_seed=123)
        second = generate_constellation(5, 7, 600.0, 53.0, random_seed=123)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])

    def test_satellites_in_same_shell_keep_constant_radius(self):
        satellites = generate_constellation(3, 5, 1200.0, 87.9, random_seed=9)
        for elapsed in (0.0, 900.0, 3600.0, 86400.0):
            radii = np.linalg.norm(propagate_satellites(satellites, elapsed), axis=1)
            np.testing.assert_allclose(radii, EARTH_RADIUS_KM + 1200.0, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
