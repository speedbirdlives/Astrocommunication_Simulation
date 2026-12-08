"""Tests for observer coordinates and geometric satellite visibility."""

import unittest

import numpy as np

from models.orbit import EARTH_RADIUS_KM
from models.visibility import calculate_visibility


def local_satellite_position(
    latitude_deg: float,
    longitude_deg: float,
    altitude_km: float,
    elevation_deg: float,
    azimuth_deg: float,
    distance_km: float = 1000.0,
) -> np.ndarray:
    """Build a test satellite position from a local east-north-up direction."""
    latitude = np.deg2rad(latitude_deg)
    longitude = np.deg2rad(longitude_deg)
    elevation = np.deg2rad(elevation_deg)
    azimuth = np.deg2rad(azimuth_deg)
    cos_latitude = np.cos(latitude)
    sin_latitude = np.sin(latitude)
    cos_longitude = np.cos(longitude)
    sin_longitude = np.sin(longitude)

    zenith = np.array(
        [cos_latitude * cos_longitude, cos_latitude * sin_longitude, sin_latitude]
    )
    east = np.array([-sin_longitude, cos_longitude, 0.0])
    north = np.array(
        [-sin_latitude * cos_longitude, -sin_latitude * sin_longitude, cos_latitude]
    )
    direction = (
        np.sin(elevation) * zenith
        + np.cos(elevation) * (np.sin(azimuth) * east + np.cos(azimuth) * north)
    )
    observer_position = (EARTH_RADIUS_KM + altitude_km) * zenith
    return observer_position + distance_km * direction


class VisibilityTests(unittest.TestCase):
    def test_satellite_directly_above_observer(self):
        observer_position = np.array([[EARTH_RADIUS_KM + 1.0, 0.0, 0.0]])
        satellite = observer_position + np.array([[1000.0, 0.0, 0.0]])
        visible, elevation, azimuth, distance = calculate_visibility(
            satellite, 0.0, 0.0, 1.0, minimum_elevation=20.0
        )

        np.testing.assert_array_equal(visible, [True])
        np.testing.assert_allclose(elevation, [90.0])
        self.assertTrue(np.isnan(azimuth[0]))
        np.testing.assert_allclose(distance, [1000.0])

    def test_satellite_below_horizon(self):
        satellite = local_satellite_position(0.0, 0.0, 0.0, -10.0, 90.0, 3000.0)
        visible, elevation, _, _ = calculate_visibility(
            satellite[None, :], 0.0, 0.0, 0.0, minimum_elevation=0.0
        )

        np.testing.assert_array_equal(visible, [False])
        self.assertLess(elevation[0], 0.0)

    def test_satellite_at_horizon_is_not_visible(self):
        observer_position = np.array([EARTH_RADIUS_KM, 0.0, 0.0])
        satellite = observer_position + np.array([0.0, 1000.0, 0.0])
        visible, elevation, _, _ = calculate_visibility(
            satellite[None, :], 0.0, 0.0, 0.0, minimum_elevation=0.0
        )

        np.testing.assert_array_equal(visible, [False])
        np.testing.assert_allclose(elevation, [0.0], atol=1e-12)

    def test_minimum_elevation_filters_satellites(self):
        positions = np.array(
            [
                local_satellite_position(0.0, 0.0, 0.0, 10.0, 0.0),
                local_satellite_position(0.0, 0.0, 0.0, 30.0, 90.0),
                local_satellite_position(0.0, 0.0, 0.0, 60.0, 180.0),
            ]
        )
        visible, elevation, azimuth, distance = calculate_visibility(
            positions, 0.0, 0.0, 0.0, minimum_elevation=20.0
        )

        np.testing.assert_array_equal(visible, [False, True, True])
        np.testing.assert_allclose(elevation, [10.0, 30.0, 60.0], atol=1e-12)
        np.testing.assert_allclose(azimuth, [0.0, 90.0, 180.0], atol=1e-12)
        np.testing.assert_allclose(distance, [1000.0, 1000.0, 1000.0])

    def test_latitude_and_longitude_define_observer_local_frame(self):
        for latitude, longitude in ((45.0, 120.0), (-33.0, -70.0)):
            satellite = local_satellite_position(
                latitude, longitude, 0.5, 35.0, 225.0
            )
            visible, elevation, azimuth, distance = calculate_visibility(
                satellite[None, :],
                latitude,
                longitude,
                0.5,
                minimum_elevation=20.0,
            )

            np.testing.assert_array_equal(visible, [True])
            np.testing.assert_allclose(elevation, [35.0], atol=1e-12)
            np.testing.assert_allclose(azimuth, [225.0], atol=1e-12)
            np.testing.assert_allclose(distance, [1000.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
