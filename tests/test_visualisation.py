"""Tests for Matplotlib orbital, sky, magnitude, and statistics plots."""

import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualisation.orbital_plot import plot_orbital_distribution
from visualisation.sky_plot import (
    plot_all_sky,
    plot_magnitude_histogram,
    plot_visibility_statistics,
)


class VisualisationTests(unittest.TestCase):
    def setUp(self):
        self.satellite_data = pd.DataFrame(
            {
                "satellite_id": [1, 2, 3, 4],
                "orbital_plane": [1, 1, 2, 2],
                "x_km": [7000.0, 0.0, -7000.0, 0.0],
                "y_km": [0.0, 7000.0, 0.0, -7000.0],
                "z_km": [0.0, 1000.0, 0.0, -1000.0],
                "azimuth_deg": [0.0, 90.0, 180.0, 270.0],
                "elevation_deg": [80.0, 30.0, 0.0, -5.0],
                "apparent_magnitude": [2.0, 5.0, 6.0, 4.0],
                "sunlit": [True, False, True, True],
            }
        )

    def tearDown(self):
        plt.close("all")

    def test_orbital_plot_shows_earth_satellite_planes_and_sun(self):
        figure = plot_orbital_distribution(
            self.satellite_data,
            sun_direction=np.array([2.0, 0.0, 0.0]),
        )
        axes = figure.axes[0]

        self.assertEqual(axes.name, "3d")
        self.assertEqual(len(axes.collections), 4)  # Earth, two planes, and Sun arrow.
        np.testing.assert_allclose(axes.get_box_aspect(), axes.get_box_aspect()[0])
        self.assertEqual(len(axes.texts), 1)

    def test_all_sky_plot_excludes_below_horizon_and_sets_astronomical_axes(self):
        figure = plot_all_sky(self.satellite_data)
        axes = figure.axes[0]
        point_offsets = np.asarray(axes.collections[0].get_offsets())

        self.assertEqual(axes.name, "polar")
        self.assertEqual(len(point_offsets), 2)
        self.assertAlmostEqual(axes.get_theta_offset(), np.pi / 2.0)
        self.assertEqual(axes.get_theta_direction(), -1)
        self.assertEqual(axes.get_ylim(), (0.0, 90.0))
        self.assertEqual(len(figure.axes), 2)  # Polar axes and magnitude colour bar.

    def test_magnitude_histogram_uses_above_horizon_satellites(self):
        figure = plot_magnitude_histogram(self.satellite_data, bins=4)
        axes = figure.axes[0]
        histogram_count = sum(patch.get_height() for patch in axes.patches)

        self.assertEqual(histogram_count, 1)

    def test_visibility_statistics_compares_all_requested_counts(self):
        summary = {
            "total_satellite_count": 40,
            "sunlit_satellite_count": 20,
            "above_elevation_threshold_count": 12,
            "optically_detectable_count": 5,
        }
        figure = plot_visibility_statistics(summary)
        heights = [bar.get_height() for bar in figure.axes[0].patches]

        self.assertEqual(heights, [40.0, 20.0, 12.0, 5.0])


if __name__ == "__main__":
    unittest.main()
