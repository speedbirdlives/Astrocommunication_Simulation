"""Integration tests for the end-to-end simulation pipeline."""

import unittest

import numpy as np
import pandas as pd

from simulation.simulator import run_simulation


class SimulatorTests(unittest.TestCase):
    def run_example(self, **overrides):
        parameters = {
            "number_of_planes": 3,
            "satellites_per_plane": 5,
            "altitude_km": 550.0,
            "inclination_deg": 53.0,
            "elapsed_seconds": 3600.0,
            "observer_latitude": 48.5,
            "observer_longitude": -123.4,
            "observer_altitude": 0.1,
            "minimum_elevation": 20.0,
            "sun_direction": np.array([1.0, 0.2, 0.1]),
            "random_seed": 42,
        }
        parameters.update(overrides)
        return run_simulation(**parameters)

    def test_pipeline_returns_stable_satellite_rows_and_summary(self):
        first, summary = self.run_example()
        second, second_summary = self.run_example()

        self.assertIsInstance(first, pd.DataFrame)
        self.assertEqual(len(first), 15)
        np.testing.assert_array_equal(first["satellite_id"], np.arange(1, 16))
        np.testing.assert_array_equal(
            first["orbital_plane"],
            np.repeat([1, 2, 3], 5),
        )
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(summary, second_summary)

        required_columns = {
            "satellite_id",
            "orbital_plane",
            "altitude_km",
            "x_km",
            "y_km",
            "z_km",
            "sunlit",
            "azimuth_deg",
            "elevation_deg",
            "observer_distance_km",
            "phase_angle_deg",
            "apparent_magnitude",
            "optically_detectable",
        }
        self.assertTrue(required_columns.issubset(first.columns))

    def test_optical_status_requires_all_three_conditions(self):
        dataframe, summary = self.run_example(magnitude_threshold=6.5)
        expected = (
            dataframe["sunlit"].to_numpy()
            & (dataframe["elevation_deg"].to_numpy() > 0.0)
            & (dataframe["elevation_deg"].to_numpy() >= 20.0)
            & (dataframe["apparent_magnitude"].to_numpy() < 6.5)
        )

        np.testing.assert_array_equal(dataframe["optically_detectable"], expected)
        self.assertEqual(summary["total_satellite_count"], len(dataframe))
        self.assertEqual(summary["sunlit_satellite_count"], int(dataframe["sunlit"].sum()))
        self.assertEqual(
            summary["above_elevation_threshold_count"],
            int(
                (
                    (dataframe["elevation_deg"] > 0.0)
                    & (dataframe["elevation_deg"] >= 20.0)
                ).sum()
            ),
        )
        self.assertEqual(summary["optically_detectable_count"], int(expected.sum()))

    def test_magnitude_threshold_changes_only_final_detection(self):
        permissive, _ = self.run_example(magnitude_threshold=100.0)
        restrictive, _ = self.run_example(magnitude_threshold=-100.0)

        np.testing.assert_array_equal(
            permissive["optically_detectable"],
            permissive["sunlit"] & (permissive["elevation_deg"] >= 20.0),
        )
        self.assertFalse(restrictive["optically_detectable"].any())
        for column in (
            "satellite_id",
            "sunlit",
            "elevation_deg",
            "apparent_magnitude",
        ):
            np.testing.assert_array_equal(permissive[column], restrictive[column])

    def test_brightness_scatter_can_be_enabled_reproducibly(self):
        baseline, _ = self.run_example(brightness_scatter=False)
        scattered, _ = self.run_example(brightness_scatter=True)
        repeated, _ = self.run_example(brightness_scatter=True)

        self.assertFalse(
            np.allclose(
                baseline["apparent_magnitude"],
                scattered["apparent_magnitude"],
            )
        )
        np.testing.assert_array_equal(
            scattered["apparent_magnitude"],
            repeated["apparent_magnitude"],
        )


if __name__ == "__main__":
    unittest.main()
