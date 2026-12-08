"""Orchestrate the simplified satellite visibility simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.brightness import calculate_apparent_magnitude, calculate_phase_angle
from models.illumination import calculate_illumination
from models.orbit import generate_constellation, propagate_satellites
from models.visibility import calculate_observer_position, calculate_visibility

DEFAULT_MAGNITUDE_THRESHOLD = 6.5


def run_simulation(
    number_of_planes: int,
    satellites_per_plane: int,
    altitude_km: float,
    inclination_deg: float,
    elapsed_seconds: float,
    observer_latitude: float,
    observer_longitude: float,
    observer_altitude: float,
    minimum_elevation: float,
    sun_direction: np.ndarray,
    magnitude_threshold: float = DEFAULT_MAGNITUDE_THRESHOLD,
    random_seed: int | None = 42,
    brightness_scatter: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run orbital propagation and evaluate simplified optical detectability.

    The magnitude threshold defaults to ``6.5``, matching the paper's
    dark-sky naked-eye comparison cut, and can be overridden. The paper states
    this cut in g'-band while the brightness model defaults to V-band, so
    applying it directly is a cross-band approximation. A satellite is
    counted as optically detectable only if it is sunlit, meets the geometric
    elevation threshold, and has magnitude strictly less than the threshold.

    Satellite IDs are assigned once in plane-major order and retained in every
    output row. Orbital phase offsets are reproducible through ``random_seed``.

    Args:
        number_of_planes: Number of equally distributed orbital planes.
        satellites_per_plane: Satellite count in each orbital plane.
        altitude_km: Circular orbital altitude above Earth's surface.
        inclination_deg: Inclination shared by the generated planes.
        elapsed_seconds: Elapsed propagation time from the initial anomalies.
        observer_latitude: Observer latitude in degrees.
        observer_longitude: Observer longitude in degrees.
        observer_altitude: Observer altitude above sea level, in kilometres.
        minimum_elevation: Minimum observer elevation in degrees.
        sun_direction: Earth-to-Sun direction in the same ECI frame.
        magnitude_threshold: Strict upper bound for apparent magnitude;
            defaults to the paper's 6.5 magnitude cut.
        random_seed: Seed for reproducible orbital phase offsets.
        brightness_scatter: Whether to add the paper's Gaussian magnitude
            scatter. It uses ``random_seed`` for reproducibility.

    Returns:
        A pair ``(satellite_dataframe, summary)``. The DataFrame has one row
        per satellite; ``summary`` contains total, sunlit, elevation-qualified,
        and optically detectable counts.
    """
    if isinstance(magnitude_threshold, (bool, np.bool_)):
        raise TypeError("magnitude_threshold must be a finite number.")
    magnitude_limit = float(magnitude_threshold)
    if not np.isfinite(magnitude_limit):
        raise ValueError("magnitude_threshold must be finite.")

    satellites = generate_constellation(
        number_of_planes,
        satellites_per_plane,
        altitude_km,
        inclination_deg,
        random_seed=random_seed,
    )
    positions = propagate_satellites(satellites, elapsed_seconds)
    sunlit = calculate_illumination(positions, sun_direction)
    above_elevation, elevation_deg, azimuth_deg, distance_km = calculate_visibility(
        positions,
        observer_latitude,
        observer_longitude,
        observer_altitude,
        minimum_elevation,
    )

    observer_position = calculate_observer_position(
        observer_latitude,
        observer_longitude,
        observer_altitude,
    )
    phase_angle_deg = calculate_phase_angle(
        positions,
        sun_direction,
        observer_position,
    )
    apparent_magnitude = calculate_apparent_magnitude(
        phase_angle_deg,
        distance_km,
        scatter=brightness_scatter,
        random_seed=random_seed,
    )
    optically_detectable = (
        sunlit & above_elevation & (apparent_magnitude < magnitude_limit)
    )

    satellite_count = len(positions)
    satellite_ids = np.arange(1, satellite_count + 1, dtype=int)
    orbital_planes = np.repeat(
        np.arange(1, number_of_planes + 1, dtype=int),
        satellites_per_plane,
    )
    dataframe = pd.DataFrame(
        {
            "satellite_id": satellite_ids,
            "orbital_plane": orbital_planes,
            "altitude_km": np.full(satellite_count, float(altitude_km)),
            "x_km": positions[:, 0],
            "y_km": positions[:, 1],
            "z_km": positions[:, 2],
            "sunlit": sunlit,
            "azimuth_deg": azimuth_deg,
            "elevation_deg": elevation_deg,
            "observer_distance_km": distance_km,
            "phase_angle_deg": phase_angle_deg,
            "apparent_magnitude": apparent_magnitude,
            "optically_detectable": optically_detectable,
        }
    )
    summary = {
        "total_satellite_count": satellite_count,
        "sunlit_satellite_count": int(np.count_nonzero(sunlit)),
        "above_elevation_threshold_count": int(np.count_nonzero(above_elevation)),
        "optically_detectable_count": int(np.count_nonzero(optically_detectable)),
    }
    return dataframe, summary
