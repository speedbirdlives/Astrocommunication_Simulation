"""Generate and propagate synthetic satellites in circular Earth orbits."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

EARTH_RADIUS_KM = 6371.0
EARTH_MU_KM3_S2 = 398600.4418

OrbitParameters: TypeAlias = dict[str, NDArray[np.float64]]


def _positive_integer(value: int, name: str) -> int:
    """Validate a positive integer argument."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return int(value)


def generate_constellation(
    number_of_planes: int,
    satellites_per_plane: int,
    altitude_km: float,
    inclination_deg: float,
    random_seed: int | None = None,
) -> OrbitParameters:
    """Generate orbital parameters for a synthetic circular constellation.

    Orbital planes have evenly spaced longitudes of ascending node. Satellites
    are evenly spaced in mean anomaly within each plane, with an optional
    random phase offset per plane. Supplying ``random_seed`` makes those
    offsets reproducible.

    Args:
        number_of_planes: Number of equally distributed orbital planes.
        satellites_per_plane: Number of satellites in each plane.
        altitude_km: Circular-orbit altitude above Earth's mean radius.
        inclination_deg: Orbital inclination, in degrees.
        random_seed: Optional seed for reproducible phase offsets.

    Returns:
        A dictionary of one-dimensional NumPy arrays, one entry per satellite:
        ``semi_major_axis_km``, ``inclination_deg``,
        ``ascending_node_deg``, ``mean_anomaly_rad``,
        ``mean_motion_rad_s``, and ``argument_of_periapsis_deg``.

    Raises:
        TypeError: If plane counts are not integers.
        ValueError: If counts or orbital parameters are outside valid ranges.
    """
    plane_count = _positive_integer(number_of_planes, "number_of_planes")
    satellite_count = _positive_integer(satellites_per_plane, "satellites_per_plane")

    if not np.isfinite(altitude_km) or altitude_km < 0:
        raise ValueError("altitude_km must be a finite, non-negative value.")
    if not np.isfinite(inclination_deg) or not 0 <= inclination_deg <= 180:
        raise ValueError("inclination_deg must be finite and between 0 and 180.")
    if random_seed is not None and (
        isinstance(random_seed, (bool, np.bool_))
        or not isinstance(random_seed, (int, np.integer))
    ):
        raise TypeError("random_seed must be an integer or None.")

    semi_major_axis_km = EARTH_RADIUS_KM + float(altitude_km)
    mean_motion_rad_s = np.sqrt(EARTH_MU_KM3_S2 / semi_major_axis_km**3)

    plane_indices = np.repeat(np.arange(plane_count), satellite_count)
    satellites_total = plane_count * satellite_count
    ascending_nodes_deg = plane_indices * (360.0 / plane_count)
    base_anomalies = np.arange(satellite_count) * (2.0 * np.pi / satellite_count)

    rng = np.random.default_rng(random_seed)
    phase_offsets = rng.uniform(0.0, 2.0 * np.pi / satellite_count, size=plane_count)
    mean_anomalies_rad = (
        base_anomalies[np.tile(np.arange(satellite_count), plane_count)]
        + phase_offsets[plane_indices]
    ) % (2.0 * np.pi)

    return {
        "semi_major_axis_km": np.full(satellites_total, semi_major_axis_km),
        "inclination_deg": np.full(satellites_total, float(inclination_deg)),
        "ascending_node_deg": ascending_nodes_deg.astype(float),
        "mean_anomaly_rad": mean_anomalies_rad,
        "mean_motion_rad_s": np.full(satellites_total, mean_motion_rad_s),
        "argument_of_periapsis_deg": np.zeros(satellites_total),
    }


def propagate_satellites(
    satellites: OrbitParameters,
    elapsed_seconds: float,
) -> NDArray[np.float64]:
    """Calculate satellite Earth-centred inertial positions at elapsed time.

    Mean anomaly advances as ``M = M0 + n * elapsed_seconds``. The resulting
    circular-orbit coordinates are rotated by ``Rz(Ω) Rx(i) Rz(ω)`` with
    ``ω = 0``. Positions are returned in kilometres with shape ``(N, 3)``.

    Args:
        satellites: Orbital-parameter arrays returned by
            :func:`generate_constellation`.
        elapsed_seconds: Time since the supplied mean anomalies, in seconds.

    Returns:
        An ``(N, 3)`` NumPy array of ``[x, y, z]`` positions in kilometres.

    Raises:
        ValueError: If elapsed time or satellite parameters are invalid.
        KeyError: If a required orbital parameter is missing.
    """
    if not np.isfinite(elapsed_seconds):
        raise ValueError("elapsed_seconds must be finite.")

    required_keys = (
        "semi_major_axis_km",
        "inclination_deg",
        "ascending_node_deg",
        "mean_anomaly_rad",
        "mean_motion_rad_s",
        "argument_of_periapsis_deg",
    )
    parameters = {key: np.asarray(satellites[key], dtype=float) for key in required_keys}
    lengths = {values.size for values in parameters.values()}
    if len(lengths) != 1 or any(values.ndim != 1 for values in parameters.values()):
        raise ValueError("All orbital parameter arrays must be one-dimensional and equal in length.")
    if any(not np.all(np.isfinite(values)) for values in parameters.values()):
        raise ValueError("Orbital parameters must contain only finite values.")
    if np.any(parameters["semi_major_axis_km"] <= 0):
        raise ValueError("Semi-major axes must be greater than zero.")

    mean_anomaly = (
        parameters["mean_anomaly_rad"]
        + parameters["mean_motion_rad_s"] * float(elapsed_seconds)
    )
    inclination = np.deg2rad(parameters["inclination_deg"])
    ascending_node = np.deg2rad(parameters["ascending_node_deg"])
    argument_of_periapsis = np.deg2rad(parameters["argument_of_periapsis_deg"])

    # Apply Rz(ω), then Rx(i), then Rz(Ω) to each orbital-plane position.
    periapsis_x = np.cos(mean_anomaly + argument_of_periapsis)
    periapsis_y = np.sin(mean_anomaly + argument_of_periapsis)
    orbital_y = periapsis_y * np.cos(inclination)
    orbital_z = periapsis_y * np.sin(inclination)

    x = parameters["semi_major_axis_km"] * (
        periapsis_x * np.cos(ascending_node) - orbital_y * np.sin(ascending_node)
    )
    y = parameters["semi_major_axis_km"] * (
        periapsis_x * np.sin(ascending_node) + orbital_y * np.cos(ascending_node)
    )
    z = parameters["semi_major_axis_km"] * orbital_z

    return np.column_stack((x, y, z))
