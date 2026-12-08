"""Estimate satellite apparent magnitudes with a diffuse Lambertian model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

SOLAR_V_MAGNITUDE = -26.77
DEFAULT_EFFECTIVE_AREA_M2 = 0.8
DEFAULT_SCATTER_SIGMA_MAG = 0.5
KM_TO_M = 1000.0


def calculate_phase_angle(
    satellite_positions: NDArray[np.float64],
    sun_direction: NDArray[np.float64],
    observer_positions: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Calculate the Sun-satellite-observer phase angle in degrees.

    ``sun_direction`` points from Earth toward the Sun. Because only a Sun
    direction is supplied, the Sun is treated as being at effectively infinite
    distance, so the satellite-to-Sun direction is taken to be parallel to it.
    The phase angle is the angle at the satellite between that direction and
    the vector from the satellite to the observer.

    Args:
        satellite_positions: Satellite positions in kilometres, shaped
            ``(N, 3)``.
        sun_direction: Non-zero Sun direction in the same Cartesian frame,
            shaped ``(3,)``.
        observer_positions: Observer positions in kilometres, shaped ``(3,)``
            for one observer or ``(N, 3)`` for one per satellite.

    Returns:
        Phase angles in degrees, in ``[0, 180]``, shaped ``(N,)``.

    Raises:
        ValueError: If dimensions are inconsistent, inputs are non-finite, or
            the Sun direction or satellite-to-observer vector has zero length.
    """
    satellites = np.asarray(satellite_positions, dtype=float)
    sun_vector = np.asarray(sun_direction, dtype=float)
    observers = np.asarray(observer_positions, dtype=float)

    if satellites.ndim != 2 or satellites.shape[1] != 3:
        raise ValueError("satellite_positions must have shape (N, 3).")
    if sun_vector.shape != (3,):
        raise ValueError("sun_direction must have shape (3,).")
    if observers.shape == (3,):
        observers = np.broadcast_to(observers, satellites.shape)
    elif observers.shape != satellites.shape:
        raise ValueError("observer_positions must have shape (3,) or (N, 3).")
    if not np.all(np.isfinite(satellites)):
        raise ValueError("satellite_positions must contain only finite values.")
    if not np.all(np.isfinite(sun_vector)):
        raise ValueError("sun_direction must contain only finite values.")
    if not np.all(np.isfinite(observers)):
        raise ValueError("observer_positions must contain only finite values.")

    sun_norm = np.linalg.norm(sun_vector)
    if sun_norm == 0.0:
        raise ValueError("sun_direction must be non-zero.")
    unit_sun_direction = sun_vector / sun_norm

    satellite_to_observer = observers - satellites
    observer_distance = np.linalg.norm(satellite_to_observer, axis=1)
    if np.any(observer_distance == 0.0):
        raise ValueError("A satellite position cannot coincide with its observer.")
    unit_satellite_to_observer = satellite_to_observer / observer_distance[:, None]

    phase_cosine = unit_satellite_to_observer @ unit_sun_direction
    return np.rad2deg(np.arccos(np.clip(phase_cosine, -1.0, 1.0)))


def calculate_apparent_magnitude(
    phase_angle: NDArray[np.float64] | float,
    distance_km: NDArray[np.float64] | float,
    effective_area: NDArray[np.float64] | float = DEFAULT_EFFECTIVE_AREA_M2,
    scatter: bool = False,
    random_seed: int | None = 42,
    solar_magnitude: float = SOLAR_V_MAGNITUDE,
    scatter_sigma: float = DEFAULT_SCATTER_SIGMA_MAG,
) -> NDArray[np.float64]:
    """Calculate apparent visual magnitude using the paper's Lambertian model.

    The phase function is ``(π - φ) cos(φ) + sin(φ)``. The paper's distance
    term uses the same length units as the square root of the effective area:
    effective area is in square metres, so the input distance in kilometres is
    converted to metres. In dimensionless flux-ratio form, the paper's
    expression is

    ``m = m_sun - 2.5 log10((2 / (3 π²)) ζ phase_function / R²)``.

    The effective area ``ζ = ρA`` combines Bond albedo and cross-sectional
    area; it is not the satellite's geometric area alone. A zero phase-function
    value (no reflected light in this idealized model) returns positive
    infinity. Optional Gaussian scatter is added in magnitudes.

    Args:
        phase_angle: Sun-satellite-observer phase angle in degrees, in
            ``[0, 180]``.
        distance_km: Observer-to-satellite distance in kilometres, positive.
        effective_area: Effective reflecting area in square metres; defaults
            to the paper's calibrated ``0.8 m²``.
        scatter: Whether to add Gaussian magnitude scatter.
        random_seed: Seed for reproducible scatter; defaults to ``42``.
        solar_magnitude: Apparent visual magnitude of the Sun; defaults to
            the paper's V-band value of ``-26.77``.
        scatter_sigma: Gaussian scatter standard deviation in magnitudes;
            defaults to the paper's ``0.5``.

    Returns:
        Apparent magnitudes as a NumPy array with the broadcast input shape.

    Raises:
        TypeError: If ``scatter`` is not Boolean or ``random_seed`` is invalid.
        ValueError: If angles, distances, effective areas, or magnitudes are
            outside their valid domains.
    """
    if not isinstance(scatter, (bool, np.bool_)):
        raise TypeError("scatter must be a Boolean.")
    if random_seed is not None and (
        isinstance(random_seed, (bool, np.bool_))
        or not isinstance(random_seed, (int, np.integer))
    ):
        raise TypeError("random_seed must be an integer or None.")

    phase_degrees, distances_km, areas_m2 = np.broadcast_arrays(
        np.asarray(phase_angle, dtype=float),
        np.asarray(distance_km, dtype=float),
        np.asarray(effective_area, dtype=float),
    )
    solar_mag = float(solar_magnitude)
    sigma_mag = float(scatter_sigma)

    if not np.all(np.isfinite(phase_degrees)) or np.any(
        (phase_degrees < 0.0) | (phase_degrees > 180.0)
    ):
        raise ValueError("phase_angle must be finite and between 0 and 180 degrees.")
    if not np.all(np.isfinite(distances_km)) or np.any(distances_km <= 0.0):
        raise ValueError("distance_km must contain finite, positive values.")
    if not np.all(np.isfinite(areas_m2)) or np.any(areas_m2 < 0.0):
        raise ValueError("effective_area must contain finite, non-negative values.")
    if not np.isfinite(solar_mag):
        raise ValueError("solar_magnitude must be finite.")
    if not np.isfinite(sigma_mag) or sigma_mag < 0.0:
        raise ValueError("scatter_sigma must be finite and non-negative.")

    phase_radians = np.deg2rad(phase_degrees)
    phase_function = (
        (np.pi - phase_radians) * np.cos(phase_radians)
        + np.sin(phase_radians)
    )
    phase_function = np.maximum(phase_function, 0.0)
    phase_function = np.where(phase_degrees == 180.0, 0.0, phase_function)

    distance_m = distances_km * KM_TO_M
    reflected_flux_ratio = (
        (2.0 / (3.0 * np.pi**2))
        * areas_m2
        * phase_function
        / distance_m**2
    )
    with np.errstate(divide="ignore"):
        magnitude = solar_mag - 2.5 * np.log10(reflected_flux_ratio)

    if scatter:
        rng = np.random.default_rng(random_seed)
        magnitude = magnitude + rng.normal(0.0, sigma_mag, size=magnitude.shape)
    return magnitude
