"""Determine satellite illumination using a cylindrical Earth-shadow model."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from models.orbit import EARTH_RADIUS_KM


def calculate_illumination(
    satellite_positions: NDArray[np.float64],
    sun_direction: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Return whether each satellite is illuminated by the Sun.

    The Sun direction is normalized before use. Earth is approximated as an
    infinite cylinder aligned with the Earth-to-Sun direction: a satellite is
    shadowed only when it is on the anti-sunward side of Earth and its
    perpendicular distance to that axis is less than Earth's radius. This
    neglects the Sun's finite angular size and atmospheric refraction.

    Args:
        satellite_positions: Earth-centred satellite positions in kilometres,
            shaped ``(N, 3)``.
        sun_direction: Non-zero vector pointing from Earth toward the Sun,
            shaped ``(3,)``; it need not already be normalized.

    Returns:
        A Boolean array of shape ``(N,)``; ``True`` means sunlit.

    Raises:
        ValueError: If either input has an invalid shape, contains non-finite
            values, or the Sun direction has zero length.
    """
    positions = np.asarray(satellite_positions, dtype=float)
    sun_vector = np.asarray(sun_direction, dtype=float)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("satellite_positions must have shape (N, 3).")
    if sun_vector.shape != (3,):
        raise ValueError("sun_direction must have shape (3,).")
    if not np.all(np.isfinite(positions)):
        raise ValueError("satellite_positions must contain only finite values.")
    if not np.all(np.isfinite(sun_vector)):
        raise ValueError("sun_direction must contain only finite values.")

    sun_magnitude = np.linalg.norm(sun_vector)
    if sun_magnitude == 0:
        raise ValueError("sun_direction must be non-zero.")
    unit_sun_direction = sun_vector / sun_magnitude

    projection = positions @ unit_sun_direction
    radius_squared = np.einsum("ij,ij->i", positions, positions)
    perpendicular_squared = np.maximum(radius_squared - projection**2, 0.0)
    perpendicular_distance = np.sqrt(perpendicular_squared)

    in_earth_shadow = (projection < 0.0) & (perpendicular_distance < EARTH_RADIUS_KM)
    return ~in_earth_shadow
