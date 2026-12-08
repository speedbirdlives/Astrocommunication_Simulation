"""Calculate geometric satellite visibility from an Earth-surface observer."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from models.orbit import EARTH_RADIUS_KM


def _observer_frame(
    observer_latitude: float,
    observer_longitude: float,
    observer_altitude: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return observer position and local zenith, east, and north vectors."""
    latitude = float(observer_latitude)
    longitude = float(observer_longitude)
    altitude = float(observer_altitude)
    if not np.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
        raise ValueError("observer_latitude must be finite and between -90 and 90 degrees.")
    if not np.isfinite(longitude):
        raise ValueError("observer_longitude must be finite.")
    if not np.isfinite(altitude) or altitude < 0.0:
        raise ValueError("observer_altitude must be finite and non-negative.")

    latitude_rad = np.deg2rad(latitude)
    longitude_rad = np.deg2rad(longitude)
    cos_latitude = np.cos(latitude_rad)
    sin_latitude = np.sin(latitude_rad)
    cos_longitude = np.cos(longitude_rad)
    sin_longitude = np.sin(longitude_rad)

    zenith = np.array(
        [
            cos_latitude * cos_longitude,
            cos_latitude * sin_longitude,
            sin_latitude,
        ]
    )
    east = np.array([-sin_longitude, cos_longitude, 0.0])
    north = np.array(
        [
            -sin_latitude * cos_longitude,
            -sin_latitude * sin_longitude,
            cos_latitude,
        ]
    )
    observer_position = (EARTH_RADIUS_KM + altitude) * zenith
    return observer_position, zenith, east, north


def calculate_observer_position(
    observer_latitude: float,
    observer_longitude: float,
    observer_altitude: float,
) -> NDArray[np.float64]:
    """Return the observer's ECI position in kilometres.

    Longitude is interpreted relative to the ECI x-axis at the simulation
    reference instant, using the spherical-Earth convention documented by
    :func:`calculate_visibility`.
    """
    observer_position, _, _, _ = _observer_frame(
        observer_latitude,
        observer_longitude,
        observer_altitude,
    )
    return observer_position


def calculate_visibility(
    satellite_positions: NDArray[np.float64],
    observer_latitude: float,
    observer_longitude: float,
    observer_altitude: float,
    minimum_elevation: float = 20.0,
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Calculate geometric visibility and sky coordinates for satellites.

    A spherical Earth is assumed. The observer's longitude is measured from
    the ECI x-axis in the x-y plane at the simulation reference instant; Earth
    rotation between epochs is not applied. The observer and satellites must
    therefore already be expressed in that same ECI orientation and instant.

    Azimuth is measured clockwise from local north, in degrees in ``[0, 360)``.
    Azimuth is ``NaN`` for a satellite exactly at zenith or nadir, where it is
    geometrically undefined. Geometric visibility requires elevation above
    the horizon and at least ``minimum_elevation``; it does not imply optical
    visibility.

    Args:
        satellite_positions: ECI satellite positions in kilometres, shaped
            ``(N, 3)``.
        observer_latitude: Geodetic latitude in degrees, in ``[-90, 90]``.
        observer_longitude: Longitude in degrees, positive eastward from the
            ECI x-axis reference direction.
        observer_altitude: Observer altitude above sea level, in kilometres.
        minimum_elevation: Minimum accepted elevation in degrees, in ``[0, 90]``.

    Returns:
        A tuple containing, in order, visibility booleans, elevation angles
        in degrees, azimuth angles in degrees, and observer-to-satellite
        distances in kilometres. Each array has shape ``(N,)``.

    Raises:
        ValueError: If input dimensions or coordinate ranges are invalid, or
            if a satellite is coincident with the observer.
    """
    positions = np.asarray(satellite_positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("satellite_positions must have shape (N, 3).")
    if not np.all(np.isfinite(positions)):
        raise ValueError("satellite_positions must contain only finite values.")

    elevation_limit = float(minimum_elevation)
    if not np.isfinite(elevation_limit) or not 0.0 <= elevation_limit <= 90.0:
        raise ValueError("minimum_elevation must be finite and between 0 and 90 degrees.")

    observer_position, zenith, east, north = _observer_frame(
        observer_latitude,
        observer_longitude,
        observer_altitude,
    )

    observer_to_satellite = positions - observer_position
    distances = np.linalg.norm(observer_to_satellite, axis=1)
    if np.any(distances == 0.0):
        raise ValueError("A satellite position cannot coincide with the observer.")

    up_component = observer_to_satellite @ zenith
    elevation_sine = np.clip(up_component / distances, -1.0, 1.0)
    elevation_deg = np.rad2deg(np.arcsin(elevation_sine))

    east_component = observer_to_satellite @ east
    north_component = observer_to_satellite @ north
    azimuth_deg = np.mod(
        np.rad2deg(np.arctan2(east_component, north_component)),
        360.0,
    )
    azimuth_deg[(east_component == 0.0) & (north_component == 0.0)] = np.nan

    visible = (elevation_deg > 0.0) & (elevation_deg >= elevation_limit)
    return visible, elevation_deg, azimuth_deg, distances
