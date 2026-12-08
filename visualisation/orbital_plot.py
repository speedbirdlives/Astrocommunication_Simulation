"""Matplotlib visualisation of the simulated orbital distribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from models.orbit import EARTH_RADIUS_KM

_POSITION_COLUMNS = ("x_km", "y_km", "z_km")


def _require_columns(dataframe: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Raise a clear error if input data lacks required plot columns."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("satellite_data must be a pandas DataFrame.")
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"satellite_data is missing required columns: {missing}")


def plot_orbital_distribution(
    satellite_data: pd.DataFrame,
    sun_direction: np.ndarray | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Plot Earth and satellite ECI positions, coloured by orbital plane.

    Args:
        satellite_data: DataFrame containing ``orbital_plane`` and ``x_km``,
            ``y_km``, ``z_km`` satellite position columns.
        sun_direction: Optional Earth-to-Sun direction vector in ECI
            coordinates. It is normalized before plotting.
        ax: Optional existing three-dimensional Matplotlib axes.

    Returns:
        The Matplotlib figure containing the plot.
    """
    _require_columns(satellite_data, ("orbital_plane", *_POSITION_COLUMNS))
    if ax is not None and getattr(ax, "name", None) != "3d":
        raise ValueError("ax must be a three-dimensional Matplotlib axes.")

    positions = satellite_data.loc[:, _POSITION_COLUMNS].to_numpy(dtype=float)
    if not np.all(np.isfinite(positions)):
        raise ValueError("Satellite positions must contain only finite values.")

    sun_unit = None
    if sun_direction is not None:
        sun_vector = np.asarray(sun_direction, dtype=float)
        if sun_vector.shape != (3,) or not np.all(np.isfinite(sun_vector)):
            raise ValueError("sun_direction must be a finite vector with shape (3,).")
        sun_norm = np.linalg.norm(sun_vector)
        if sun_norm == 0.0:
            raise ValueError("sun_direction must be non-zero.")
        sun_unit = sun_vector / sun_norm

    if ax is None:
        figure = plt.figure(figsize=(8, 7))
        ax = figure.add_subplot(111, projection="3d")
    else:
        figure = ax.figure

    longitude = np.linspace(0.0, 2.0 * np.pi, 48)
    latitude = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 24)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    earth_x = EARTH_RADIUS_KM * np.cos(lat_grid) * np.cos(lon_grid)
    earth_y = EARTH_RADIUS_KM * np.cos(lat_grid) * np.sin(lon_grid)
    earth_z = EARTH_RADIUS_KM * np.sin(lat_grid)
    ax.plot_surface(
        earth_x,
        earth_y,
        earth_z,
        color="steelblue",
        alpha=0.32,
        linewidth=0,
        shade=True,
    )

    planes = np.sort(satellite_data["orbital_plane"].dropna().unique())
    colour_map = plt.get_cmap("tab20" if len(planes) <= 20 else "turbo")
    for plane_index, plane in enumerate(planes):
        plane_positions = satellite_data.loc[
            satellite_data["orbital_plane"] == plane,
            _POSITION_COLUMNS,
        ].to_numpy(dtype=float)
        colour = colour_map(plane_index / max(len(planes) - 1, 1))
        ax.scatter(
            plane_positions[:, 0],
            plane_positions[:, 1],
            plane_positions[:, 2],
            s=16,
            color=colour,
            label=f"Plane {plane}",
            depthshade=True,
        )

    max_satellite_radius = (
        float(np.max(np.linalg.norm(positions, axis=1))) if len(positions) else 0.0
    )
    extent = max(EARTH_RADIUS_KM, max_satellite_radius)
    limit = extent * (1.4 if sun_unit is not None else 1.05)
    if sun_unit is not None:
        arrow_length = extent * 1.25
        ax.quiver(
            0.0,
            0.0,
            0.0,
            sun_unit[0],
            sun_unit[1],
            sun_unit[2],
            length=arrow_length,
            color="darkorange",
            linewidth=2.0,
            arrow_length_ratio=0.12,
        )
        ax.text(
            *(sun_unit * arrow_length * 1.05),
            "Sun",
            color="darkorange",
        )

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("ECI X (km)")
    ax.set_ylabel("ECI Y (km)")
    ax.set_zlabel("ECI Z (km)")
    ax.set_title("Satellite Orbital Distribution")
    if 0 < len(planes) <= 12:
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    figure.tight_layout()
    return figure
