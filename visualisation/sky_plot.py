"""Matplotlib sky-position, magnitude, and visibility-statistics plots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure


def _require_columns(dataframe: pd.DataFrame, columns: tuple[str, ...]) -> None:
    """Raise a clear error if input data lacks required plot columns."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("satellite_data must be a pandas DataFrame.")
    missing = [column for column in columns if column not in dataframe.columns]
    if missing:
        raise ValueError(f"satellite_data is missing required columns: {missing}")


def plot_all_sky(
    satellite_data: pd.DataFrame,
    ax: Axes | None = None,
) -> Figure:
    """Plot above-horizon satellites on an astronomical all-sky polar chart.

    Azimuth is clockwise from north. Radius is zenith distance, so zenith is
    at the centre and the horizon is at the outer edge. Below-horizon,
    unlit satellites and non-finite apparent magnitudes are omitted.

    Args:
        satellite_data: DataFrame containing ``azimuth_deg``, ``elevation_deg``,
            ``apparent_magnitude``, and ``sunlit``.
        ax: Optional existing polar Matplotlib axes.

    Returns:
        The Matplotlib figure containing the polar plot and colour bar.
    """
    required = ("azimuth_deg", "elevation_deg", "apparent_magnitude", "sunlit")
    _require_columns(satellite_data, required)
    if ax is not None and getattr(ax, "name", None) != "polar":
        raise ValueError("ax must be a polar Matplotlib axes.")

    if ax is None:
        figure, ax = plt.subplots(figsize=(8, 7), subplot_kw={"projection": "polar"})
    else:
        figure = ax.figure

    azimuth = satellite_data["azimuth_deg"].to_numpy(dtype=float)
    elevation = satellite_data["elevation_deg"].to_numpy(dtype=float)
    magnitude = satellite_data["apparent_magnitude"].to_numpy(dtype=float)
    sunlit = satellite_data["sunlit"].to_numpy(dtype=bool)
    zenith_distance = 90.0 - elevation
    at_zenith = np.isclose(zenith_distance, 0.0, atol=1e-10)
    valid_azimuth = np.isfinite(azimuth) | at_zenith
    included = (
        np.isfinite(elevation)
        & (elevation >= 0.0)
        & np.isfinite(magnitude)
        & valid_azimuth
        & sunlit
    )

    plot_azimuth = np.where(np.isfinite(azimuth[included]), azimuth[included], 0.0)
    plot_zenith_distance = zenith_distance[included]
    plot_magnitude = magnitude[included]
    if plot_magnitude.size:
        minimum = float(np.min(plot_magnitude))
        maximum = float(np.max(plot_magnitude))
        if minimum == maximum:
            minimum -= 0.5
            maximum += 0.5
        colour_norm = Normalize(vmin=minimum, vmax=maximum)
    else:
        colour_norm = Normalize(vmin=0.0, vmax=1.0)

    points = ax.scatter(
        np.deg2rad(plot_azimuth),
        plot_zenith_distance,
        c=plot_magnitude,
        cmap="viridis_r",
        norm=colour_norm,
        s=28,
        edgecolors="none",
    )
    colour_bar = figure.colorbar(points, ax=ax, pad=0.12)
    colour_bar.set_label("Apparent magnitude (mag)")

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.deg2rad(np.arange(0.0, 360.0, 45.0)))
    ax.set_xticklabels(("N", "NE", "E", "SE", "S", "SW", "W", "NW"))
    ax.set_rlim(0.0, 90.0)
    ax.set_rticks((0.0, 30.0, 60.0, 90.0))
    ax.set_yticklabels(("0°", "30°", "60°", "90°"))
    ax.set_rlabel_position(225.0)
    ax.set_ylabel("Zenith distance (deg)", labelpad=30)
    ax.set_title("Satellite Positions Above the Horizon", pad=20)
    figure.tight_layout()
    return figure


def plot_magnitude_histogram(
    satellite_data: pd.DataFrame,
    bins: int | Sequence[float] = 20,
    minimum_elevation: float = 0.0,
    ax: Axes | None = None,
) -> Figure:
    """Plot apparent magnitudes for geometrically above-horizon satellites.

    Only sunlit satellites above the horizon are included. By default,
    geometric visibility means elevation strictly above zero degrees; callers
    may set a higher elevation cut to match their observing conditions. The
    optical-detection magnitude cut is not applied, so the histogram shows
    the brightness distribution before that final filter.

    Args:
        satellite_data: DataFrame containing ``elevation_deg``,
            ``apparent_magnitude``, and ``sunlit``.
        bins: Matplotlib histogram bin count or bin edges.
        minimum_elevation: Optional minimum elevation in degrees, in ``[0, 90]``.
        ax: Optional existing Matplotlib axes.

    Returns:
        The Matplotlib figure containing the histogram.
    """
    _require_columns(satellite_data, ("elevation_deg", "apparent_magnitude", "sunlit"))
    elevation_limit = float(minimum_elevation)
    if not np.isfinite(elevation_limit) or not 0.0 <= elevation_limit <= 90.0:
        raise ValueError("minimum_elevation must be finite and between 0 and 90 degrees.")

    if ax is None:
        figure, ax = plt.subplots(figsize=(8, 5))
    else:
        figure = ax.figure

    elevation = satellite_data["elevation_deg"].to_numpy(dtype=float)
    magnitude = satellite_data["apparent_magnitude"].to_numpy(dtype=float)
    sunlit = satellite_data["sunlit"].to_numpy(dtype=bool)
    included = (
        np.isfinite(elevation)
        & (elevation > 0.0)
        & (elevation >= elevation_limit)
        & np.isfinite(magnitude)
        & sunlit
    )
    visible_magnitudes = magnitude[included]
    if visible_magnitudes.size:
        ax.hist(
            visible_magnitudes,
            bins=bins,
            color="steelblue",
            edgecolor="white",
            linewidth=0.8,
        )
    else:
        ax.text(
            0.5,
            0.5,
            "No geometrically visible satellites",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xlabel("Apparent magnitude (mag)")
    ax.set_ylabel("Satellite count")
    ax.set_title("Magnitudes of Sunlit, Geometrically Visible Satellites")
    ax.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return figure


def plot_visibility_statistics(
    summary: Mapping[str, int],
    ax: Axes | None = None,
) -> Figure:
    """Compare total, sunlit, geometric, and optically detectable counts.

    Args:
        summary: Summary dictionary returned by ``simulation.simulator``.
        ax: Optional existing Matplotlib axes.

    Returns:
        The Matplotlib figure containing the comparison bar chart.
    """
    keys = (
        "total_satellite_count",
        "sunlit_satellite_count",
        "above_elevation_threshold_count",
        "optically_detectable_count",
    )
    missing = [key for key in keys if key not in summary]
    if missing:
        raise ValueError(f"summary is missing required counts: {missing}")
    counts = np.asarray([summary[key] for key in keys], dtype=float)
    if not np.all(np.isfinite(counts)) or np.any(counts < 0.0):
        raise ValueError("summary counts must be finite and non-negative.")

    if ax is None:
        figure, ax = plt.subplots(figsize=(8, 5))
    else:
        figure = ax.figure

    labels = ("Total", "Sunlit", "Above elevation", "Optically detectable")
    bars = ax.bar(
        labels,
        counts,
        color=("slategray", "goldenrod", "steelblue", "seagreen"),
    )
    for bar, count in zip(bars, counts):
        ax.annotate(
            f"{int(count)}",
            (bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    ax.set_ylabel("Satellite count")
    ax.set_title("Visibility Statistics")
    ax.set_ylim(0.0, max(float(np.max(counts)) * 1.12, 1.0))
    ax.tick_params(axis="x", labelrotation=15)
    ax.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return figure
