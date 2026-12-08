"""Streamlit dashboard for the simplified satellite visibility simulator."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from simulation.simulator import run_simulation
from visualisation.orbital_plot import plot_orbital_distribution
from visualisation.sky_plot import (
    plot_all_sky,
    plot_magnitude_histogram,
    plot_visibility_statistics,
)


st.set_page_config(
    page_title="Satellite Visibility Simulator",
    page_icon="🛰️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: #f4f7fb;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dfe6ef;
        border-radius: 0.6rem;
        padding: 0.9rem 1rem;
    }
    [data-testid="stMetricValue"] {
        color: #17365d;
    }
    h1, h2, h3 {
        color: #17365d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Satellite Visibility Simulator")
st.caption(
    "A simplified, reproducible model of satellite illumination, sky position, "
    "and apparent brightness."
)
st.info(
    "Scientific assumptions: circular orbits, spherical Earth, cylindrical "
    "Earth shadow, fixed reference-frame Sun direction, and diffuse Lambertian "
    "brightness. No live satellite data or external services are used."
)

with st.sidebar:
    st.title("Simulation Parameters")
    st.caption("Configure the constellation, observing site, and illumination.")
    with st.form("simulation_parameters"):
        number_of_planes = st.number_input(
            "Number of orbital planes",
            min_value=1,
            max_value=64,
            value=6,
            step=1,
        )
        satellites_per_plane = st.number_input(
            "Satellites per orbital plane",
            min_value=1,
            max_value=1000,
            value=24,
            step=1,
        )
        altitude_km = st.number_input(
            "Orbital altitude (km)",
            min_value=150.0,
            max_value=2000.0,
            value=550.0,
            step=10.0,
        )
        inclination_deg = st.number_input(
            "Orbital inclination (deg)",
            min_value=0.0,
            max_value=180.0,
            value=53.0,
            step=1.0,
        )
        elapsed_seconds = st.number_input(
            "Elapsed simulation time (s)",
            min_value=0.0,
            max_value=86400.0,
            value=0.0,
            step=60.0,
        )

        st.markdown("#### Observer location")
        observer_latitude = st.number_input(
            "Latitude (deg)",
            min_value=-90.0,
            max_value=90.0,
            value=12.9716,
            step=0.1,
            format="%.4f",
        )
        observer_longitude = st.number_input(
            "Longitude (deg)",
            min_value=-180.0,
            max_value=180.0,
            value=77.5946,
            step=0.1,
            format="%.4f",
        )
        observer_altitude = st.number_input(
            "Altitude above sea level (km)",
            min_value=0.0,
            max_value=10.0,
            value=0.9,
            step=0.1,
            format="%.2f",
        )
        minimum_elevation = st.slider(
            "Minimum elevation (deg)",
            min_value=0.0,
            max_value=90.0,
            value=20.0,
            step=1.0,
        )
        magnitude_threshold = st.slider(
            "Maximum apparent magnitude",
            min_value=-5.0,
            max_value=15.0,
            value=6.5,
            step=0.1,
        )

        st.markdown("#### Simplified Sun direction")
        st.caption(
            "Set an assumed ECI direction from Earth toward the Sun. "
            "The model normalizes this vector."
        )
        sun_x = st.number_input(
            "Sun direction X",
            min_value=-1.0,
            max_value=1.0,
            value=1.0,
            step=0.1,
        )
        sun_y = st.number_input(
            "Sun direction Y",
            min_value=-1.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
        )
        sun_z = st.number_input(
            "Sun direction Z",
            min_value=-1.0,
            max_value=1.0,
            value=0.0,
            step=0.1,
        )
        brightness_scatter = st.checkbox(
            "Include brightness scatter (σ = 0.5 mag)",
            value=False,
        )
        run_clicked = st.form_submit_button(
            "Run Simulation",
            type="primary",
            width="stretch",
        )

current_parameters = {
    "number_of_planes": int(number_of_planes),
    "satellites_per_plane": int(satellites_per_plane),
    "altitude_km": float(altitude_km),
    "inclination_deg": float(inclination_deg),
    "elapsed_seconds": float(elapsed_seconds),
    "observer_latitude": float(observer_latitude),
    "observer_longitude": float(observer_longitude),
    "observer_altitude": float(observer_altitude),
    "minimum_elevation": float(minimum_elevation),
    "magnitude_threshold": float(magnitude_threshold),
    "sun_direction": [float(sun_x), float(sun_y), float(sun_z)],
    "brightness_scatter": bool(brightness_scatter),
}

if run_clicked:
    st.session_state.pop("simulation_result", None)
    st.session_state.pop("simulation_error", None)
    try:
        with st.spinner("Propagating satellites and calculating visibility..."):
            dataframe, summary = run_simulation(
                number_of_planes=current_parameters["number_of_planes"],
                satellites_per_plane=current_parameters["satellites_per_plane"],
                altitude_km=current_parameters["altitude_km"],
                inclination_deg=current_parameters["inclination_deg"],
                elapsed_seconds=current_parameters["elapsed_seconds"],
                observer_latitude=current_parameters["observer_latitude"],
                observer_longitude=current_parameters["observer_longitude"],
                observer_altitude=current_parameters["observer_altitude"],
                minimum_elevation=current_parameters["minimum_elevation"],
                sun_direction=np.asarray(current_parameters["sun_direction"]),
                magnitude_threshold=current_parameters["magnitude_threshold"],
                brightness_scatter=current_parameters["brightness_scatter"],
            )
        st.session_state["simulation_result"] = {
            "dataframe": dataframe,
            "summary": summary,
            "parameters": current_parameters,
            "csv": dataframe.to_csv(index=False).encode("utf-8"),
        }
    except (TypeError, ValueError) as error:
        st.session_state["simulation_error"] = str(error)

if "simulation_error" in st.session_state:
    st.error(f"Simulation could not be completed: {st.session_state['simulation_error']}")

result = st.session_state.get("simulation_result")
if result is None:
    st.subheader("Simulation overview")
    st.info("Choose parameters in the sidebar and select **Run Simulation** to begin.")
else:
    dataframe = result["dataframe"]
    summary = result["summary"]
    parameters = result["parameters"]

    st.caption(
        "Showing the most recently run simulation. Submit the sidebar form to "
        "recalculate with different parameters."
    )
    st.caption(
        f"Observer: {parameters['observer_latitude']:.4f}°, "
        f"{parameters['observer_longitude']:.4f}°; "
        f"altitude {parameters['observer_altitude']:.2f} km."
    )

    st.header("1 · Simulation overview")
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Total satellites",
        f"{summary['total_satellite_count']:,}",
    )
    metric_columns[1].metric(
        "Sunlit satellites",
        f"{summary['sunlit_satellite_count']:,}",
    )
    metric_columns[2].metric(
        "Geometrically visible",
        f"{summary['above_elevation_threshold_count']:,}",
    )
    metric_columns[3].metric(
        "Optically detectable",
        f"{summary['optically_detectable_count']:,}",
    )
    statistics_figure = plot_visibility_statistics(summary)
    st.pyplot(statistics_figure, width="stretch")
    plt.close(statistics_figure)

    st.header("2 · Orbital visualisation")
    orbital_figure = plot_orbital_distribution(
        dataframe,
        sun_direction=np.asarray(parameters["sun_direction"]),
    )
    st.pyplot(orbital_figure, width="stretch")
    plt.close(orbital_figure)

    st.header("3 · Observer sky map")
    st.caption(
        "Azimuth is measured clockwise from north; radial distance is zenith "
        "distance. Below-horizon and unlit satellites are omitted."
    )
    sky_figure = plot_all_sky(dataframe)
    st.pyplot(sky_figure, width="stretch")
    plt.close(sky_figure)

    st.header("4 · Brightness distribution")
    histogram_figure = plot_magnitude_histogram(
        dataframe,
        minimum_elevation=parameters["minimum_elevation"],
    )
    st.pyplot(histogram_figure, width="stretch")
    plt.close(histogram_figure)

    st.header("5 · Satellite data")
    st.download_button(
        "Download results as CSV",
        data=result["csv"],
        file_name="satellite_visibility.csv",
        mime="text/csv",
        width="stretch",
    )
    st.dataframe(
        dataframe,
        hide_index=True,
        width="stretch",
        height=440,
    )
