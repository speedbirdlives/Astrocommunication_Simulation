# Satellite Visibility Simulator

## 1. Project objective

This project is an independent, simplified Python implementation of orbital
positions, satellite illumination, observer geometry, and apparent brightness
for hypothetical satellite constellations. It provides a Streamlit research
dashboard and Matplotlib visualisations for exploring the assumptions and
outputs of that model.

The constellation is generated from user-supplied orbital parameters. The
application does not use real-time tracking, external satellite records,
TLEs, machine learning, or N-body simulations.

## 2. Scientific background

Satellite visibility depends on orbit geometry, whether the satellite is
sunlit, its position relative to an observer, and how much sunlight it
reflects toward that observer. The brightness component uses the diffuse
Lambertian sphere approximation and effective reflecting area calibrated in
the cited paper.

This project is an educational and exploratory model. It has not been
quantitatively validated against the original paper's predictions and should
not be described as an exact reproduction.

## 3. Mathematical methodology

### Circular satellite orbits

Earth is treated as a sphere with radius \(R_E = 6371\) km. Each generated
orbit is circular, with eccentricity zero and orbital radius

\[
a = R_E + h,
\]

where \(h\) is the user-specified altitude in kilometres. Mean motion is

\[
n = \sqrt{\frac{\mu}{a^3}},
\]

using \(\mu = 398600.4418\ \mathrm{km^3\,s^{-2}}\). Mean anomaly advances as
\(M(t)=M_0+nt\), with time in seconds. Orbital-plane coordinates are
\((a\cos M, a\sin M, 0)\); the implementation rotates these by
\(R_z(\Omega)R_x(i)R_z(\omega)\), with \(\omega=0\).

Orbital nodes are evenly spaced. Satellites in each plane are evenly spaced
in mean anomaly with a small random phase offset per plane. A random seed
makes that initialization reproducible.

### Illumination

The configurable Earth-to-Sun vector is normalized. For satellite position
\(\mathbf r\), the model computes its projection \(d=\mathbf r\cdot\hat{\mathbf
s}\) onto the Sun axis and its perpendicular distance from that axis. A
satellite is in shadow when \(d<0\) and its perpendicular distance is less
than \(R_E\); equality at the cylindrical boundary is treated as sunlit.

### Observer geometry

The observer is placed on the spherical Earth at radius \(R_E+h_{\rm obs}\)
using latitude and longitude. Satellite-to-observer range is calculated in
kilometres. Elevation is the arcsine of the line-of-sight projection onto
local zenith, and azimuth is measured clockwise from local north. Geometric
visibility requires elevation greater than zero and at least the configured
minimum elevation.

### Phase angle and apparent magnitude

The phase angle is calculated at the satellite between the satellite-to-Sun
direction and satellite-to-observer direction. Since the model takes only a
Sun direction, it assumes the Sun is sufficiently distant that the
satellite-to-Sun direction is parallel to the supplied Earth-to-Sun vector.

The Lambertian phase function is

\[
\Phi(\phi)=(\pi-\phi)\cos\phi+\sin\phi,
\]

with \(\phi\) converted to radians for trigonometric operations. Apparent
magnitude is calculated from the paper's expression

\[
m_v=m_{\rm Sun}
-2.5\log_{10}\left(\frac{2}{3\pi^2}\zeta\Phi(\phi)\right)
+5\log_{10}(R),
\]

where \(\zeta=\rho A\) is effective reflecting area and \(R\) is observer
distance. The model accepts range in kilometres and converts it to metres to
match effective area in square metres; equivalently, the code evaluates the
dimensionless flux ratio
\[
\frac{2}{3\pi^2}\frac{\zeta\Phi(\phi)}{R^2}.
\]

Defaults are \(\zeta=0.8\ \mathrm{m^2}\), solar V-band magnitude
\(m_{\rm Sun}=-26.77\), and optional Gaussian brightness scatter with standard
deviation \(0.5\) magnitudes. A phase function of zero returns positive
infinite magnitude.

The simulator counts a satellite as optically detectable only if it is
sunlit, meets the minimum elevation, and has magnitude strictly less than the
selected threshold. The default threshold is 6.5. The paper's 6.5
naked-eye comparison cut is stated in g′-band, whereas this implementation
defaults to V-band; applying it directly is a cross-band approximation.

## 4. Simplifications and assumptions

- Orbits are circular; orbital perturbations, eccentricity, and manoeuvres
  are not modelled.
- A run uses one altitude and one inclination for all orbital planes.
- Nodes are evenly distributed; anomalies are evenly spaced with a seeded
  random phase offset, rather than representing operational satellite
  ephemerides.
- Earth is spherical. Observer altitude is applied radially, and latitude is
  used as a spherical-Earth latitude.
- The Earth shadow is an infinite cylinder. Penumbra, the Sun's angular
  extent, and atmospheric refraction are omitted.
- The observer longitude is interpreted relative to the ECI x-axis at a
  reference instant. The observer's ECI position is held fixed while
  `elapsed_seconds` advances the satellites. Thus, for nonzero elapsed time,
  this is a frozen-observer approximation, not a fully Earth-rotating
  observer/satellite geometry.
- Sun direction is user supplied and constant during a run. There is no date,
  time, seasonal Sun ephemeris, or Earth-orientation correction.
- Brightness uses a fixed diffuse Lambertian effective area. It does not
  model satellite attitude, detailed shape/material BRDF, flares, temporal
  brightness changes, or atmospheric extinction.
- Apparent magnitude is calculated for every satellite as a reflection-model
  estimate, even when it is in Earth's shadow. Such a value is not a physical
  observed brightness while the satellite is unlit. The all-sky plot and
  magnitude histogram therefore filter to sunlit satellites; the simulation
  table retains all model estimates and the `sunlit` flag.
- No telescope field of view, limiting sensitivity, star background, or
  streaking effects are simulated.

These are model limitations, not evidence that the paper's methodology
includes the same simplifications. Results are useful for controlled
illustrations and comparisons within this model, not precision operational
predictions.

## 5. Project architecture

- `models/orbit.py` — synthetic constellation generation and circular-orbit
  propagation.
- `models/illumination.py` — cylindrical Earth-shadow classification.
- `models/visibility.py` — spherical-Earth observer position, azimuth,
  elevation, and range.
- `models/brightness.py` — phase angle and Lambertian apparent magnitude.
- `simulation/simulator.py` — model orchestration, Pandas results, and summary
  counts.
- `visualisation/orbital_plot.py` — 3D orbital distribution.
- `visualisation/sky_plot.py` — all-sky, magnitude histogram, and visibility
  statistics plots.
- `app.py` — Streamlit dashboard and CSV export.
- `tests/` — unit tests for equations, boundaries, integration, and plots.

## 6. Installation

Use Python 3.11. From the project directory in Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib streamlit
```

Astropy is not required by the current implementation.

## 7. Running the simulator

From the project directory:

```powershell
python -m streamlit run app.py
```

The sidebar starts with Bengaluru (latitude 12.9716° N, longitude 77.5946° E,
altitude 0.9 km). Adjust the orbital, observer, Sun-direction, magnitude, and
scatter controls, then select **Run Simulation**. The app preserves the last
successful result until another simulation is submitted. The Satellite data
section includes a CSV download.

The Sun control is an assumed Earth-to-Sun ECI direction vector; it is not
derived from live or calendar-based solar data.

The project Streamlit configuration disables usage-statistics telemetry.
After the Python dependencies are installed, the application and plots run
locally without internet access or external services.

## 8. Validation methodology

Run the unit tests from the project directory:

```powershell
python -m unittest discover -s tests -v
```

Tests check orbital radius and inclination, seeded initialization, motion
over time, shadow classification and its boundary, observer elevation and
azimuth, phase-angle geometry, the Lambertian magnitude equation and unit
scaling, scatter reproducibility, simulator status/count consistency, and
visualisation conventions. The Streamlit application was also exercised with
Streamlit's headless AppTest, including a simulation submission and CSV
content check.

These tests verify implementation behavior and internal mathematical
consistency. They do not constitute quantitative validation against the
published figures, observations, or the authors' simulator.

## 9. Known limitations

The most consequential limitation is the fixed observer position in the ECI
frame: the site does not rotate with Earth as satellites propagate in elapsed
time. A date/time-based Earth orientation and corresponding Sun ephemeris
would be needed for physically time-consistent observer predictions. Until
that is implemented and tested, interpret outputs as simplified snapshots.

Other limitations include the spherical Earth, cylindrical shadow, synthetic
orbit distributions, fixed Sun direction, Lambertian reflectance, absent
atmospheric extinction, and the g′/V threshold approximation described above.
No quantitative benchmark against the paper has been performed; this project
does not claim exact reproduction of its results.

## 10. Research paper

Lawler, S. M., Boley, A. C., & Rein, H. (2022). “Visibility Predictions for
Near-Future Satellite Megaconstellations: Latitudes near 50 Degrees Will
Experience the Worst Light Pollution.” *The Astronomical Journal*, 163, 21.
https://doi.org/10.3847/1538-3881/ac341b

Preprint: https://arxiv.org/abs/2109.04328

The authors' implementation is available at
https://github.com/hannorein/megaconstellations and is cited here for
scientific context; this project implements its simplified model
independently.
