# Changelog

## 2.9.1 (2026-12-27)

### Changed
- Graphical abstract: tolerance range over damping, turbulence and wind direction (2.4–9.1 m/s), read from the stored results.

## 2.9.0 (2026-12-26)

### Added
- `s5e_direction.py`: tolerance speed at mating versus the mean wind direction relative to the payload axis (time domain, with and without the static yaw; spectral sweep); spectral closed-loop limit with a first-order actuator lag and a pure delay acting together, with a stability check of the loop (Padé approximation of the delay); heading-induced yaw for first- and second-order heading spectra.
- `spectral(..., lag=..., delay=...)`: closed-loop receptance with actuator lag and delay.
- Vortex shedding for Strouhal numbers 0.2 and 0.3 (`s5c_operability.py`).
- Tests of these additions against the stored results.

### Changed
- Fig. 8(f): shorter axis label; graphical abstract: tolerance range for 0.2–1 % structural damping.

## 2.8.0 (2026-12-25)

### Added
- Vortex shedding as a narrow-band yaw moment at the shedding frequency (`spectral(..., shedding=...)`) and its effect on the tolerance speed (`s5c_operability.py`).
- Convective gust admittance of a slender body (`admittance="convective"`) next to the attached-flow (Liepmann) admittance; negative aerodynamic damping of the box as a sensitivity case.
- Slow heading variations down to light wind (0.5 m/s) and for a heading standard deviation of 0.04 deg in the time domain.
- Closed-loop exceedance probability of the tolerance in 20-min windows (time domain, same conditions as the open loop) and the contributions of the proportional and derivative terms (`s6b_tuggers.py`).
- Tests of these additions against the stored results.

### Changed
- Fig. 6 without the 30-deg validity shading at L = 100 m (the fleet-angle limit is not reached there) and narrower; Fig. 7 legend shows the marker of each damping ratio; Fig. 8(e) with confidence intervals and Fig. 8(f) against the heading spectral density at the yaw frequency.
- README: table of scripts and run times.

## 2.7.0 (2026-12-25)

### Fixed
- Gust-gradient moment of the strip-theory aerodynamic damping: with frozen turbulence a lateral gust reaches the upwind end first, so the moment is -c_a (psi' + theta_w'); the sign of the theta_w' term was reversed. The spectral results are unchanged (the term is in quadrature with the main forcing); the time-domain results of the sharp-edged box change within their confidence intervals.
- Geometric bias of a single-rope reeving: the equilibrium of the closed-form moment uses tan instead of sin (5.283 deg, as the 3D solution).
- Bound on the elastic torsion of the ropes: the twist cannot be redistributed between the falls over the sheaves; it is relieved only through the fast line.

### Added
- `s5d_swell.py`: decomposition of the swell-induced yaw response into the transverse sway (linear) and its interaction with the longitudinal pendulum (second order), swell-period sweep, pendulum damping per direction, wind direction relative to the vessel.
- Slow heading variations of the vessel (`heading_spectrum`, `heading_series`): yaw response, spectral and time-domain tolerance speeds, closed-loop rejection (`s5c_operability.py`); attached-flow gust admittance as a sensitivity case; reduced frequency at the tolerance speeds.
- Simulation options: wind direction relative to the vessel, boom-tip motion along or across the wind only, pendulum damping per direction (also in the coupled vessel-pendulum solution), JONSWAP peak factor, heading variations, state history.
- Narrow-banded swell for the parametric excitation (`s5b_checks.py`); damping of the transverse sway only in the swell case (`s6b_tuggers.py`).
- Tests of the gust-gradient sign against strip theory, of the heading synthesis and of the direction-dependent pendulum damping.

### Changed
- Swell peak period of the vessel variants rounded to 0.1 s, as listed in the paper (`s4b_vessel_sensitivity.py`).
- Figures: scenario labels PF/SB, font sizes of at least 7 pt, Fig. 8 with the swell-period and heading panels; graphical abstract redesigned for its display size, with the tolerance speeds read from the results.

## 2.6.0 (2026-11-28)

### Fixed
- Critical actuator lag (`s6b_tuggers.tau_crit`): the loop is now scanned over the lag, so finite instability windows are found (previously a loop stable at very large lag was taken as stable for all lags); the upper end of the window is reported.

### Added
- Integral action of the tugger controller (seventh state of the time-domain model, `ki`), closed-loop tolerance speed for misaligned winds with PD and PID control, and the lag and delay margins with integral action.
- Passive radial constant-tension tugger lines: divergence speed along the lift and tolerance speed at mating.
- Swell near the coupled roll-pendulum mode with a damped pendulum (pendulum damping ratios 0.1 and 0.2), with the damping force.
- Probability of exceeding the tolerance on a 0.5 m/s wind grid with confidence ranges, for structural damping ratios 0.002-0.05 and turbulence intensities 0.06-0.12; fraction of time within the tolerance; time-domain check of the connection case k_c/k_psi = 1.
- Panel extrapolation of the spheroid added masses (`s2_aero_bem.extrapolate_spheroid`).
- Standard deviation of the relative sway velocity in the time-domain statistics; parameter override in `simulate`.

### Changed
- Figures 5, 7 and 9 and the graphical abstract revised (labels, legend positions and sizes, lag curves).

## 2.5.0 (2026-11-27)

### Added
- Yaw stiffness of the connection between hook block and payload (`s3b_connection.py`): series reduction of the divergence speed, gravitational stiffness of twin-hook slings, two-mass block-payload model (eigenvalue threshold, modes, spectral response) and the tolerance speed versus the connection stiffness and the aerodynamic slope.
- Operability at mating (`s5c_operability.py`): probability that the largest yaw in 20-min windows exceeds tolerances of 0.5, 1 and 2 deg (time domain); Froya spectral shape; sensitivity to the aerodynamic damping of the box; reduced frequency of the yaw mode.
- Sensitivity of the coupled roll-pendulum modes and of the swell case to the vessel model (`s4b_vessel_sensitivity.py`): roll radius of gyration, centre of gravity, roll and pendulum damping, crane position.
- Two physical tugger lines with one-sided tension and moving anchors in the time-domain model, common-mode sway feedback, and critical actuator lag and delay margin versus the controller gains (`s6b_tuggers.py`).
- Three-dimensional check of the single-rope and two-rope reevings with leaning falls (`s1_suspension.py`).
- Tests for these additions.

### Changed
- Figures renumbered (new Fig. 5: connection stiffness); Fig. 6 marks the range beyond the validity of the geometric model; Fig. 7 adds the exceedance probability; Fig. 9 adds the lag and delay margins; graphical abstract shows the effect of a sling connection.
- Vessel model accepts sensitivity variants (`s4_vessel.apply_variant`).

## 2.4.1 (2026-11-22)

### Fixed
- Six-degree-of-freedom comparison (`s7_verify_6dof.py`) adapted to the parameter vector of version 2.2.0; the stored comparison is reproduced exactly.
- Wind-sea vessel study extended to beam seas (90 deg).
- Greenwell's fit in Fig. 3(b) drawn for the aspect ratio of the data (2.5:1).
- Sources of the input parameters documented in `common.py`.

## 2.4.0 (2026-11-21)

### Added
- Geometric yaw bias of the reeving: single continuous rope on parallel axles (5.3 deg) versus mirror-symmetric reeving with two ropes (none).
- Secant slopes of the wind-tunnel data near the steepest slope; critical speeds of the box over the fits and the secant slopes.
- Swell at the periods of the coupled roll-pendulum and pendulum-pitch modes (all paths and horizontal path); paired differences with and without vessel motion; check of the wind synthesis.

### Changed
- Rope torque scaled with the vertical boom-tip acceleration in the time-domain model.
- Figures 1(b), 2-4, 6-9 and graphical abstract revised.

## 2.3.0 (2026-11-21)

### Added
- Uncorrected data of the 20 ft container including negative yaw angles (NASA TM-X-62169, Table II-1) and an uncertainty envelope of the measured box moment: four choices of the data, fit orders 4-7.
- Bifurcation of the box moment for an oblique wind (transcritical, with a fold slightly below the critical speed).

### Changed
- Time-domain runs: burn-in of at least three and records of at least ten correlation times of the yaw response, and wind synthesised with a frequency spacing that resolves the yaw resonance (low-damping cases).
- Two-way coupled boom-tip motion evaluated directly at the synthesis frequencies, with the pendulum damping of each case; mass matrix of the vessel without the load taken about its own centre of gravity.
- Pendulum angle from the sway relative to the boom tip; interpolated wind-speed limits of the expected largest yaw.
- Figures 1-8 and graphical abstract revised.

## 2.2.0 (2026-11-20)

### Added
- Measured static yawing moments of rectangular boxes (NASA TM-X-62169: cargo containers and smooth-sided boxes, aspect ratios 1, 2.5 and 5), digitised in `wind_tunnel_data.py`.
- Sharp-edged-box moment model fitted to the 2.5:1 box data (sine series, orders 4-7); it replaces the Greenwell fit in all analyses. A wind along the axis is stabilising; the steepest destabilising slope is about 18 deg off the axis.
- Critical speed for the most destabilising wind direction; primary equilibrium followed exactly with the yaw as parameter.
- Two-way coupling of the crane vessel with the pendulum of the suspended load: coupled RAOs, coupled natural periods, comparison with the one-way model. The time-domain simulations use the coupled boom-tip motion.

### Changed
- Vessel BEM on a finer frequency grid (0.005 rad/s).
- Time factor of the BEM RAOs taken into account in the synthesis of the vessel motion.
- Figures 3-7 revised.

## 2.1.0 (2026-11-20)

Revision after an independent review of the paper.

### Added
- Gust-gradient moment: the aerodynamic damping acts on the rotation rate relative to the wind direction (strip theory, frozen turbulence) in the spectral and time-domain models.
- Pendulum damping (baseline 2 % of critical) and a linear aerodynamic side force on the payload; sensitivity to the pendulum damping.
- Lift-off curves of the turbulent response (height-dependent turbulence length scale).
- Expected largest yaw in a 20-min window (narrow-band peak factor).
- Worst wind direction of the bluff-body fit (fold of the primary equilibrium) and zero crossings of the aerodynamic stiffness.
- Principal parametric resonance (Floquet) and time-domain swell test at twice the yaw frequency.
- First-order actuator lag of the tugger loop.
- Finer frequency grid of the vessel BEM computation.

### Changed
- Figures 3(b), 4(b), 5(b), 6 and 7(c) revised.

## 2.0.0 (2026-11-06)

Code for the revised paper. The analysis was rewritten around a reduced yaw model and closed-form results; the earlier six-degree-of-freedom plant is kept for verification.

### Added
- Exact restoring moment of a multi-fall suspension for arbitrary fall arrangement and tension distribution, with an independent three-dimensional equilibrium check and sheave friction (`s1_suspension.py`).
- Boundary-element added masses in an unbounded fluid for the actual payload shape, with verification against Lamb's exact values (`s2_aero_bem.py`).
- Sharp-edged-box yaw-moment model based on wind-tunnel data, and a suspension-axis offset term (`aero_models.py`).
- Equilibrium branches with the complete moment balance (rope torque, wind misalignment) and their stability (`s3_statics.py`).
- Crane-vessel hydrodynamics with the main dimensions and crane data of a real heavy-lift crane vessel, and boom-tip motions (`s4_vessel.py`).
- Spectral and time-domain yaw response; vessel coupling paths; Floquet analysis (`s5_dynamics.py`, `s5b_checks.py`).
- Closed-loop threshold from eigenvalues and tugger saturation (`s6_control.py`).
- Comparison of the reduced model with the six-degree-of-freedom model (`s7_verify_6dof.py`).
- Verification tests (`tests/test_key_results.py`) and a single entry point (`run_all.py`).

### Changed
- The fall length at mating is derived from the published lift height of the crane (13 m instead of 100 m).
- The hoist rope is 76 mm with 12 falls (safety factor 7.6) instead of 120 mm.
- Tugger lines react against the crane boom.
- The yaw excitation uses the lateral turbulence spectrum; the turbulence intensity is stated explicitly (0.06 and 0.12).

### Removed
- State estimation (MEKF) and Sobol sensitivity studies, which are not part of the revised paper.

## 1.0.1

Earlier version of the solver (six-degree-of-freedom plant, Monte Carlo campaign, MEKF and Sobol studies).
