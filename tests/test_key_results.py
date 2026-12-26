"""Verification tests of the key results of the paper (run with: pytest)."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import common as cm                                   # noqa: E402
from aero_models import Munk, BluffBox, MeasuredBox, U_div, max_slope   # noqa: E402
from s1_suspension import BlockEquilibrium, BlockEquilibriumRopes, moment_closed_form   # noqa: E402
from s3_statics import equilibria                     # noqa: E402
from s6_control import eig_threshold                  # noqa: E402

RES = os.path.join(ROOT, "results")


# ---------------------------------------------------------------- Section 3
@pytest.mark.parametrize("eta, tol", [(1.0, 1e-3), (0.96, 5e-3)])
def test_restoring_moment_closed_form_vs_3d(eta, tol):
    a = cm.fall_positions()
    W = (cm.m_p + cm.m_hb) * cm.g
    eq = BlockEquilibrium(a, a, W, cm.L_mating, cm.Z_CG_BELOW_BLOCK, eta)
    q = None
    for psi in np.radians([1.0, 10.0, 45.0, 90.0, 135.0]):
        q, Mz, res = eq.solve(psi, q)
        M_cf, _ = moment_closed_form(psi, a, a, eq.ratio, W, eq.ell_tot)
        assert res < 1e-9
        assert Mz == pytest.approx(M_cf, rel=tol)


def test_cabling_benchmark():
    C, d, S, L = 0.0076, 0.020, 0.360, 30.0
    assert 4 * C * d * L / S ** 2 == pytest.approx(0.1407, abs=1e-4)   # published: 0.141
    assert S ** 2 / (4 * C * d) == pytest.approx(213.2, abs=0.1)        # published: 213 m


def test_suspension_properties_at_mating():
    s = cm.suspension(cm.L_mating)
    assert cm.L_mating == pytest.approx(13.0)
    assert s.k_psi == pytest.approx(1.081e6, rel=2e-3)
    assert s.f_psi == pytest.approx(0.0383, abs=2e-4)
    assert np.degrees(s.psi0) == pytest.approx(0.26, abs=0.01)


def test_reeving_bias():
    """One continuous rope on parallel axles: rows lean by +-p/2, twist tan(psi) = D p /(4 r_eq^2);
    mirrored reeving with two ropes: no bias."""
    b = cm.fall_positions()
    a1 = b.copy()
    a1[b[:, 0] > 0, 1] += cm.p_sheave / 2
    a1[b[:, 0] < 0, 1] -= cm.p_sheave / 2
    bias = np.mean(b[:, 0] * a1[:, 1] - b[:, 1] * a1[:, 0]) / cm.r_eq2(a1, b)
    assert np.degrees(np.arctan(bias)) == pytest.approx(5.28, abs=0.01)
    a2 = b.copy()
    a2[:, 1] += np.where((b[:, 0] > 0) == (b[:, 1] > 0), 1.0, -1.0) * cm.p_sheave / 2
    assert abs(np.mean(b[:, 0] * a2[:, 1] - b[:, 1] * a2[:, 0])) < 1e-12


def test_two_rope_reeving_3d():
    """Mirrored two-rope reeving: no bias; with an equaliser (one length constraint) the
    stiffness is Eq. (4); with two independently held ropes it is higher (block tilts)."""
    b = cm.fall_positions()
    a2 = b.copy()
    a2[:, 1] += np.where((b[:, 0] > 0) == (b[:, 1] > 0), 1.0, -1.0) * cm.p_sheave / 2
    W = (cm.m_p + cm.m_hb) * cm.g
    k_cf = W * cm.r_eq2(a2, b) / cm.L_mating
    d = np.radians(0.1)
    one = BlockEquilibriumRopes(a2, b, W, cm.L_mating, cm.Z_CG_BELOW_BLOCK, np.zeros(len(b), int))
    two = BlockEquilibriumRopes(a2, b, W, cm.L_mating, cm.Z_CG_BELOW_BLOCK, (b[:, 1] > 0).astype(int))
    assert abs(two.solve(0.0)[1]) < 1e-6 * k_cf
    assert -one.solve(d)[1] / np.sin(d) == pytest.approx(k_cf, rel=1e-3)
    assert -two.solve(d)[1] / np.sin(d) / k_cf == pytest.approx(1.129, abs=0.005)


# ---------------------------------------------------------------- Section 4
def test_lamb_coefficients_and_bem():
    from s2_aero_bem import lamb_prolate, mesh_superellipsoid, added_masses
    k1, k2 = lamb_prolate(2.0)
    assert (k1, k2) == pytest.approx((0.2100, 0.7042), abs=2e-4)
    m = mesh_superellipsoid(10.0, 5.0, 5.0, 2.0, (36, 54))
    m11, m22, _, _ = added_masses(m)
    V = np.pi / 6 * 20 * 10 * 10
    assert m11 / V == pytest.approx(k1, rel=0.08)
    assert m22 / V == pytest.approx(k2, rel=0.05)


def test_divergence_speeds_table3():
    k13 = cm.suspension(13.0).k_psi
    k150 = cm.suspension(150.0).k_psi
    assert U_div(k13, 0.496) == pytest.approx(29.8, abs=0.1)
    assert U_div(k150, 0.496) == pytest.approx(8.9, abs=0.1)
    assert U_div(k13, BluffBox(0.09, 0.04).CK) == pytest.approx(89.5, abs=0.2)
    assert BluffBox(0.09, 0.04, xs=1.0).CK < 0          # weathervane: no divergence


def test_measured_box_fit():
    import wind_tunnel_data as wt
    m = MeasuredBox()
    assert wt.fit()[2] < 0.007                          # rms residual of the fit
    assert m.CK == pytest.approx(-0.436, abs=0.005)     # wind along the axis: stabilising
    cmax, bmax = max_slope(m)
    assert cmax == pytest.approx(0.335, abs=0.003)
    assert np.degrees(bmax) == pytest.approx(18.4, abs=0.3)
    for K in (4, 5, 6, 7):                              # sign of C_K independent of the fit order
        assert MeasuredBox(K).CK < 0


def test_critical_speeds_sharp_edged_box():
    cmax = max_slope(MeasuredBox())[0]
    assert U_div(cm.suspension(13.0).k_psi, cmax) == pytest.approx(36.3, abs=0.1)
    assert U_div(cm.suspension(150.0).k_psi, cmax) == pytest.approx(10.8, abs=0.1)


def test_connection_series_stiffness():
    """Eq. (17): eigenvalue threshold of the two-mass model equals the series formula."""
    from s3b_connection import threshold_two_mass, factor, k_twin_hook
    m = Munk(0.496)
    Ud = U_div(cm.suspension(cm.L_mating).k_psi, 0.496)
    for r in (0.1, 1.0, 5.0):
        assert threshold_two_mass(cm.L_mating, m, r) == pytest.approx(Ud * factor(r), rel=1e-6)
    assert Ud * factor(0.2) == pytest.approx(12.2, abs=0.05)
    kc = k_twin_hook(0.5, 2.0, 8.0, (cm.m_p + 0.5 * cm.m_hb) * cm.g)
    assert kc / cm.suspension(cm.L_mating).k_psi == pytest.approx(0.97, abs=0.01)


def test_munk_post_critical_branch():
    s = cm.suspension(100.0)
    m = Munk(0.496)
    for u, psi_star in ((1.05, 24.90), (1.2, 46.02), (1.5, 63.61)):
        eq = [np.degrees(r) for r, st in equilibria(s.k_psi, 0.0, u * U_div(s.k_psi, m.CK), m)
              if st and r > 0]
        assert eq[0] == pytest.approx(psi_star, abs=0.01)
        assert eq[0] == pytest.approx(np.degrees(np.arccos(u ** -2)), abs=1e-6)


def test_supercriticality_criterion():
    assert Munk().K3_over_K() == pytest.approx(2 / 3)
    assert BluffBox(0.09, 0.04).K3_over_K() < 1 / 6


# ---------------------------------------------------------------- Section 5.3
def test_coupled_vessel_pendulum_limits():
    """Two-way coupling: at low frequency the load follows the boom tip (rigid limit);
    the horizontal load motion obeys the pendulum transfer function."""
    from s4_vessel import coupled_rao, pendulum, J_TIP
    rng = np.random.default_rng(1)
    om = np.array([1e-3, 0.3, 0.8])
    M = np.diag([1e8, 1e8, 1e8, 4e10, 5e11, 5e11])
    C = np.diag([0.0, 0.0, 3e7, 1.3e10, 6e11, 0.0])
    Kh = np.diag([1.8e5, 1.8e5, 0.0, 0.0, 0.0, 9e8])
    bem = dict(omega=om, M=M, A=np.zeros((3, 6, 6)), B=np.zeros((3, 6, 6)), Bext=np.diag([0, 0, 0, 1e9, 0, 0]),
               C=C, Kh=Kh, Fex=rng.normal(size=(3, 1, 6)) * 1e6 + 0j)
    rao2, tip2, xL2 = coupled_rao(bem, cm.L_mating)
    rao3, tip3, _ = coupled_rao(bem, cm.L_mating, rigid=True)
    assert np.allclose(rao2[0], rao3[0], rtol=1e-4, atol=1e-12)
    mL, Kp, cp = pendulum(cm.L_mating)
    for i, w in enumerate(om):
        G = (Kp - 1j * w * cp) / (Kp - 1j * w * cp - w ** 2 * mL)
        assert np.allclose(xL2[i, 0], G * tip2[i, 0, :2])
    assert np.allclose(tip2, np.einsum("ij,fhj->fhi", J_TIP, rao2))


def test_pendulum_damping_pair_equals_scalar():
    """Direction-dependent pendulum damping: an equal (x, y) pair reproduces the scalar case."""
    from s4_vessel import coupled_rao
    rng = np.random.default_rng(2)
    om = np.array([0.2, 0.34, 0.6])
    M = np.diag([1e8, 1e8, 1e8, 4e10, 5e11, 5e11])
    C = np.diag([0.0, 0.0, 3e7, 1.3e10, 6e11, 0.0])
    Kh = np.diag([1.8e5, 1.8e5, 0.0, 0.0, 0.0, 9e8])
    bem = dict(omega=om, M=M, A=np.zeros((3, 6, 6)), B=np.zeros((3, 6, 6)), Bext=np.diag([0, 0, 0, 1e9, 0, 0]),
               C=C, Kh=Kh, Fex=rng.normal(size=(3, 1, 6)) * 1e6 + 0j)
    r1, t1, x1 = coupled_rao(bem, cm.L_mating, 0.05)
    r2, t2, x2 = coupled_rao(bem, cm.L_mating, (0.05, 0.05))
    assert np.allclose(r1, r2, rtol=1e-10, atol=1e-14) and np.allclose(x1, x2, rtol=1e-10, atol=1e-14)
    r3, _, _ = coupled_rao(bem, cm.L_mating, (0.3, 0.05))
    assert not np.allclose(r1, r3)


def test_gust_gradient_moment_sign():
    """Strip theory with frozen turbulence: a lateral gust v(t - x/U) reaches the upwind end
    (x < 0) first; integrating the local side forces over the payload length gives the
    moment -c_a dv/dt / U, which the time-domain model applies as -c_a dtheta_w/dt."""
    import s5_dynamics as d
    U, V, w = 8.0, 1.0, 0.02
    q = 0.5 * cm.rho_air * U ** 2
    x = np.linspace(-cm.L_n / 2, cm.L_n / 2, 4001)
    v = V * np.sin(w * (0.0 - x / U))                  # gust at t = 0 along the payload
    beta_loc = -v / U                                  # local incidence (payload at rest, psi = 0)
    M_strip = -q * cm.H_n * d.CYB * np.trapezoid(x * beta_loc, x)
    c_a = cm.rho_air * U * cm.H_n * cm.L_n ** 3 * d.CYB / 24.0
    vdot = V * w                                       # dv/dt at x = 0, t = 0
    assert M_strip == pytest.approx(-c_a * vdot / U, rel=1e-3)
    P = d.params_vector(cm.L_mating, d.box_model(), 0.01, U)
    q0 = np.zeros(10)
    q1 = q0.copy()
    q1[7] = vdot / U                                   # dtheta_w/dt
    s0 = np.zeros(7)
    dM = (d._rhs(s0, U, q1, P)[1] - d._rhs(s0, U, q0, P)[1]) * cm.I_zz
    assert dM == pytest.approx(-P[3] * vdot / U, rel=1e-9)
    assert P[3] == pytest.approx(c_a, rel=1e-12)


def test_heading_series_variance():
    """Slow heading variations: the synthesised series has the prescribed standard deviation,
    and the spectrum integrates to its variance."""
    import s5_dynamics as d
    h, dh = d.heading_series(0, 7200.0, 0.05, 0.05, 0.02)
    assert np.degrees(h.std()) == pytest.approx(0.05, rel=1e-6)
    f = np.logspace(-6, 3, 200001)
    assert np.trapezoid(d.heading_spectrum(f, 0.05, 0.02), f) == pytest.approx(np.radians(0.05) ** 2, rel=1e-3)


# ---------------------------------------------------------------- Section 6
@pytest.mark.parametrize("kp", [0.0, 2e5, 2e6])
def test_closed_loop_threshold_independent_of_damping(kp):
    s = cm.suspension(cm.L_mating)
    closed_form = U_div(s.k_psi, 0.496) * np.sqrt(1 + kp / s.k_psi)
    for kd in (0.0, 6e6, 6e7):
        u_eig = eig_threshold(s.k_psi, cm.I_zz, 1e4, kp, kd, 0.496)
        assert u_eig == pytest.approx(closed_form, abs=0.1)


def test_two_tugger_lines_produce_commanded_couple():
    """At psi = 0 the tension difference of the two lines gives exactly the PD couple."""
    import s5_dynamics as d
    m = Munk(0.496)
    P = d.params_vector(cm.L_mating, m, 0.0, 0.0, control="lines", rope=False)
    s0 = np.array([0.0, 0.01, 0.0, 0.0, 0.0, 0.0])
    out = d._rhs(s0, 0.0, np.zeros(10), P)
    assert out[1] * cm.I_zz == pytest.approx(-cm.k_d_nom * 0.01, rel=1e-9)


def test_integral_action_removes_static_error():
    """With an integral term the closed-loop spectral solution has zero mean yaw and the
    integrator state integrates psi - psi_ref."""
    import s5_dynamics as d
    m = Munk(0.496)
    m.theta0 = np.radians(20.0)
    sp = d.spectral(cm.L_mating, m, 0.01, 12.0, 0.06, 150.0, control=True, ki=6.7e4)
    assert sp["psib"] == 0.0
    P = d.params_vector(cm.L_mating, m, 0.01, 12.0, control=True, ki=6.7e4)
    out = d._rhs(np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 12.0, np.zeros(10), P)
    assert out[6] == pytest.approx(0.01)


def test_lag_and_delay_margins_baseline_gains():
    from s6b_tuggers import tau_crit, delay_margin
    from aero_models import qASL
    s = cm.suspension(cm.L_mating)
    c = 2 * 0.01 * np.sqrt(s.k_psi * cm.I_zz)
    Ka = qASL(12.0) * 0.496
    assert tau_crit(s.k_psi, cm.I_zz, c, 2e6, 6e6, Ka)[0] == pytest.approx(3.11, abs=0.02)
    lo, hi = tau_crit(s.k_psi, cm.I_zz, c, 5e5, 1e6, Ka)       # finite unstable window
    assert (lo, hi) == (pytest.approx(2.25, abs=0.03), pytest.approx(111, abs=1))
    assert delay_margin(s.k_psi, cm.I_zz, c, 2e6, 6e6, Ka) == pytest.approx(2.02, abs=0.02)


# ------------------------------------------- stored results vs the paper
def _load(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not computed yet")
    with open(path) as fh:
        return json.load(fh)


def test_stored_results_match_paper():
    s2 = _load("s2_aero_bem.json")
    assert s2["CK"]["bem_box"] == pytest.approx(0.496, abs=0.002)
    s7 = _load("s7_verify_6dof.json")["turbulent"]
    assert s7["std_red"] == pytest.approx(s7["std_6dof"], rel=0.005)
    assert s7["corr"] > 0.9999
    s5 = _load("s5_dynamics.json")
    v = s5["verification"]
    assert v["td_sigma_deg"][0] == pytest.approx(v["spectral_sigma_deg"], abs=2 * v["td_sigma_deg"][1])
    ops = _load("s5c_operability.json")["exceedance"]
    assert ops["munk|TI=0.06"]["U_tol"]["P|1.0|10%"] == pytest.approx(4.4, abs=0.05)
    assert ops["box|TI=0.06"]["U_tol"]["P|1.0|10%"] == pytest.approx(5.7, abs=0.05)
    ia = _load("s6b_tuggers.json")["integral_action"]
    assert ia["theta=20|TI=0.06|PD"]["U_tol_spectral"] == pytest.approx(10.0, abs=0.1)
    assert ia["theta=20|TI=0.06|PID"]["U_tol_spectral"] == pytest.approx(17.2, abs=0.1)
    vs = _load("s4b_vessel_sensitivity.json")
    assert vs["baseline"]["T_coupled"][0] == pytest.approx(18.55, abs=0.05)
    assert vs["baseline"]["Tp=base|hd=90.0|munk"]["diff_pct"][0] == pytest.approx(53, abs=1)
    sw = _load("s5d_swell.json")
    assert sw["decomposition"]["munk|hd=90.0"]["cross_share"] == pytest.approx(1.0, abs=0.05)
    assert sw["decomposition"]["munk|hd=120.0"]["interaction_share"] > 0.7
    s5c = _load("s5c_operability.json")
    hn = s5c["heading_noise"]
    assert hn["td|munk|sigma_h=0.05|fc=0.02"]["U_tol"] == pytest.approx(1.8, abs=0.05)
    assert hn["td|munk|sigma_h=0.04|fc=0.02"]["P"][0] < 0.02          # light wind, below the threshold
    base = s5c["spectral_limits"]["munk|TI=0.06"]["1.0"]
    assert s5c["shedding"]["U_tol_spectral|munk|St=0.1|CM=0.01"] < 0.8 * base
    assert s5c["admittance"]["U_tol_spectral|munk|zeta=0.01|TI=0.06"]["convective"] == pytest.approx(1.05 * base, rel=0.01)
    ce = _load("s6b_tuggers.json")["closed_loop_exceedance"]
    assert ce["munk|TI=0.06"]["U_tol"] == pytest.approx(15.4, abs=0.1)
    assert ce["box|TI=0.06"]["U_tol"] == pytest.approx(20.2, abs=0.1)
    tl = _load("s6b_tuggers.json")["two_lines"]["mating|munk|U=12.0"]
    assert tl["lines"]["std"][0] == pytest.approx(tl["ideal"]["std"][0], rel=0.005)
    assert tl["lines"]["T_min_kN"] > 5.0


def test_direction_and_lag_delay():
    d = _load("s5e_direction.json")
    td = d["direction_td"]
    assert td["munk|theta=-45"]["U_tol"] == pytest.approx(3.1, abs=0.1)
    assert td["box|theta=0"]["U_tol"] == pytest.approx(5.2, abs=0.1)
    trimmed = [v["U_tol_trimmed"] for k, v in td.items() if k.startswith("munk")]
    assert max(trimmed) - min(trimmed) < 0.2                      # PF: direction acts through the static yaw
    ld = d["lag_delay"]
    assert ld["baseline|tau=0.0|T=0.0|munk|TI=0.06"]["U_tol_spectral"] == pytest.approx(16.9, abs=0.1)
    assert ld["baseline|tau=1.0|T=1.0|munk|TI=0.06"]["U_tol_spectral"] == pytest.approx(11.0, abs=0.1)
    assert ld["baseline|tau=2.0|T=0.5|munk|TI=0.06"]["U_tol_spectral"] is None   # unstable
    assert ld["kp1e6_kd6e6|tau=2.0|T=0.5|munk|TI=0.06"]["U_tol_spectral"] == pytest.approx(12.0, abs=0.1)
    hs = d["heading_shape"]
    assert hs["sigma_h=0.06|fc=0.005|second_order"]["S_fpsi_deg2Hz"] < 0.05 * hs["sigma_h=0.06|fc=0.005|first_order"]["S_fpsi_deg2Hz"]
    sh = _load("s5c_operability.json")["shedding"]
    assert sh["U_tol_spectral|munk|St=0.3|CM=0.01"] == pytest.approx(4.6, abs=0.05)
