"""
Sections 5.2, 5.3 and 6.4: wind direction, actuator dynamics and heading-spectrum shape.

(1) Tolerance speed at mating versus the mean wind direction theta relative to the payload
    axis (time domain, P_e = 10 % for 1 deg in 20-min windows, zeta_s = 0.01, TI = 0.06),
    with the static part included and trimmed, and the spectral estimate over theta.
(2) Closed-loop tolerance speed (spectral) with a first-order actuator lag and a pure delay
    together, for the baseline and moderate gains, with the closed-loop stability checked
    over the wind speed (Pade approximation of the delay).
(3) Heading variations with a first-order (f^-2) and a second-order (f^-4) spectral tail:
    spectral density at the yaw frequency and spectral tolerance speed.
"""
import json
import time
from multiprocessing import Pool
import numpy as np
from scipy.interpolate import pade
import common as cm
import s5_dynamics as d
from aero_models import Munk, MeasuredBox, qASL
from s3_statics import z_payload

L = cm.L_mating
Z = z_payload(L)
CK = json.load(open(f"{cm.RES}/s2_aero_bem.json"))["CK"]["bem_box"]
WINDOW, N_WIN = 1200.0, 20
THETA = {"munk": (0.0, 10.0, 20.0, 45.0, 90.0, -10.0, -20.0, -45.0),
         "box": (0.0, 10.0, 20.4, 30.0, 45.0, 60.0, 90.0, -20.4, -45.0)}


def model(mn, th_deg):
    m = Munk(CK) if mn == "munk" else MeasuredBox()
    m.theta0 = np.radians(th_deg)
    return m


def crossing(U, P, level=0.10):
    U, P = np.asarray(U), np.asarray(P)
    if not np.any(P >= level):
        return None
    i = int(np.argmax(P >= level))
    return float(U[0]) if i == 0 else float(np.interp(level, [P[i - 1], P[i]], [U[i - 1], U[i]]))


def first_crossing(fun, Ug, level=1.0):
    prev = None
    for i, U in enumerate(Ug):
        y = fun(U)
        if not np.isfinite(y):
            return None
        if y >= level:
            return float(Ug[0]) if i == 0 else float(np.interp(level, [prev, y], [Ug[i - 1], U]))
        prev = y
    return None


def td_direction(args):
    mn, th = args
    m = model(mn, th)
    Ug = np.arange(1.0, 10.01, 0.5)
    P, Pd = [], []
    for U in Ug:
        st = d.simulate(L, m, 0.01, U, 0.06, Z, range(10), record=WINDOW * N_WIN, windows=WINDOW)
        P.append(np.mean([np.mean(np.array(s_["win_max"]) > 1.0) for s_ in st]))
        Pd.append(np.mean([np.mean(np.array(s_["win_max_dyn"]) > 1.0) for s_ in st]))
        if P[-1] > 0.6 and Pd[-1] > 0.6:
            break
    Ug = Ug[:len(P)]
    mean = float(np.degrees(d.static_equilibrium(d.params_vector(L, m, 0.01, 4.0), 4.0)))
    return (mn, th, dict(U=Ug.tolist(), P=P, Pdyn=Pd, U_tol=crossing(Ug, P), U_tol_trimmed=crossing(Ug, Pd),
                         mean_yaw_4ms=mean))


def stable(k, I, c, Ka, kp, kd, tau, T):
    """Closed loop I s^2 + c s + (k - Ka) + (kp + kd s) e^{-sT}/(1 + tau s) = 0, delay by an
    order-6 Pade approximant: True if all roots lie in the left half plane."""
    plant = np.poly1d([I, c, k - Ka])
    if T > 0:
        taylor = [(-T) ** n / np.prod(np.arange(1, n + 1)) if n else 1.0 for n in range(13)]
        num, den = pade(taylor, 6)
    else:
        num, den = np.poly1d([1.0]), np.poly1d([1.0])
    lagp = np.poly1d([tau, 1.0])
    char = plant * lagp * den + np.poly1d([kd, kp]) * num
    return bool(np.all(np.roots(char.coeffs).real < 0))


def run():
    t0 = time.time()
    out = {}
    # (1) wind direction -------------------------------------------------------------------
    jobs = [(mn, th) for mn, ths in THETA.items() for th in ths]
    with Pool(min(len(jobs), 20)) as pool:
        res = pool.map(td_direction, jobs)
    out["direction_td"] = {f"{mn}|theta={th:g}": r for mn, th, r in res}
    for k, v in out["direction_td"].items():
        print("direction", k, v["U_tol"], v["U_tol_trimmed"], round(v["mean_yaw_4ms"], 2))
    spec = {}
    for mn in ("munk", "box"):
        for th in np.arange(-90.0, 90.01, 5.0):
            m = model(mn, th)
            spec[f"{mn}|theta={th:g}"] = dict(
                total=first_crossing(lambda U: np.degrees(d.spectral(L, m, 0.01, U, 0.06, Z)["expected_max"]),
                                     np.arange(0.5, 20.0, 0.05)),
                dynamic=first_crossing(lambda U: np.degrees((lambda s_: s_["peak_factor"] * s_["sigma"])(
                    d.spectral(L, m, 0.01, U, 0.06, Z))), np.arange(0.5, 20.0, 0.05)))
    out["direction_spectral"] = spec
    print("spectral direction done", round(time.time() - t0))

    # (2) actuator lag and delay together --------------------------------------------------
    s = cm.suspension(L)
    c = 2 * 0.01 * np.sqrt(s.k_psi * cm.I_zz)
    cl = {}
    for gname, kp, kd in (("baseline", cm.k_p_nom, cm.k_d_nom), ("kp1e6_kd3e6", 1e6, 3e6), ("kp1e6_kd6e6", 1e6, 6e6)):
        for tau, T in ((0.0, 0.0), (0.5, 0.5), (1.0, 0.5), (1.0, 1.0), (2.0, 0.5)):
            for mn in ("munk", "box"):
                m = d.box_model() if mn == "box" else Munk(CK)
                for TI in (0.06, 0.12):
                    def em(U):
                        Ka = qASL(U) * (CK if mn == "munk" else float(m.dc(-m.theta0)))
                        if not stable(s.k_psi, cm.I_zz, c, Ka, kp, kd, tau, T):
                            return np.inf
                        return np.degrees(d.spectral(L, m, 0.01, U, TI, Z, control=True, kp=kp, kd=kd,
                                                     lag=tau, delay=T)["expected_max"])
                    lim = first_crossing(em, np.arange(2.0, 40.0, 0.1))
                    sig12 = (np.degrees(d.spectral(L, m, 0.01, 12.0, TI, Z, control=True, kp=kp, kd=kd, lag=tau,
                                                   delay=T)["sigma"])
                             if stable(s.k_psi, cm.I_zz, c, qASL(12.0) * CK, kp, kd, tau, T) else None)
                    cl[f"{gname}|tau={tau}|T={T}|{mn}|TI={TI}"] = dict(U_tol_spectral=lim, sigma_12=sig12)
    out["lag_delay"] = cl
    print("lag+delay", {k: (None if v["U_tol_spectral"] is None else round(v["U_tol_spectral"], 1),
                            None if v["sigma_12"] is None else round(v["sigma_12"], 3))
                        for k, v in cl.items() if "TI=0.06" in k})

    # (3) shape of the heading spectrum ----------------------------------------------------
    f = np.logspace(-5, 0.5, 20000)
    fpsi = s.f_psi
    hs = {}
    for sh in (0.06, 0.09):
        for fc in (0.005, 0.01):
            s2 = np.radians(sh) ** 2
            S1 = 2 * s2 / (np.pi * fc) / (1 + (f / fc) ** 2)                       # first order, f^-2
            S2 = s2 / (fc * np.pi / (2 * np.sqrt(2))) / (1 + (f / fc) ** 4)        # second order, f^-4
            for tag, S in (("first_order", S1), ("second_order", S2)):
                row = dict(S_fpsi_deg2Hz=float(np.interp(fpsi, f, S) * np.degrees(1.0) ** 2))
                for mn in ("munk", "box"):
                    m = Munk(CK) if mn == "munk" else d.box_model()
                    row[f"U_tol_spectral|{mn}"] = first_crossing(
                        lambda U: np.degrees(d.spectral(L, m, 0.01, U, 0.06, Z, vessel=(f, S))["expected_max"]),
                        np.arange(0.25, 20.0, 0.05))
                hs[f"sigma_h={sh}|fc={fc}|{tag}"] = row
    out["heading_shape"] = hs
    print("heading shape", json.dumps(hs, indent=0))
    out["wall_s"] = time.time() - t0
    with open(f"{cm.RES}/s5e_direction.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    run()
