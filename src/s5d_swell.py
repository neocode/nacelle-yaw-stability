"""
Section 5.3: mechanism of the swell-induced yaw response at mating and its dependence on
the swell period, the pendulum damping and the direction of the wind.

Baseline swell case: Hs = 2 m, Tp = 18.6 s (coupled roll-pendulum mode), U = 8 m/s,
zeta_s = 0.01, TI = 0.06, two-way coupled boom-tip motion, wind along the vessel axis.

(1) Decomposition (wave headings 90 and 120 deg): horizontal boom-tip motion across the
    wind only (linear path: the sway velocity turns the relative wind like a lateral
    gust), along the wind only, both, and all inputs.  The part of the added variance not
    explained by the single components is the second-order interaction of the two
    pendulum motions, whose difference frequency lies near the yaw frequency.
    Frequency content of the load velocities (seed 0).
(2) Swell peak period 11.3-25 s: all inputs and cross-wind motion only.
(3) Pendulum damping by direction: along the wind (longitudinal) and across the wind
    (transverse, e.g. the common mode of the tugger lines of Section 6.2).
(4) Wind aligned with the waves (and across the vessel) instead of along the vessel:
    reference sea state at all headings and the swell case.
"""
import json
import time
import numpy as np
import common as cm
import s5_dynamics as d
from aero_models import Munk
from s3_statics import z_payload

U0, HS_SW, TP_SW = 8.0, 2.0, 18.6
BANDS = ((0.0, 0.045), (0.045, 0.065), (0.065, 0.08), (0.08, 0.10), (0.10, 1.0))


def var_split(base, parts):
    """Added variance (deg^2, mean over seeds) of each case relative to the base run."""
    b = np.mean([s["std"] ** 2 for s in base])
    return {k: float(np.mean([s["std"] ** 2 for s in st]) - b) for k, st in parts.items()}


def band_fractions(x, dt):
    X = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(len(x), dt)
    tot = X[1:].sum()
    return {f"{lo:.3f}-{hi:.3f}": float(X[(f >= lo) & (f < hi)].sum() / tot) for lo, hi in BANDS}


def run(seeds=range(10)):
    t0 = time.time()
    out = {}
    L = cm.L_mating
    z = z_payload(L)
    CK = json.load(open(f"{cm.RES}/s2_aero_bem.json"))["CK"]["bem_box"]
    models = {"munk": Munk(CK), "box": d.box_model()}
    base = {mn: d.simulate(L, m, 0.01, U0, 0.06, z, seeds) for mn, m in models.items()}
    out["base_sigma"] = {mn: d.summarize(st, "std") for mn, st in base.items()}
    sim = lambda m, **kw: d.simulate(L, m, 0.01, U0, 0.06, z, seeds, vessel=True, **kw)

    # (1) decomposition ------------------------------------------------------------------
    dec = {}
    for mn, m in models.items():
        for hd in (90.0, 120.0):
            kw = dict(heading=hd, Hs=HS_SW, Tp=TP_SW)
            st = {"all": sim(m, keep=True, **kw), "horiz": sim(m, only="horiz", **kw),
                  "cross": sim(m, only="horiz_y", **kw), "along": sim(m, only="horiz_x", **kw)}
            row = {k: dict(diff_pct=d.paired(base[mn], v), std=d.summarize(v, "std"))
                   for k, v in st.items()}
            dv = var_split(base[mn], st)
            row["added_variance"] = dv
            row["interaction_share"] = float((dv["horiz"] - dv["cross"] - dv["along"]) / dv["horiz"])
            row["cross_share"] = float(dv["cross"] / dv["horiz"])
            X = st["all"][0]["X"]
            row["load_velocity"] = dict(
                along_std=float(X[:, 3].std()), cross_std=float(X[:, 5].std()),
                along_bands=band_fractions(X[:, 3], 0.05), cross_bands=band_fractions(X[:, 5], 0.05),
                yaw_bands=band_fractions(X[:, 0], 0.05))
            dec[f"{mn}|hd={hd}"] = row
            print("decomposition", mn, hd, {k: round(v["diff_pct"][0], 1) for k, v in row.items()
                                            if isinstance(v, dict) and "diff_pct" in v},
                  "interaction share", round(row["interaction_share"], 2), round(time.time() - t0))
    out["decomposition"] = dec

    # (2) swell peak period ----------------------------------------------------------------
    tp = {}
    for mn, m in models.items():
        for hd in (90.0, 120.0):
            for Tp in (11.3, 14.0, 16.0, 18.6, 21.0, 25.0):
                a = sim(m, heading=hd, Hs=HS_SW, Tp=Tp)
                c = sim(m, heading=hd, Hs=HS_SW, Tp=Tp, only="horiz_y")
                tp[f"{mn}|hd={hd}|Tp={Tp}"] = dict(all=d.paired(base[mn], a), cross=d.paired(base[mn], c),
                                                   sway_rel=d.summarize(a, "sway_rel_std"))
            print("Tp sweep", mn, hd, {k.split("|")[-1]: (round(v["all"][0]), round(v["cross"][0]))
                                       for k, v in tp.items() if k.startswith(f"{mn}|hd={hd}")},
                  round(time.time() - t0))
    out["Tp_sweep"] = tp

    # (3) pendulum damping by direction (along, across the wind = vessel x, y) -------------
    pdmp = {}
    for mn, m in models.items():
        for hd in (90.0, 120.0):
            for zp in ((0.02, 0.02), (0.05, 0.02), (0.1, 0.02), (0.2, 0.02), (0.02, 0.1), (0.02, 0.2),
                       (0.1, 0.1), (0.2, 0.2)):
                st = sim(m, heading=hd, Hs=HS_SW, Tp=TP_SW, zeta_p=zp)
                pdmp[f"{mn}|hd={hd}|zeta_p={zp[0]},{zp[1]}"] = dict(
                    diff_pct=d.paired(base[mn], st), sway_rel=d.summarize(st, "sway_rel_std"))
            print("damping", mn, hd, {k.split("|")[-1]: round(v["diff_pct"][0])
                                      for k, v in pdmp.items() if k.startswith(f"{mn}|hd={hd}")},
                  round(time.time() - t0))
    out["pendulum_damping"] = pdmp

    # (4) direction of the wind relative to the vessel --------------------------------------
    wd = {}
    for mn, m in models.items():
        for U in (8.0, 12.0):
            b0 = base[mn] if U == U0 else d.simulate(L, m, 0.01, U, 0.06, z, seeds)
            for hd in (90.0, 120.0, 150.0, 180.0):
                for wdir in (0.0, hd):
                    st = d.simulate(L, m, 0.01, U, 0.06, z, seeds, vessel=True, heading=hd, wind_dir=wdir)
                    wd[f"{mn}|U={U}|hd={hd}|wind={wdir}"] = dict(diff_pct=d.paired(b0, st),
                                                                sway_rel=d.summarize(st, "sway_rel_std"))
        for hd in (90.0, 120.0):
            for wdir in sorted({0.0, 90.0, hd}):
                st = sim(m, heading=hd, Hs=HS_SW, Tp=TP_SW, wind_dir=wdir)
                wd[f"{mn}|swell|hd={hd}|wind={wdir}"] = dict(diff_pct=d.paired(base[mn], st),
                                                            sway_rel=d.summarize(st, "sway_rel_std"))
        print("wind direction", mn, {k.split("|", 1)[1]: round(v["diff_pct"][0], 1)
                                     for k, v in wd.items() if k.startswith(mn)}, round(time.time() - t0))
    out["wind_direction"] = wd
    out["wall_s"] = time.time() - t0
    with open(f"{cm.RES}/s5d_swell.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


if __name__ == "__main__":
    run()
