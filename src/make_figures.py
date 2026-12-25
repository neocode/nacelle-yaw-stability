"""Figures 2-10 of the paper (single consistent style)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import common as cm
from common import C1, C2, C3, C4, C5, INK, INK2, GRID, panel_label, save

cm.setup_style()
R = lambda n: json.load(open(f"{cm.RES}/{n}.json"))


# ------------------------------------------------------------------ Fig. 2
def fig2():
    s1 = R("s1_suspension")
    fig, ax = plt.subplots(1, 3, figsize=(cm.W2, 2.25))
    # (a) restoring moment
    a = ax[0]
    ps = np.linspace(0, 150, 301)
    a.plot(ps, np.sin(np.radians(ps)), color=C1, lw=1.4, label="closed form, Eq. (5)")
    a.plot(ps, np.radians(ps), color=INK2, lw=1.0, ls="--", label=r"linear, $\psi$")
    c = s1["moment_cases"][f"axle_L{int(cm.L_mating)}_eta1.0"]
    a.plot(c["psi_deg"], -np.array(c["M_num"]) / c["k_cf"], ls="none", marker="o", mfc="white",
           mec=C2, mew=1.0, ms=4.5, label=r"3D equilibrium, $\eta$=1")
    c = s1["moment_cases"][f"axle_L{int(cm.L_mating)}_eta0.96"]
    a.plot(c["psi_deg"], -np.array(c["M_num"]) / c["k_cf"], ls="none", marker="^", mfc=C3,
           mec="white", mew=0.6, ms=4.5, label=r"3D equilibrium, $\eta$=0.96")
    a.set_xlim(0, 150); a.set_ylim(0, 1.95)
    a.set_xlabel(r"block rotation $\psi$ (deg)")
    a.set_ylabel(r"restoring moment $-M_s/k_\psi$")
    a.set_xticks([0, 30, 60, 90, 120, 150])
    a.legend(loc="upper right", fontsize=7)
    panel_label(a, "a")
    # (b) frequencies along the lift
    b = ax[1]
    al = s1["along_lift"]
    L = np.array(al["L"])
    b.axhspan(1 / 12.0, 1 / 5.0, color=GRID, alpha=0.6, lw=0)
    b.text(147, 0.13, "wave band\n(5–12 s)", ha="right", va="center", fontsize=7, color=INK2)
    b.plot(L, al["f"], color=C1, lw=1.4, label=r"yaw, $f_\psi$")
    b.plot(L, al["f_pend"], color=C2, lw=1.4, ls="--", label=r"pendulum, $f_p$")
    b.set_yscale("log")
    b.set_xlim(cm.L_mating, 150); b.set_ylim(0.008, 0.3)
    b.set_xlabel(r"fall length $L$ (m)")
    b.set_ylabel("natural frequency (Hz)")
    b.text(100, 0.0155, r"yaw, $f_\psi$", color=C1, fontsize=7, ha="center", va="bottom")
    b.text(100, 0.050, r"pendulum, $f_p$", color=C2, fontsize=7, ha="center", va="bottom")
    panel_label(b, "b")
    # (c) static twist
    c_ = ax[2]
    c_.plot(L, al["psi0_deg"], color=C1, lw=1.4, label=r"rope-torque twist $\psi_0$")
    c_.axhline(1.0, color=C2, lw=1.0, ls=":", label="mating tolerance")
    c_.plot([cm.L_mating], [al["psi0_deg"][0]], marker="o", color=C1, ms=4, ls="none")
    c_.annotate("mating", xy=(cm.L_mating, al["psi0_deg"][0]), xytext=(30, 0.15), fontsize=7, color=INK2)
    c_.set_xlim(cm.L_mating, 150); c_.set_ylim(0, 3.5)
    c_.set_xlabel(r"fall length $L$ (m)")
    c_.set_ylabel(r"$\psi_0$ (deg)")
    c_.legend(loc="upper left", fontsize=7)
    panel_label(c_, "c")
    fig.tight_layout(w_pad=1.6)
    save(fig, "Fig2_suspension")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 3
def fig3():
    import wind_tunnel_data as wt
    from aero_models import MeasuredBox
    s2 = R("s2_aero_bem")
    s3 = R("s3_statics")
    CK = s2["CK"]
    ck, ms, env = s3["CK"], s3["max_slope"], s3["envelope"]
    fits = ("box",) + tuple(f"box, K={K}" for K in (4, 5, 6, 7) if K != wt.K_NOMINAL)
    fig, ax = plt.subplots(1, 2, figsize=(cm.W2, 3.45), gridspec_kw=dict(width_ratios=[1.3, 1.0]))
    a = ax[0]
    rows = [
        ("prolate spheroid (Lamb)", CK["munk_spheroid_own_volume"], None, C1, "o"),
        ("superellipsoid, N = 4 (BEM)", CK["bem_superellipsoid_n4"], None, C1, "o"),
        ("superellipsoid, N = 8 (BEM)", CK["bem_superellipsoid_n8"], None, C1, "o"),
        ("rectangular box (BEM)", CK["bem_box"], None, C1, "o"),
        ("wind along the axis, $C_K$", ck["box"], [e["CK"] for e in env.values()], C2, "s"),
        (rf"steepest slope ({ms['box'][1]:.0f}° off the axis)", ms["box"][0],
         [e["cmax"] for e in env.values()] + [s3["secant"]["min"], s3["secant"]["max"]], C2, "D"),
        (r"steepest slope, axis 1 m downwind", ms["box, x_s=-1 m"][0], None, C2, "D"),
        (r"steepest slope, axis 1 m upwind", ms["box, x_s=+1 m"][0], None, C2, "D"),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, rng, col, mk) in zip(y, rows):
        if rng:
            a.plot([min(rng), max(rng)], [yi, yi], color=col, lw=2.2, solid_capstyle="round", alpha=0.45)
        a.plot([v], [yi], marker=mk, color=col, ms=5.0, mec="white", mew=0.7, ls="none")
        a.text(0.64, yi, f"{v:+.3f}", va="center", ha="left", fontsize=7, color=INK2)
    a.axvline(0, color=INK2, lw=0.6)
    a.set_yticks(y)
    a.set_yticklabels([("PF: " if r[3] == C1 else "SB: ") + r[0].strip() for r in rows], fontsize=7)
    for t_, r_ in zip(a.get_yticklabels(), rows):
        t_.set_color(r_[3])
    a.set_xlim(-0.56, 0.86)
    a.set_xticks([-0.4, 0, 0.4])
    a.set_xlabel(r"aerodynamic stiffness coefficient $c'$")
    a.grid(axis="y", visible=False)
    a.text(0.0, -0.75, r"$\leftarrow$ stabilising   destabilising $\rightarrow$", fontsize=7, color=INK2,
           ha="center", va="center")
    a.set_ylim(-1.1, len(rows) - 0.4)
    panel_label(a, "a", x=-1.25)
    # (b) moment curves and data
    b = ax[1]
    be = np.linspace(0, 90, 361)
    br = np.radians(be)
    b.axhline(0, color=INK2, lw=0.6)
    b.plot(be, 0.5 * CK["bem_box"] * np.sin(2 * br), color=C1, lw=1.4, label="PF, box envelope (Munk)")
    fam = np.array([MeasuredBox(K, sets=sets).c(br) for sets in wt.DATA_CHOICES.values()
                    for K in wt.K_RANGE])
    b.fill_between(be, fam.min(0), fam.max(0), color=C2, alpha=0.22, lw=0)
    b.plot(be, MeasuredBox().c(br), color=C2, lw=1.4, label="SB: Eq. (12), 2.5:1 data (band: 16 fits)")
    r = 8.0 / 20.0      # aspect ratio of the 2.5:1 data
    b.plot(be, 0.09 * (1 - r ** 2) * np.sin(2 * br) - 0.04 * r * np.sin(4 * br), color=INK2, lw=0.9,
           ls="--", label="Greenwell fit, $L_n/W_n$ = 2.5")
    for nm, mk, col, mf, lab in (("container 1", "s", C2, C2, "container, $L_n/W_n$ = 2.5"),
                                 ("smooth box 1", "s", C2, "white", "smooth box, $L_n/W_n$ = 2.5"),
                                 ("smooth box 3", "^", C3, "white", "smooth box, $L_n/W_n$ = 1"),
                                 ("smooth box 2", "v", C5, "white", "smooth box, $L_n/W_n$ = 5")):
        bb, cc = wt.corrected(nm)
        b.plot(bb, cc, ls="none", marker=mk, ms=3.8, color=col, mfc=mf, mec=col, mew=0.8, label=lab)
    unc = ("container 1 uncorrected",)
    bb, cc = wt.corrected(unc[0], sets=unc)
    b.plot(np.abs(bb), np.sign(bb + 1e-9) * cc, ls="none", marker="D", ms=2.6, color=INK2, mfc="none",
           mew=0.6, label=r"container, uncorrected ($-\beta$ mirrored)")
    b.set_xlim(0, 90); b.set_xticks([0, 30, 60, 90])
    b.set_xlabel(r"incidence $\beta$ (deg)")
    b.set_ylabel(r"$M_a/(q A_s L_n)$")
    b.set_ylim(-0.13, 0.27)
    panel_label(b, "b")
    h_, l_ = b.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=1.0)
    save(fig, "Fig3_aero_coefficients")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 4
def fig4():
    s3 = R("s3_statics")
    al = s3["along_lift"]
    L = np.array(al["L"])
    z = np.array(al["z_payload"])
    fig, ax = plt.subplots(1, 2, figsize=(cm.W2, 3.0))
    a = ax[0]
    a.fill_between(L, al["box envelope min"], np.maximum(al["box envelope max"], al["box secant max"]),
                   color=C2, alpha=0.22, lw=0)
    a.plot(L, al["box"], color=C2, lw=1.4, ls="--",
           label=rf"SB, wind {s3['max_slope']['box'][1]:.0f}° off the axis")
    a.plot(L, al["box, x_s=-1 m"], color=C2, lw=1.0, ls=":", label=r"SB, axis 1 m downwind")
    a.plot(L, al["Munk (spheroid)"], color=C3, lw=1.2, ls="-.", label="PF, spheroid")
    a.plot(L, al["Munk (BEM box)"], color=C1, lw=1.5, label="PF, box envelope")
    for Uh in (10.0, 15.0):
        Uz = Uh * (z / cm.z_hub) ** cm.alpha_shear
        a.plot(L, Uz, color=INK, lw=0.9)
        a.text(cm.L_mating + 2, Uz[0] - 0.7, rf"$U_{{hub}}$ = {Uh:.0f} m/s", ha="left", va="top", fontsize=7,
               color=INK)
    a.set_xlim(cm.L_mating, 150); a.set_ylim(0, 50)
    a.set_xlabel(r"fall length $L$ (m)  [mating $\rightarrow$ lift-off]")
    a.set_ylabel(r"critical wind speed $U_{div}$ (m/s)")
    a.plot([], [], color=INK, lw=0.9, label="mean wind at payload height")
    a.legend(loc="upper center", fontsize=7, ncol=2, bbox_to_anchor=(0.5, -0.22))
    sec = a.secondary_xaxis("top", functions=(lambda x: cm.z_payload(x), lambda x: cm.z_payload(x)))
    sec.set_xlabel("payload height above MSL (m)", fontsize=7)
    sec.tick_params(labelsize=6.5)
    panel_label(a, "a", y=1.12)
    # (b) heading dependence
    b = ax[1]
    hd = s3["heading"]
    th = np.array(hd["theta_deg"])
    b.plot(th, np.array(hd["Munk (BEM box)"]), color=C1, lw=1.5, label="PF (Munk)")
    b.fill_between(th, hd["box band min"], hd["box band max"], color=C2, alpha=0.18, lw=0)
    b.plot(th, np.array(hd["box"]), color=C2, lw=1.4, ls="--", label="SB, centred axis")
    b.plot(th, np.array(hd["box, x_s=+1 m"]), color=C2, lw=1.0, ls=":",
           label=r"SB, axis 1 m towards end A ($x_s$ = +1 m)")
    b.plot(th, np.array(hd["box, Eq. (12)"]), color=INK2, lw=0.8, ls=(0, (4, 2)), label="Greenwell fit")
    b.axhline(0, color=INK2, lw=0.6)
    b.text(90, 0.36, r"destabilising $\uparrow$", ha="center", va="bottom", fontsize=7, color=INK2)
    b.text(90, -0.58, r"stabilising $\downarrow$", ha="center", va="top", fontsize=7, color=INK2)
    b.set_xlim(0, 180); b.set_xticks([0, 30, 45, 60, 90, 120, 135, 150, 180])
    b.set_ylim(-0.75, 0.6)
    b.set_xlabel(r"mean wind direction relative to payload axis $\theta$ (deg)")
    b.set_ylabel(r"$c'(-\theta)$")
    b.legend(loc="upper center", fontsize=7, ncol=2, bbox_to_anchor=(0.5, -0.22))
    panel_label(b, "b", y=1.12)
    fig.tight_layout(w_pad=1.6)
    save(fig, "Fig4_divergence_map")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 5
def fig5():
    s3 = R("s3_statics")
    u = np.array(s3["u_grid"])
    fig, ax = plt.subplots(1, 2, figsize=(cm.W2, 2.6))
    th_box = s3["branches"]["box | L=100"]["theta_deg"]
    for a, key, title, lab, ylim in (
            (ax[0], "Munk (BEM box) | L=100", "PF, wind along the axis", "a", (-2, 92)),
            (ax[1], "box | L=100", rf"SB, wind {abs(th_box):.1f}° off the axis", "b", (-42, 30))):
        br = s3["branches"][key]
        for arr, mk, col, msz in (("perfect", "o", C1, 1.6), ("imperfect", "s", C2, 1.4)):
            uu = np.array([p[0] for p in br[arr]], float)
            pp = np.array([p[1] for p in br[arr]], float)
            st = np.array([p[2] for p in br[arr]], bool)
            sel = (pp >= ylim[0]) & (pp <= ylim[1])
            a.plot(uu[sel & st], pp[sel & st], ls="none", marker=mk, ms=msz, color=col)
            a.plot(uu[sel & ~st], pp[sel & ~st], ls="none", marker=mk, ms=1.0, color=col, alpha=0.35)
        amp = np.array([np.nan if v is None else v for v in br["amplification_linear"]], float)
        a.plot(u, amp, color=INK2, lw=0.9, ls="--")
        for sgn in (1, -1):
            a.axhline(sgn * 1.0, color=INK2, lw=0.6, ls=":")
        a.set_xlim(0, 1.6); a.set_ylim(*ylim)
        a.set_xlabel(r"$U/U_{div}$")
        a.set_title(title, fontsize=7.5, color=INK)
        panel_label(a, lab)
    ax[0].set_ylabel(r"equilibrium yaw $\psi_{eq}$ (deg)")
    ax[0].text(0.22, 18, r"linear amplification" "\n" r"$\psi_0/(1-U^2/U_{div}^2)$", fontsize=7,
               color=INK2)
    ax[0].annotate("", xy=(0.93, 10), xytext=(0.55, 17), arrowprops=dict(arrowstyle="->", color=INK2, lw=0.6))
    ax[0].text(1.2, 76, r"$\cos\psi^\star=(U_{div}/U)^2$", fontsize=7, color=C1)
    al = np.array(s3["branches"]["box aligned | L=100"]["primary"], float)
    ax[1].plot(u, al, color=C3, lw=1.1, ls="-.")
    ax[1].annotate("wind along the axis, with rope torque:\ntwist reduced (weathervane)", xy=(0.45, 1.6),
                   xytext=(0.08, -16), fontsize=7, color=C3,
                   arrowprops=dict(arrowstyle="->", color=C3, lw=0.6))
    handles = [Line2D([], [], color=C1, marker="o", ls="none", ms=4, label=r"no bias ($M_r$ = 0), stable"),
               Line2D([], [], color=C1, marker="o", ls="none", ms=4, alpha=0.35, label="no bias, unstable"),
               Line2D([], [], color=C2, marker="s", ls="none", ms=4, label=r"with rope torque, stable"),
               Line2D([], [], color=C2, marker="s", ls="none", ms=4, alpha=0.35, label="with rope torque, unstable"),
               Line2D([], [], color=INK2, ls=":", lw=0.8, label="mating tolerance (±1°)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=1.0)
    save(fig, "Fig6_equilibria")
    plt.close(fig)



# ------------------------------------------------------------------ Fig. 5
def fig5c():
    """Connection stiffness and aerodynamic slope: divergence and tolerance thresholds."""
    from aero_models import U_div, max_slope, MeasuredBox
    cb = R("s3b_connection")
    s2 = R("s2_aero_bem")
    CK = s2["CK"]["bem_box"]
    cmax = max_slope(MeasuredBox())[0]
    fig, ax = plt.subplots(1, 2, figsize=(cm.W2, 3.35))
    a = ax[0]
    r = np.logspace(np.log10(0.05), 2, 200)
    fac = np.sqrt(r / (1 + r))
    tw = [v["mating"]["r"] for v in cb["twin_hook"].values()]
    a.axvspan(min(tw), max(tw), color=GRID, alpha=0.8, lw=0)
    a.text(np.sqrt(min(tw) * max(tw)), 41.5, "twin-hook slings\n(mating)", fontsize=7, color=INK2,
           ha="center", va="top")
    for L, ls, nm in ((cm.L_mating, "-", "mating"), (cm.L_liftoff, "--", "lift-off")):
        k = cm.suspension(L).k_psi
        a.plot(r, U_div(k, CK) * fac, color=C1, ls=ls, lw=1.3, label=rf"$U_{{div}}$, PF, {nm}")
        a.plot(r, U_div(k, cmax) * fac, color=C2, ls=ls, lw=1.3, label=rf"$U_{{div}}$, SB, {nm}")
    ut = cb["U_tol_vs_r"]
    rr = np.array(ut["r"])
    a.plot(rr, ut["mating|munk|TI=0.06"], color=C1, ls=":", lw=1.4, marker="o", ms=2.5,
           label=r"$U_{tol}$ (expected max. 1°), PF")
    a.plot(rr, ut["mating|box|TI=0.06"], color=C2, ls=":", lw=1.4, marker="s", ms=2.5,
           label=r"$U_{tol}$ (expected max. 1°), SB")
    a.set_xscale("log")
    a.set_xlim(0.05, 100); a.set_ylim(0, 42)
    a.set_xlabel(r"connection-to-falls stiffness ratio $k_c/k_\psi$")
    a.set_ylabel("wind speed at the payload (m/s)")
    a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    panel_label(a, "a")
    b = ax[1]
    mp = cb["map_mating"]
    cp = np.array(mp["cprime"])
    rm = list(mp["r"])
    Ut = np.array(mp["U_tol"])
    k = cm.suspension(cm.L_mating).k_psi
    cpf = np.linspace(0.1, 1.0, 200)
    for j, (rv, col) in enumerate(((np.inf, C1), (5.0, C3), (1.0, C4), (0.2, C5))):
        f_ = 1.0 if np.isinf(rv) else np.sqrt(rv / (1 + rv))
        lab = r"rigid connection" if np.isinf(rv) else rf"$k_c/k_\psi$ = {rv:g}"
        b.plot(cpf, np.sqrt(2 * k / (cm.rho_air * cm.A_side * cm.L_n * cpf)) * f_, color=col, lw=1.3,
               label=rf"$U_{{div}}$, {lab}")
    for rv, col in ((100.0, C1), (1.0, C4)):
        jj = rm.index(rv)
        b.plot(cp, Ut[:, jj], color=col, ls=":", lw=1.4, marker="o", ms=2.3,
               label=(r"$U_{tol}$, rigid connection" if rv == 100.0 else rf"$U_{{tol}}$, $k_c/k_\psi$ = {rv:g}"))
    b.axvspan(0.24, 0.34, color=C2, alpha=0.15, lw=0)
    b.text(0.29, 57, "SB", fontsize=7, color=C2, ha="center", va="center")
    for x, t in ((0.259, "PF, spheroid"), (CK, "PF, box envelope")):
        b.axvline(x, color=INK2, lw=0.6, ls="--")
        b.text(x + 0.012, 50.5 if t == "PF, spheroid" else 54, t, fontsize=7, color=INK2)
    b.set_xlim(0.1, 1.0); b.set_ylim(0, 60)
    b.set_xlabel(r"aerodynamic slope $c'$")
    b.set_ylabel(r"wind speed at mating (m/s)")
    b.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    panel_label(b, "b")
    fig.tight_layout(w_pad=1.2)
    save(fig, "Fig5_connection")
    plt.close(fig)

# ------------------------------------------------------------------ Fig. 8
def fig7():
    v = R("s4_vessel")
    d5 = R("s5_dynamics")
    w = np.array(v["omega"])
    rao = np.array(v["rao_abs"])
    tip = np.array(v["tip_abs"])
    hd = [round(h) for h in v["headings_deg"]]
    fig = plt.figure(figsize=(cm.W2, 8.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15])
    ax = [fig.add_subplot(gs[r_, c_]) for r_ in range(3) for c_ in range(2)]
    j = hd.index(150)
    S = np.array(v["S_wave"])
    for a in ax[:3]:
        a.fill_between(w, 0, S / S.max(), color=GRID, alpha=0.7, lw=0, transform=a.get_xaxis_transform())
    a = ax[0]
    for k_, hh in enumerate((180.0, 150.0, 120.0)):
        jj = hd.index(round(hh))
        a.plot(w, rao[:, jj, 2], color=cm.SERIES[k_], ls=cm.LS[k_], lw=1.2, label=f"{hh:.0f}°")
    a.set_ylabel("heave RAO (m/m)")
    a.legend(title="wave heading", fontsize=7, title_fontsize=7, loc="upper right")
    panel_label(a, "a")
    # (b, c) one-way versus two-way coupling with the suspended load, heading 120 deg
    j2 = hd.index(120)
    cpl = v["coupled"]
    cases = [("one-way", None, INK2, "-", 1.0)] + [
        (rf"two-way, {int(Lk)} m", Lk, col, ls, 1.2)
        for Lk, col, ls in ((str(int(cm.L_mating)), C2, "--"), ("100", C3, "-."))]
    a = ax[1]
    for nm, Lk, col, ls, lw in cases:
        R_ = rao if Lk is None else np.abs(np.array(cpl[Lk]["rao_re"]) + 1j * np.array(cpl[Lk]["rao_im"]))
        a.plot(w, np.degrees(R_[:, j2, 3]), color=col, ls=ls, lw=lw, label=nm)
    a.set_ylabel("roll RAO (deg/m)")
    a.legend(fontsize=7, loc="upper right", title=r"120°, fall length", title_fontsize=7, framealpha=0.6)
    panel_label(a, "b")
    a = ax[2]
    for nm, Lk, col, ls, lw in cases:
        T_ = tip if Lk is None else np.abs(np.array(cpl[Lk]["tip_re"]) + 1j * np.array(cpl[Lk]["tip_im"]))
        a.plot(w, np.hypot(T_[:, j2, 0], T_[:, j2, 1]), color=col, ls=ls, lw=lw, label=nm)
    a.set_ylabel("boom-tip horizontal RAO (m/m)")
    a.legend(fontsize=7, loc="upper right", title=r"120°, fall length", title_fontsize=7, framealpha=0.6)
    panel_label(a, "c")
    for a in ax[:3]:
        a.set_xlim(0.15, 1.5)
        a.set_xlabel(r"$\omega$ (rad/s)")
        a.set_ylim(bottom=0)
    # (d) transfer functions at mating
    a = ax[3]
    tf = d5["transfer"]
    f = np.array(tf["f"])
    a.axvspan(1 / 12, 1 / 5, color=GRID, alpha=0.7, lw=0)
    a.loglog(f, tf["mating|munk|U=12.0|vessel"], color=C1, lw=1.3, label=r"$\psi/\psi_v$, PF")
    a.loglog(f, tf["mating|box|U=12.0|vessel"], color=C2, lw=1.2, ls="--", label=r"$\psi/\psi_v$, SB")
    a.loglog(f, tf["mating|munk|U=12.0|wind"], color=C3, lw=1.2, ls="-.", label=r"$\psi/\theta_w$, PF")
    a.set_xlim(1e-3, 0.5); a.set_ylim(1e-3, 1e2)
    a.set_xlabel("frequency (Hz)")
    a.set_ylabel("gain (–)")
    a.legend(fontsize=7, loc="lower left")
    a.text(0.115, 30, "waves", fontsize=7, color=INK2, ha="center")
    panel_label(a, "d")
    # (e) swell: increase of sigma_psi versus the swell peak period (mating, 8 m/s, Hs = 2 m)
    a = ax[4]
    sw = R("s5d_swell")["Tp_sweep"]
    Tps = sorted({float(k.split("Tp=")[1]) for k in sw})
    for k_, (mn, nm) in enumerate((("munk", "PF"), ("box", "SB"))):
        col = cm.SERIES[k_]
        for hd_, key, ls, mk, lab in ((120.0, "all", "-", "o", "120°"),
                                      (120.0, "cross", "--", "s", "120°, transverse only"),
                                      (90.0, "all", ":", "^", "90°")):
            y = [sw[f"{mn}|hd={hd_}|Tp={T}"][key][0] for T in Tps]
            e = [sw[f"{mn}|hd={hd_}|Tp={T}"][key][1] for T in Tps]
            a.errorbar(Tps, y, yerr=e, color=col, ls=ls, marker=mk, ms=3.6, mfc="white" if key == "cross" else col,
                       lw=1.2, elinewidth=0.6, capsize=1.5, label=f"{nm}, {lab}")
    for Tm, lab in ((18.6, "coupled roll–\npendulum mode"), (11.3, "pitch–\npendulum")):
        a.axvline(Tm, color=INK2, lw=0.6, ls=(0, (2, 2)))
        a.text(Tm + 0.25, 118, lab, fontsize=7, color=INK2, va="top")
    a.axhline(0, color=INK2, lw=0.6)
    a.set_xlim(10.5, 25.5); a.set_ylim(-20, 125)
    a.set_xlabel(r"swell peak period $T_p$ (s)")
    a.set_ylabel(r"change of $\sigma_\psi$ (%)")
    a.legend(fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.17))
    panel_label(a, "e")
    # (f) slow heading variations of the vessel: tolerance speed at mating versus the spectral
    #     density of the heading at the yaw frequency (only this value matters for the resonance)
    a = ax[5]
    import s5_dynamics as d_
    hn = R("s5c_operability")["heading_noise"]
    ex = R("s5c_operability")["exceedance"]
    fpsi = cm.suspension(cm.L_mating).f_psi
    Sdeg = lambda sh_, fc_: float(d_.heading_spectrum(fpsi, sh_, fc_) * np.degrees(1.0) ** 2)
    for k_, (mn, nm) in enumerate((("munk", "PF"), ("box", "SB"))):
        col = cm.SERIES[k_]
        for fc, ls in ((0.01, ":"), (0.02, "-"), (0.05, "--")):
            keys = sorted([k for k in hn if k.startswith(f"U_tol_spectral|{mn}|") and k.endswith(f"fc={fc}")],
                          key=lambda k: float(k.split("sigma_h=")[1].split("|")[0]))
            xs = [Sdeg(float(k.split("sigma_h=")[1].split("|")[0]), fc) for k in keys]
            # U_tol below the first grid speed (0.25 m/s) is not resolved: the curve ends there
            yv = [hn[k] if (hn[k] is not None and hn[k] > 0.25 + 1e-9) else np.nan for k in keys]
            a.plot(xs, yv, color=col, ls=ls, lw=1.2, label=rf"{nm}, spectral, $f_c$ = {fc:g} Hz")
        Ut = ex[f"{mn}|TI=0.06"]["U_tol"]
        pts = [(0.0, Ut["P|1.0|10%"], Ut["P|1.0|10%|range"], False)]
        for sh_ in (0.02, 0.04, 0.05):
            key = f"td|{mn}|sigma_h={sh_}|fc=0.02"
            if key not in hn:
                continue
            r_ = hn[key]
            censored = r_["P"][0] >= 0.10 - r_["hw"][0]      # not resolved at the lowest wind speed
            pts.append((Sdeg(sh_, 0.02), r_["U_tol"], r_["U_tol_range"], censored))
        for x_, y_, rg, cen in pts:
            if y_ is None:
                y_ = 0.0
            lo = y_ - (rg[0] if rg[0] is not None else 0.0)
            hi = (rg[1] if rg[1] is not None else y_) - y_
            if cen:
                lo = y_
            a.errorbar([x_ + (k_ - 0.5) * 0.0005], [y_], yerr=[[lo], [hi]], color=col, marker="D", ms=4.0,
                       mfc="white", mew=1.0, capsize=2, lw=0.9, ls="none")
    a.plot([], [], ls="none", marker="D", ms=4.0, mfc="white", color=INK2, label=r"time domain, $f_c$ = 0.02 Hz")
    a.set_xlim(-0.0005, 0.025); a.set_ylim(0, 7)
    a.set_xlabel(r"heading spectral density at the yaw frequency $S_h(f_\psi)$ (deg$^2$/Hz)")
    a.set_ylabel(r"$U_{tol}$ at mating (m/s)")
    a.legend(fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.17))
    panel_label(a, "f")
    fig.tight_layout(w_pad=1.5, h_pad=1.2)
    save(fig, "Fig8_vessel")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 7
def fig6():
    d5 = R("s5_dynamics")
    resp = d5["response"]
    ext = d5["extremes"]
    fig, axs = plt.subplots(2, 2, figsize=(cm.W2, 6.1))
    ax = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]
    for a, mname, lab, title in ((ax[0], "munk", "a", "PF, wind along the axis"),
                                 (ax[1], "box", "b", f"SB, wind {abs(d5['box_theta0_deg']):.0f}° off the axis")):
        for k_, zeta in enumerate(cm.zeta_values):
            r = resp[f"mating|{mname}|TI=0.06|zeta={zeta}"]
            c = np.array(r["curve"])
            a.plot(c[:, 0], c[:, 1], color=cm.SERIES[k_], ls=cm.LS[k_], lw=1.3)
            for p in r["points"]:
                a.errorbar(p["u"], p["std"][0], yerr=p["std"][1], color=cm.SERIES[k_], marker=cm.MK[k_],
                           ms=3.8, mfc="white", mew=0.9, capsize=1.8, lw=0.8, ls="none")
            if k_ == 1:
                a.plot(c[:, 0], c[:, 2], color=INK2, lw=0.9, ls=":")
        rl = resp[f"liftoff|{mname}|TI=0.06|zeta=0.01"]
        cl = np.array(rl["curve"])
        a.plot(cl[:, 0], cl[:, 1], color=INK, lw=0.9, ls=(0, (5, 1, 1, 1)))
        for key, mk in (("long", "x"), ("liftoff", "+")):
            for p in resp[f"{key}|{mname}|TI=0.06|zeta=0.01"]["points"]:
                a.plot(p["u"], p["std"][0], marker=mk, color=INK, ms=4.5, ls="none", mew=0.9)
        a.axhline(1.0, color=INK2, lw=0.8, ls=":")
        a.text(0.02, 1.15, "1°", fontsize=7, color=INK2)
        a.set_yscale("log")
        a.set_xlim(0, 1.0); a.set_ylim(0.01, 60)
        a.set_xlabel(r"$U/U_{div}$")
        a.set_title(title, fontsize=7.0, loc="right")
        panel_label(a, lab)
    ax[0].set_ylabel(r"yaw standard deviation $\sigma_\psi$ (deg)")
    ha = [Line2D([], [], color=cm.SERIES[k_], ls=cm.LS[k_], lw=1.3, marker=cm.MK[k_], ms=3.8, mfc="white",
                 mew=0.9, label=rf"$\zeta_s$ = {zeta}, $z$ > 60 m") for k_, zeta in enumerate(cm.zeta_values)]
    ha += [Line2D([], [], color=INK2, lw=0.9, ls=":", label="quasi-static part"),
           Line2D([], [], color=INK, lw=0.9, ls=(0, (5, 1, 1, 1)), label=rf"$\zeta_s$ = 0.01, lift-off ($z$ = 13 m)")]
    ax[0].legend(handles=ha, loc="lower right", fontsize=7)
    hh = [Line2D([], [], marker="o", color=INK2, mfc="white", ls="none",
                 label=rf"time domain, $L$ = {cm.L_mating:.0f} m (marker of $\zeta_s$)"),
          Line2D([], [], marker="x", color=INK, ls="none", label=r"time domain, $L$ = 100 m"),
          Line2D([], [], marker="+", color=INK, ls="none", label=r"time domain, $L$ = 150 m")]
    ax[1].legend(handles=hh, loc="lower right", fontsize=7)
    # (c) physical wind at mating: standard deviation and expected 20-min maximum
    a = ax[2]
    for k_, (mname, nm) in enumerate((("munk", "PF"), ("box", "SB"))):
        for TI, ls in ((0.06, "-"), (0.12, "--")):
            r = resp[f"mating|{mname}|TI={TI}|zeta=0.01"]
            c = np.array(r["curve"])
            U = c[:, 0] * r["U_div"]
            a.plot(U, c[:, 1], color=cm.SERIES[k_], ls=ls, lw=1.3, label=rf"{nm}, $\sigma_\psi$, TI = {TI:.2f}")
        e = ext[f"mating|{mname}|TI=0.06|ctrl=False"]
        a.plot(e["U"], e["expected_max"], color=cm.SERIES[k_], ls=":", lw=1.1,
               label=rf"{nm}, expected max., TI = 0.06")
    a.axhline(1.0, color=INK2, lw=0.8, ls=":", label="mating tolerance (1°)")
    a.set_yscale("log")
    a.set_xlim(0, 20); a.set_ylim(0.01, 60)
    a.set_xlabel(r"mean wind at hub height $U$ (m/s)")
    a.set_title(rf"mating ($L$ = {cm.L_mating:.0f} m), $\zeta_s$ = 0.01", fontsize=7.0, loc="right")
    a.set_ylabel(r"$\sigma_\psi$; expected largest $|\psi|$ (deg)")
    a.legend(loc="upper center", fontsize=7, ncol=2, bbox_to_anchor=(0.5, -0.17))
    panel_label(a, "c")
    # (d) probability that the largest |psi| in 20 min exceeds the tolerance (time domain)
    a = ax[3]
    op = R("s5c_operability")["exceedance"]
    for k_, (mname, nm) in enumerate((("munk", "PF"), ("box", "SB"))):
        rows = op[f"{mname}|TI=0.06"]["rows"]
        U = [r_["U"] for r_ in rows]
        for tol, ls, mk in (("0.5", "--", "v"), ("1.0", "-", "o"), ("2.0", ":", "^")):
            P = np.array([r_[f"P|{tol}"][0] for r_ in rows])
            E = np.array([r_[f"P|{tol}"][1] for r_ in rows])
            a.errorbar(U, P, yerr=E, color=cm.SERIES[k_], ls=ls, marker=mk, ms=3.0, lw=1.1, capsize=1.5,
                       mfc="white", label=rf"{nm}, $\psi_{{tol}}$ = {float(tol):g}°")
    a.axhline(0.1, color=INK2, lw=0.6, ls=(0, (2, 2)))
    a.text(2.2, 0.12, "10 %", fontsize=7, color=INK2, ha="left")
    a.set_xlim(2, 14); a.set_ylim(-0.02, 1.02)
    a.set_xlabel(r"mean wind at hub height $U$ (m/s)")
    a.set_ylabel(r"$P\{\max|\psi| > \psi_{tol}$ in 20 min$\}$")
    a.set_title("mating, TI = 0.06, time domain", fontsize=7.0, loc="right")
    a.legend(loc="upper center", fontsize=7, ncol=2, bbox_to_anchor=(0.5, -0.17))
    panel_label(a, "d")
    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    fig.subplots_adjust(bottom=0.14)
    save(fig, "Fig7_turbulent_response")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 8
def fig8():
    s6 = R("s6_control")
    th = s6["threshold"]
    kp = np.array(th["kp"])
    fig, ax = plt.subplots(1, 3, figsize=(cm.W2, 3.2))
    a = ax[0]
    for k_, L in enumerate((int(cm.L_mating), 100)):
        a.plot(kp[1:], np.array(th[f"L={L}|closed_form"])[1:], color=cm.SERIES[k_], lw=1.4,
               label=rf"closed form, $L$ = {L} m")
        for j, (kd, mk, ms_, mf) in enumerate(((0.0, "o", 6.0, "white"), (6e7, "s", 2.6, cm.SERIES[k_]))):
            vals = np.array(th[f"L={L}|kd={kd:g}"])[1::3]
            a.plot(kp[1::3], vals, ls="none", marker=mk, ms=ms_, mfc=mf, mec=cm.SERIES[k_], mew=0.8,
                   label=None)
    a.plot([], [], ls="none", marker="o", ms=6.0, mfc="white", mec=INK2, mew=0.8, label=r"eigenvalues, $k_d$ = 0")
    a.plot([], [], ls="none", marker="s", ms=2.6, mfc=INK2, mec=INK2, mew=0.8,
           label=r"eigenvalues, $k_d$ = 6$\times$10$^7$ N m s/rad")
    a.set_xscale("log")
    a.set_xlim(1e4, 1e7); a.set_ylim(0, 100)
    a.set_xlabel(r"proportional gain $k_p$ (N m/rad)")
    a.set_ylabel(r"closed-loop $U_{div,cl}$ (m/s)")
    a.legend(fontsize=7, loc="upper left")
    panel_label(a, "a")
    b = ax[1]
    td = s6["time_domain"]
    Us = [8.0, 12.0, 16.0, 20.0]
    for k_, (mname, nm) in enumerate((("munk", "PF"), ("box", "SB"))):
        for ctrl, ls, mk in ((False, "--", "o"), (True, "-", "s")):
            y = [td[f"{mname}|U={U}|ctrl={ctrl}"]["std"][0] for U in Us]
            e = [td[f"{mname}|U={U}|ctrl={ctrl}"]["std"][1] for U in Us]
            b.errorbar(Us, y, yerr=e, color=cm.SERIES[k_], ls=ls, marker=mk, ms=3.6, lw=1.1, capsize=1.8,
                       mfc="white" if not ctrl else cm.SERIES[k_],
                       label=f"{nm}, {'closed' if ctrl else 'open'} loop")
    b.axhline(1.0, color=INK2, lw=0.8, ls=":")
    b.set_yscale("log")
    b.set_xlim(6, 22); b.set_ylim(0.005, 40)
    b.set_xlabel(r"mean wind $U$ (m/s)")
    b.set_ylabel(r"$\sigma_\psi$ (deg)")
    b.legend(fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.27))
    panel_label(b, "b")
    # (c) critical actuator lag and delay margin versus the gains (mating, 12 m/s)
    c = ax[2]
    mg = R("s6b_tuggers")["margins"]
    kds = [1e6, 2e6, 3e6, 6e6, 12e6]
    for k_, kp_ in enumerate((5e5, 1e6, 2e6, 4e6)):
        tc = [mg[f"mating|U=12.0|kp={kp_:g}|kd={kd:g}"]["tau_crit"] for kd in kds]
        dm = [mg[f"mating|U=12.0|kp={kp_:g}|kd={kd:g}"]["delay_margin"] for kd in kds]
        tc = [np.nan if not np.isfinite(x) else x for x in tc]
        c.plot(kds, tc, color=cm.SERIES[k_], lw=1.2, marker="o", ms=2.8, label=rf"$k_p$ = {kp_/1e6:g}$\times$10$^6$")
        c.plot(kds, dm, color=cm.SERIES[k_], lw=1.0, ls="--", marker="s", ms=2.4, mfc="white")
    c.plot([6e6], [mg["mating|U=12.0|kp=2e+06|kd=6e+06"]["tau_crit"]], marker="*", ms=8, color=INK, ls="none")
    c.plot([], [], color=INK2, lw=1.2, label="critical first-order lag")
    c.plot([], [], color=INK2, lw=1.0, ls="--", label="delay margin")
    c.plot([], [], marker="*", ms=7, color=INK, ls="none", label="baseline gains")
    c.set_xscale("log")
    c.set_yscale("log")
    c.set_xlim(8e5, 1.5e7); c.set_ylim(0.2, 30)
    c.set_xlabel(r"derivative gain $k_d$ (N m s/rad)")
    c.set_ylabel("lag or delay (s)")
    c.legend(fontsize=7, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.27))
    panel_label(c, "c")
    fig.tight_layout(w_pad=1.2)
    fig.subplots_adjust(bottom=0.36)
    save(fig, "Fig9_control")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 9
def fig9():
    s7 = R("s7_verify_6dof")
    s2 = R("s2_aero_bem")
    fig, ax = plt.subplots(1, 3, figsize=(cm.W2, 2.3), gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    a = ax[0]
    t = np.array(s7["turbulent"]["t"])
    a.plot(t, s7["turbulent"]["psi_6dof"], color=C1, lw=1.6, label="6-DOF rigid-body model")
    a.plot(t, s7["turbulent"]["psi_red"], color=C2, lw=0.9, ls="--", label="reduced yaw model")
    a.set_xlim(0, 1500)
    a.set_xlabel("time (s)")
    a.set_ylabel(r"$\psi$ (deg)")
    a.legend(fontsize=7, loc="upper left", ncol=1)
    a.set_ylim(-6, 22)
    panel_label(a, "a", x=-0.1)
    b = ax[1]
    sp = s2["spheroid"]
    nf = [r["nf"] for r in sp]
    b.plot(nf, [r["k1"] for r in sp], marker="o", color=C1, ms=3.8, mfc="white", label=r"$k_1$ (BEM)")
    b.plot(nf, [r["k2"] for r in sp], marker="s", color=C2, ms=3.8, mfc="white", label=r"$k_2$ (BEM)")
    b.axhline(s2["lamb"]["k1"], color=C1, lw=0.8, ls=":")
    b.axhline(s2["lamb"]["k2"], color=C2, lw=0.8, ls=":")
    b.text(0.97, 0.97, "dotted: Lamb (exact)", fontsize=7, ha="right", va="top", color=INK2,
           transform=b.transAxes)
    b.set_xscale("log")
    b.set_xlabel("panels")
    b.set_ylabel("added-mass coefficient")
    b.set_ylim(0.15, 0.8)
    b.legend(fontsize=7, loc="center right")
    panel_label(b, "b")
    c = ax[2]
    bx = s2["box"]
    c.plot([r["nf"] for r in bx], [r["CK"] for r in bx], marker="o", color=C1, ms=3.8, mfc="white",
           label="box (BEM)")
    c.axhline(s2["box_CK_extrap"], color=C1, lw=0.8, ls=":")
    c.text(260, s2["box_CK_extrap"] - 0.006, "extrapolated", fontsize=7, color=INK2, va="top")
    c.set_xscale("log")
    c.set_xlabel("panels")
    c.set_ylabel(r"potential-flow $C_K$")
    c.set_ylim(0.48, 0.52)
    panel_label(c, "c")
    fig.tight_layout(w_pad=2.0)
    save(fig, "Fig10_verification")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["2", "3", "4", "5", "5c", "6", "7", "8", "9"]
    for w_ in which:
        globals()[f"fig{w_}"]()
        print("fig", w_, "done")
