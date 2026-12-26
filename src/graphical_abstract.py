"""Graphical abstract: configuration + divergence speed along the lift.

Elsevier displays the graphical abstract at 13 cm x 5 cm (96 dpi); the figure is drawn
6.6 in wide, so all text is set at 10.5 pt or more (at least 8 pt at the display size).
The open-loop tolerance speeds are read from the stored results."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as cm
from common import C1, C2, C3, INK, INK2, save
import fig1_schematic as f1s
from fig1_schematic import panel_a

cm.setup_style()
FS_GA = 10.5
s3 = json.load(open(f"{cm.RES}/s3_statics.json"))
cb = json.load(open(f"{cm.RES}/s3b_connection.json"))
ex = json.load(open(f"{cm.RES}/s5c_operability.json"))["exceedance"]
U_tol = [ex[f"{m}|TI=0.06"]["U_tol"]["P|1.0|10%"] for m in ("munk", "box")]
ops = json.load(open(f"{cm.RES}/s5c_operability.json"))
dirs = json.load(open(f"{cm.RES}/s5e_direction.json"))["direction_td"]
U_all = ([v["U_tol"] for v in ops["U_tol_damping"].values()] + [v["U_tol"]["P|1.0|10%"] for v in ex.values()]
         + [v["U_tol"] for v in dirs.values()])          # damping, turbulence and wind direction
U_low, U_high = min(U_all), max(U_all)
al = s3["along_lift"]
L = np.array(al["L"])
z = np.array(al["z_payload"])

fig = plt.figure(figsize=(6.6, 2.64))
# (left) configuration, with a few large labels only
a0 = fig.add_axes([0.0, 0.0, 0.34, 1.0])
panel_a(a0)
keep = {r"crane vessel ($\xi_1 \ldots \xi_6$)": "crane vessel",
        r"falls (rope parts), $n$ = 12": "falls",
        "nacelle (payload)": "nacelle",
        r"wind $U(z)+u(t)$, $v(t)$": "wind"}
for t in list(a0.texts):
    s = t.get_text()
    if s in keep:
        t.set_text(keep[s])
        t.set_fontsize(FS_GA)
        if keep[s] == "crane vessel":
            t.set_position((-22, -20.5))
    else:
        t.remove()
# (right) divergence speed along the lift
a = fig.add_axes([0.43, 0.19, 0.55, 0.69])
fits = [k for k in al if k.startswith("box") and "x_s" not in k and "Eq." not in k and "|" not in k]
band = np.array([al[k] for k in fits])
a.fill_between(L, band.min(0), band.max(0), color=C2, alpha=0.22, lw=0)
a.plot(L, al["box"], color=C2, lw=1.8, ls="--", label="SB (box data)")
a.plot(L, al["Munk (BEM box)"], color=C1, lw=2.0, label="PF (potential flow)")
kc = cb["twin_hook"]["a=0.5|b=2.0|h=8.0"]["k_c"]          # twin-hook slings, k_c/k_psi = 1 at mating
kL = np.array([cm.suspension(x).k_psi for x in L])
a.plot(L, np.array(al["Munk (BEM box)"]) * np.sqrt(kc / (kL + kc)), color=C3, lw=1.7, ls="-.",
       label="PF, twin-hook slings")
Uz = 12.0 * (z / cm.z_hub) ** cm.alpha_shear
a.plot(L, Uz, color=INK, lw=1.2)
a.text(148, 7.2, "wind, 12 m/s at hub height", color=INK, fontsize=FS_GA, ha="right", va="top")
a.set_xlim(cm.L_mating, 150); a.set_ylim(0, 52)
a.set_xticks([13, 50, 100, 150]); a.set_yticks([0, 10, 20, 30, 40])
a.tick_params(labelsize=FS_GA)
a.set_xlabel(r"fall length $L$ (m): mating $\rightarrow$ lift-off", fontsize=FS_GA)
a.set_ylabel(r"$U_{div}$ (m/s)", fontsize=FS_GA)
a.text(0.66, 0.985, r"$U_{div}=\sqrt{2Wr_{eq}^2/(\rho A_s L_n c' L)}$", transform=a.transAxes,
       ha="center", va="top", fontsize=11.5)
a.legend(loc="upper right", bbox_to_anchor=(1.0, 0.80), fontsize=FS_GA, handlelength=2.0, borderpad=0.2,
         labelspacing=0.25, framealpha=0.9)
a.set_title(f"open loop at mating: 1° tolerance lost at {U_low:.1f}–{U_high:.1f} m/s",
            fontsize=FS_GA, pad=5, loc="right")
save(fig, "GraphicalAbstract")
print("ok", U_low, U_high)
