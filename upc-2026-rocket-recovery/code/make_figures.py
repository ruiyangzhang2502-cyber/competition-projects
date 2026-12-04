"""
Generate trajectory / dynamic-pressure / mass figures for the UPC 2026 A paper.

Reads ONLY existing, verified results (unified_run.json, unified_full_run.json)
— no physics is re-computed here; this script only plots the already-produced
station / event / criteria numbers into publication-ready PDFs.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.linewidth": 0.8,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

BASE = "中段以及着陆/unified_run.json"
with open(BASE, encoding="utf-8") as f:
    R = json.load(f)

st = R["stations"]
ev = R["events"]

# ---- build time series from stations + events ---------------------------
# (t, h_km, V_m_s, vt, vr, q_kPa, m_t) ; q in kPa, m in tonnes
rows = []
for k, d in st.items():
    rows.append(dict(
        t=d["t_s"], h=d["h_m"] / 1000.0, V=d["V_m_s"],
        vt=d["vt_m_s"], vr=d["vr_m_s"],
        q=d["q_Pa"] / 1000.0, m=d["m_kg"] / 1000.0, tag=k,
    ))
for e in ev:
    if e["name"] == "initial" or e["name"] == "touchdown":
        continue  # already in stations
    if e["name"] == "mid_ignition":
        vt, vr = e["state"][2], e["state"][3]
        rows.append(dict(t=e["time_s"], h=e["h_m"] / 1000.0,
                         V=np.hypot(vt, vr), vt=vt, vr=vr,
                         q=np.nan, m=e["state"][4] / 1000.0, tag="mid_ignition"))
    elif e["name"] == "mid_shutdown":
        vt, vr = e["state"][2], e["state"][3]
        rows.append(dict(t=e["time_s"], h=e["h_m"] / 1000.0,
                         V=np.hypot(vt, vr), vt=vt, vr=vr,
                         q=np.nan, m=e["state"][4] / 1000.0, tag="mid_shutdown"))
    elif e["name"] == "land_ignition":
        rows.append(dict(t=e["time_s"], h=e["h_m"] / 1000.0,
                         V=np.nan, vt=np.nan, vr=np.nan,
                         q=np.nan, m=np.nan, tag="land_ignition"))

rows.sort(key=lambda r: r["t"])
t = np.array([r["t"] for r in rows])
h = np.array([r["h"] for r in rows])
V = np.array([r["V"] for r in rows])
m = np.array([r["m"] for r in rows])

# phase boundaries (s)
t_mid_ign = 81.00421
t_mid_shut = 111.00421
t_land_ign = 144.54
t_td = 160.334023

# =====================================================================
# Figure 1: trajectory profile (altitude vs time, velocity vs time)
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), constrained_layout=True)

ax = axes[0]
# phase shading
ax.axvspan(0, t_mid_ign, color="tab:blue", alpha=0.07)
ax.axvspan(t_mid_ign, t_mid_shut, color="tab:orange", alpha=0.13)
ax.axvspan(t_mid_shut, t_land_ign, color="tab:blue", alpha=0.07)
ax.axvspan(t_land_ign, t_td, color="tab:green", alpha=0.13)
ax.plot(t, h, "o-", color="k", lw=1.2, ms=3)
ax.set_xlabel("Time $t$ (s)")
ax.set_ylabel("Altitude $h$ (km)")
ax.set_ylim(0, 72)
ax.annotate("P0 coast", xy=(35, 60), fontsize=8, color="tab:blue")
ax.annotate("P1 burn", xy=(96, 48), fontsize=8, color="tab:orange")
ax.annotate("P2 coast", xy=(128, 32), fontsize=8, color="tab:blue")
ax.annotate("P3 landing", xy=(152, 12), fontsize=8, color="tab:green")

ax = axes[1]
ax.plot(t, V, "o-", color="tab:red", lw=1.2, ms=3)
ax.set_xlabel("Time $t$ (s)")
ax.set_ylabel("Speed $V$ (m/s)")
ax.axvspan(0, t_mid_ign, color="tab:blue", alpha=0.07)
ax.axvspan(t_mid_ign, t_mid_shut, color="tab:orange", alpha=0.13)
ax.axvspan(t_mid_shut, t_land_ign, color="tab:blue", alpha=0.07)
ax.axvspan(t_land_ign, t_td, color="tab:green", alpha=0.13)

fig.savefig("figures/fig_trajectory.pdf", bbox_inches="tight")
plt.close(fig)

# =====================================================================
# Figure 2: dynamic pressure vs altitude
# =====================================================================
q_st = [(st[k]["h_m"] / 1000.0, st[k]["q_Pa"] / 1000.0) for k in
        ["70km", "50km", "16km", "11km", "5km", "touchdown"]]
hq = np.array([p[0] for p in q_st])
qq = np.array([p[1] for p in q_st])
# insert the exact peak
hq = np.insert(hq, 4, 7.9446332)
qq = np.insert(qq, 4, 126.94437)
order = np.argsort(hq)  # descending altitude -> ascending for plotting
hq, qq = hq[order], qq[order]

fig, ax = plt.subplots(figsize=(4.2, 3.0), constrained_layout=True)
ax.plot(hq, qq, "o-", color="tab:red", lw=1.3, ms=4)
ax.axvline(150.0, color="gray", ls="--", lw=1)
ax.text(151, 60, "$q_{\\rm lim}=150$ kPa", rotation=90, fontsize=8, color="gray")
ax.plot([7.9446], [126.94], "s", color="k", ms=6)
ax.annotate("$q_{\\max}=126.9$ kPa @ 7.94 km",
            xy=(7.9446, 126.94), xytext=(22, 128),
            fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
ax.set_xlabel("Altitude $h$ (km)")
ax.set_ylabel("Dynamic pressure $q$ (kPa)")
ax.set_ylim(0, 160)
ax.set_xlim(0, 72)
ax.invert_xaxis()
fig.savefig("figures/fig_q_profile.pdf", bbox_inches="tight")
plt.close(fig)

# =====================================================================
# Figure 3: mass / propellant budget vs time
# =====================================================================
fig, ax = plt.subplots(figsize=(4.6, 3.0), constrained_layout=True)
ax.plot(t, m, "o-", color="tab:blue", lw=1.3, ms=4)
ax.axhline(130.0, color="gray", ls="--", lw=1)
ax.text(2, 133, "$m_{\\rm dry}=130$ t", fontsize=8, color="gray")
ax.axhline(159.55, color="gray", ls=":", lw=1)
ax.text(2, 162.5, "touchdown $m=159.5$ t", fontsize=8, color="gray")
ax.annotate("mid burn $-70.36$ t",
            xy=(96, 187), xytext=(60, 210), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.7))
ax.annotate("landing burn $-28.09$ t",
            xy=(152, 172), xytext=(120, 175), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.7))
ax.set_xlabel("Time $t$ (s)")
ax.set_ylabel("Mass $m$ (t)")
ax.set_ylim(120, 270)
fig.savefig("figures/fig_mass_profile.pdf", bbox_inches="tight")
plt.close(fig)

print("figures written:")
print("  figures/fig_trajectory.pdf")
print("  figures/fig_q_profile.pdf")
print("  figures/fig_mass_profile.pdf")
