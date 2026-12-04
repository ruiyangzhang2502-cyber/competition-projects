import numpy as np, pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
df = pd.read_csv("data/processed/A/q4_exposure/q4_exposure.csv")
asg = pd.read_csv("results/A/q5_assignment.csv")
sol = pd.read_csv("results/A/q5_solution.csv")
bnd = gpd.read_file("data/raw/osm/hengzhou_boundary_nominatim.geojson").to_crs("EPSG:32649")

fig, ax = plt.subplots(figsize=(6.8, 5.6))
bnd.boundary.plot(ax=ax, color="black", lw=0.8)
# demand units
ax.scatter(df.center_x, df.center_y, s=1.2, c="#dddddd", zorder=1)
dm = df[df.unit_id.isin(asg.demand_unit_id)]
ax.scatter(dm.center_x, dm.center_y, s=np.sqrt(dm.pop_2020) * 1.8, c=dm.score, cmap="YlOrRd",
           vmin=10, vmax=50, edgecolors="k", linewidths=0.2, zorder=2, label="demand units")
# assignment lines
m = dm.merge(asg, left_on="unit_id", right_on="demand_unit_id")
for _, r in m.iterrows():
    d = sol[sol.depot_id == r.depot_id].iloc[0]
    ax.plot([r.center_x, d.x], [r.center_y, d.y], color="gray", lw=0.25, alpha=0.5, zorder=1)
# depots
ax.scatter(sol.x, sol.y, marker="*", s=320, c="#1f77b4", edgecolors="w", linewidths=0.6, zorder=4, label="supply depot")
for _, r in sol.iterrows():
    ax.annotate(f"{r.depot_id}", (r.x, r.y), textcoords="offset points", xytext=(8, 6), fontsize=8, color="#1f77b4")
ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
ax.set_title("Q5 supply depot siting and allocation (K=5)")
ax.legend(loc="lower right", fontsize=8)
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig("figures/q5_depot_siting.pdf")
plt.savefig("figures/q5_depot_siting.png", dpi=150)
print("saved")
