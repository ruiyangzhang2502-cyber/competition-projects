"""Generate publication figures (PDF) for Q3 and Q4."""
import json
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 150})
EXT = [270000, 361000, 2485000, 2562000]
BND = gpd.read_file("data/raw/osm/hengzhou_boundary_nominatim.geojson").to_crs("EPSG:32649")

# ---------- load rasters ----------
def read_ds(path, out_shape=(1540, 1820)):
    with rasterio.open(path) as ds:
        a = ds.read(1, out_shape=out_shape, resampling=Resampling.average)
    return a

prob = read_ds("data/processed/A/q3/q3_prob_map.tif")
cls = read_ds("data/processed/A/q3/q3_inundation_map.tif")

# S2 RGB composite (B04=R, B03=G, B02=B) from 49QCF for the eastern part
def s2_stretch():
    r = read_ds("data/raw/s2_20260713/49QCF_20260713T031521.tif", (1540, 1820))
    with rasterio.open("data/raw/s2_20260713/49QCF_20260713T031521.tif") as ds:
        bands = ds.read([3, 2, 1], out_shape=(1540, 1820), resampling=Resampling.average).astype(np.float32)
    rgb = np.stack(bands, -1) / 10000.0
    return np.clip(rgb * 2.5, 0, 1)

rgb = s2_stretch()

# S1 dB
def s1_db():
    with rasterio.open("data/raw/s1_20260716/S1D_IW_GRDH_1SDV_20260716T104923_20260716T104948_003698_0069DD.tif") as ds:
        vv = ds.read(1, out_shape=(1540, 1820), resampling=Resampling.average)
    db = np.where(np.isfinite(vv) & (vv > 0), 10 * np.log10(vv + 1e-9), np.nan)
    return db

db = s1_db()

# ---------- Fig 1: Q3 four-panel ----------
fig, axes = plt.subplots(2, 2, figsize=(10, 8.6))
ax = axes[0, 0]
ax.imshow(rgb, extent=EXT, origin="upper")
BND.boundary.plot(ax=ax, color="red", lw=0.8)
ax.set_title("(a) Sentinel-2 L2A 2026-07-13 (tile 49QCF, RGB)")
ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")

ax = axes[0, 1]
im = ax.imshow(db, extent=EXT, origin="upper", cmap="gray", vmin=-25, vmax=0)
plt.colorbar(im, ax=ax, shrink=0.75, label="VV (dB)")
BND.boundary.plot(ax=ax, color="red", lw=0.8)
ax.set_title("(b) Sentinel-1 RTC VV 2026-07-16")
ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")

ax = axes[1, 0]
im = ax.imshow(prob, extent=EXT, origin="upper", cmap="viridis", vmin=0, vmax=0.8)
plt.colorbar(im, ax=ax, shrink=0.75, label="P(new inundation)")
BND.boundary.plot(ax=ax, color="red", lw=0.8)
ax.set_title("(c) A3 ensemble probability")
ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")

ax = axes[1, 1]
cmap = ListedColormap(["#e8e8e8", "#d73027", "#4575b4"])
im = ax.imshow(cls, extent=EXT, origin="upper", cmap=cmap, vmin=-0.5, vmax=2.5)
BND.boundary.plot(ax=ax, color="black", lw=0.8)
patches = [mpatches.Patch(color="#e8e8e8", label="non-water / no obs."),
           mpatches.Patch(color="#d73027", label="newly inundated"),
           mpatches.Patch(color="#4575b4", label="pre-existing water")]
ax.legend(handles=patches, loc="lower left", fontsize=7, framealpha=0.9)
ax.set_title("(d) Classification (threshold 0.31)")
ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
plt.tight_layout()
plt.savefig("figures/q3_overview.pdf")
plt.savefig("figures/q3_overview.png", dpi=150)
plt.close()

# ---------- Fig 2: threshold sensitivity ----------
sens = pd.read_csv("results/A/q3_threshold_sensitivity.csv")
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.plot(sens["threshold"], sens["new_increase_km2"], "o-", color="#d73027", lw=1.6)
ax.axvline(0.31, color="gray", ls="--", lw=0.8, label="operating point 0.31")
ax.set_xlabel("Probability threshold"); ax.set_ylabel("Newly inundated area (km²)")
ax.set_title("Q3 area vs decision threshold")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("figures/q3_threshold_sensitivity.pdf")
plt.close()

# ---------- Fig 3: Q4 score map ----------
df = pd.read_csv("data/processed/A/q4_exposure/q4_exposure.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
ax = axes[0]
sc = ax.scatter(df.center_x, df.center_y, c=df.score, s=2.2, cmap="YlOrRd", vmin=0, vmax=60)
plt.colorbar(sc, ax=ax, shrink=0.8, label="composite score (0-100)")
BND.boundary.plot(ax=ax, color="black", lw=0.7)
top10 = df.nlargest(10, "score")
ax.scatter(top10.center_x, top10.center_y, s=42, facecolors="none", edgecolors="blue", lw=1.0, label="Top-10")
ax.legend(loc="lower right", fontsize=8)
ax.set_title("(a) Composite flood-disaster score (1 km units)")
ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
ax.set_aspect("equal")

ax = axes[1]
inten_cmap = ListedColormap(["#f7f7f7", "#fee08b", "#fc8d59", "#d73027"])
sc = ax.scatter(df.center_x, df.center_y, c=df.intensity_class, s=2.4, cmap=inten_cmap, vmin=-0.5, vmax=3.5)
BND.boundary.plot(ax=ax, color="black", lw=0.7)
patches = [mpatches.Patch(color=inten_cmap(i / 3), label=l)
           for i, l in enumerate(["none", "general", "rel. strong", "strong", "extreme"])]
ax.legend(handles=patches, loc="lower right", fontsize=7, title="Intensity")
ax.set_title("(b) Inundation intensity class")
ax.set_xlabel("Easting (m)"); ax.set_ylabel("Northing (m)")
ax.set_aspect("equal")
plt.tight_layout()
plt.savefig("figures/q4_score_map.pdf")
plt.savefig("figures/q4_score_map.png", dpi=150)
plt.close()

# ---------- Fig 4: exposure distributions ----------
fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.6))
ax = axes[0, 0]
ax.hist(df["new_km2"][df.new_km2 > 0], bins=40, color="#d73027")
ax.set_title("(a) Newly inundated area per 1 km unit (>0)")
ax.set_xlabel("km²"); ax.set_ylabel("units")

ax = axes[0, 1]
ax.hist(df["pop_2020"], bins=50, color="#4575b4")
ax.set_title("(b) Population per unit (WorldPop 2020)")
ax.set_xlabel("persons"); ax.set_ylabel("units")

ax = axes[1, 0]
ax.hist(df["road_km"], bins=50, color="#7f7f7f")
ax.set_title("(c) Road length per unit")
ax.set_xlabel("km"); ax.set_ylabel("units")

ax = axes[1, 1]
ax.hist(df["obs_frac"], bins=50, color="#66c2a5")
ax.set_title("(d) Cloud-free observation fraction")
ax.set_xlabel("observed fraction of unit"); ax.set_ylabel("units")
plt.tight_layout()
plt.savefig("figures/q4_exposure_hist.pdf")
plt.close()

# ---------- Fig 5: sensitivity ----------
sens4 = pd.read_csv("results/A/q4_sensitivity.csv")
fig, ax = plt.subplots(figsize=(6.2, 3.4))
x = np.arange(len(sens4))
ax.bar(x - 0.2, sens4["spearman_vs_main"], width=0.38, label="Spearman ρ vs main", color="#4575b4")
ax.bar(x + 0.2, sens4["top10_overlap_pct"] / 100.0, width=0.38, label="Top-10 overlap", color="#fc8d59")
ax.set_xticks(x); ax.set_xticklabels(sens4["scheme"], rotation=15, fontsize=7)
ax.set_ylim(0, 1.05); ax.set_ylabel("agreement")
ax.set_title("Q4 weight/normalization sensitivity")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("figures/q4_sensitivity.pdf")
plt.close()

print("figures written")
