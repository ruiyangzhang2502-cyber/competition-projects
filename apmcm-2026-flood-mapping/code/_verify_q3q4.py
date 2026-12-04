"""Independent recomputation for Q3/Q4 verification (Agent-C role, self-executed)."""
import json, hashlib, csv
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

print("=" * 30, "Q3 VERIFICATION", "=" * 30)
# 1) CRS / grid
with rasterio.open("data/processed/A/q3/q3_inundation_map.tif") as ds:
    print("CRS:", ds.crs, "| transform:", ds.transform, "| shape:", ds.shape, "| dtype:", ds.dtypes, "| nodata:", ds.nodata)
    cls = ds.read(1)
assert ds.crs.to_string() == "EPSG:32649"
assert ds.shape == (7700, 9100)
assert ds.transform.a == 10.0

# 2) pixel counts -> km2
px_km2 = 100 / 1e6
n_new = int((cls == 1).sum()); n_pre = int((cls == 2).sum()); n_zero = int((cls == 0).sum()); n_nod = int((cls == 255).sum())
print(f"pixels: new={n_new} pre={n_pre} nonwater={n_zero} nodata={n_nod} total={n_new+n_pre+n_zero+n_nod}")
area_new = n_new * px_km2
area_pre = n_pre * px_km2
print(f"recomputed: new={area_new:.4f} km2 | pre={area_pre:.4f} km2")

# 3) compare with CSV
row = next(csv.DictReader(open("results/A/q3_area_stats.csv", encoding="utf-8")))
print("csv row:", row)
print("diff new:", abs(float(row["net_increase_km2"]) - area_new))
print("diff area:", abs(float(row["area_km2"]) - 3452.8))
print("ratio check:", float(row["net_increase_km2"]) / 3452.8, "vs csv", float(row["ratio"]))
ci_lo, ci_hi = float(row["ci_low"]), float(row["ci_high"])
print("CI contains estimate:", ci_lo <= area_new <= ci_hi)

# 4) boundary area denominator independent recompute
gdf = gpd.read_file("data/raw/osm/hengzhou_boundary_nominatim.geojson").to_crs("EPSG:32649")
a = gdf.area.sum() / 1e6
print(f"boundary area projected: {a:.4f} km2 (contract 3452.8)")
# rasterized mask area
m = rasterize([(g, 1) for g in gdf.geometry], out_shape=(7700, 9100),
              transform=from_origin(270000, 2562000, 10, 10), dtype=np.uint8)
print(f"rasterized mask area: {m.sum()*px_km2:.4f} km2")

# 5) manifest: SHA / model / threshold / no test
man = json.load(open("results/A/q3_manifest.json", encoding="utf-8"))
print("manifest model:", man["model"]["model_id"], "| seeds:", man["model"]["seeds"], "| thr:", man["model"]["threshold"])
print("split_sha256 match contract:", man["split_sha256"] == "b2177d13c6bd7732515bd3b7fdc6ae26ea8f790aafd6a8f7c9fd58b2b3255122")
print("contains_test:", man["contains_test"])
for k, v in man["outputs"].items():
    actual = sha256_file(v["path"])
    print(f"SHA {k}: match={actual == v['sha256']}")
for k, v in man["inputs"]["s2"].items():
    print(f"SHA s2 {k}: match={sha256_file(v['path']) == v['sha256']}")
print("per-seed areas:", man["areas_km2"]["new_increase_per_seed"], "| main:", man["areas_km2"]["new_increase_ensemble"])

print()
print("=" * 30, "Q4 VERIFICATION", "=" * 30)
df = pd.read_csv("data/processed/A/q4_exposure/q4_exposure.csv")
sc = pd.read_csv("results/A/q4_scores.csv")
print("units exposure:", len(df), "| scores:", len(sc))
print("same unit set:", set(df.unit_id) == set(sc.unit_id))

# recompute score
def pct_norm(x, lo=2, hi=98):
    v = np.asarray(x, dtype=float)
    finite = np.isfinite(v)
    p_lo, p_hi = np.percentile(v[finite], [lo, hi])
    v = np.clip(v, p_lo, p_hi)
    out = (v - p_lo) / max(p_hi - p_lo, 1e-12)
    out[~finite] = 0.0
    return out

R = df["ratio_region"].values
P = df["pop_2020"].fillna(0).values
B = df["bldg_n"].values
L = df["road_km"].values
I = df["intensity_class"].values / 3.0
fac = df["hospital_n"].values + df["shelter_n"].values + 0.25 * df["school_n"].values
F = 1.0 - pct_norm(fac)
W = {"ratio": 0.30, "pop": 0.25, "bldg": 0.15, "road": 0.10, "inten": 0.10, "fac": 0.10}
s = (W["ratio"]*np.clip(R,0,1) + W["pop"]*pct_norm(P) + W["bldg"]*pct_norm(B)
     + W["road"]*pct_norm(L) + W["inten"]*I + W["fac"]*F) * 100
merged = sc.merge(df[["unit_id", "pop_2020"]], on="unit_id", how="left").assign(recomputed=np.round(s, 3))
print("max |score diff|:", float(np.abs(merged.score - merged.recomputed).max()))
print("weight sum:", sum(W.values()))

# rank check
ref = merged.sort_values(["score", "pop_2020"], ascending=[False, False])
print("rank identical:", (merged["rank"].values == ref["rank"].values).all())

# area consistency vs Q3
q3 = json.load(open("results/A/q3_manifest.json", encoding="utf-8"))
print(f"sum new over units {df.new_km2.sum():.2f} vs Q3 map {q3['areas_km2']['new_increase_ensemble']:.2f}")
print(f"sum a_region {df.a_region_km2.sum():.1f} vs boundary 3452.8")
print(f"unit area max: {df.a_region_km2.max():.4f} (must be <=1.0)")
print("population total (units):", round(df.pop_2020.sum()))

# sensitivity recompute
from scipy.stats import spearmanr
W_ALT = {"ratio": 0.20, "pop": 0.35, "bldg": 0.15, "road": 0.10, "inten": 0.10, "fac": 0.10}
s_alt = (W_ALT["ratio"]*np.clip(R,0,1) + W_ALT["pop"]*pct_norm(P) + W_ALT["bldg"]*pct_norm(B)
         + W_ALT["road"]*pct_norm(L) + W_ALT["inten"]*I + W_ALT["fac"]*F) * 100
print("spearman main vs alt:", round(float(spearmanr(s, s_alt).statistic), 4))

man4 = json.load(open("results/A/q4_manifest.json", encoding="utf-8"))
print("q4 contains_test:", man4["contains_test"])
print("q4 sha q3:", sha256_file(CLS:=man4["inputs"]["q3_class_map"]["path"]) == man4["inputs"]["q3_class_map"]["sha256"])
print("q4 sha worldpop:", sha256_file(man4["inputs"]["worldpop"]["path"]) == man4["inputs"]["worldpop"]["sha256"])
print("weighting_main sum:", sum(man4["weighting_main"].values()))
