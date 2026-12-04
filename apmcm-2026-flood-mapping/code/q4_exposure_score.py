"""Q4: 1 km-grid exposure aggregation and comprehensive flood disaster assessment.

Inputs: Q3 class map, WorldPop 2020 1 km, OSM building/road/hospital/shelter/school blocks.
Outputs:
  data/processed/A/q4_exposure/q4_exposure.csv
  results/A/q4_scores.csv
  results/A/q4_sensitivity.csv
  results/A/q4_manifest.json
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import time

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import from_origin, Affine
from rasterio.warp import reproject, Resampling, transform_bounds
from shapely.geometry import Point, LineString, box
from rasterio.features import rasterize

# ---- grid config (EPSG:32649) ----
X0, Y0 = 270000.0, 2485000.0
RES, NX, NY = 1000.0, 91, 77
CELL_KM2 = 1.0
PIX_KM2 = 0.0001  # 10 m x 10 m = 1e-4 km2

CLS_TIF = "data/processed/A/q3/q3_inundation_map.tif"
BOUNDARY = "data/raw/osm/hengzhou_boundary_nominatim.geojson"
WORLDPOP = "data/raw/worldpop/chn_ppp_2020_1km_Aggregated.tif"
OSM_DIR = "data/raw/osm/blocks"

INTENSITY_EDGES = [0.0, 0.01, 0.05, 0.20]  # general / rel strong / strong / extremely strong on ratio_obs
SOURCE_YEARS = "WorldPop2020;OSM2026-11;S2_2026-07-13;S1_2026-07-16"


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def agg_q3_map():
    with rasterio.open(CLS_TIF) as ds:
        cls = ds.read(1)
        assert ds.width == 9100 and ds.height == 7700
    # array row 0 = north; unit row 0 = south
    new_px = np.zeros((NY, NX), dtype=np.int64)
    pre_px = np.zeros((NY, NX), dtype=np.int64)
    valid_px = np.zeros((NY, NX), dtype=np.int64)
    for k in range(NY):  # k: block index from north
        row = NY - 1 - k
        band = cls[k * 100:(k + 1) * 100, :]
        for c in range(NX):
            blk = band[:, c * 100:(c + 1) * 100]
            new_px[row, c] = np.count_nonzero(blk == 1)
            pre_px[row, c] = np.count_nonzero(blk == 2)
            valid_px[row, c] = np.count_nonzero(blk != 255)
    return new_px, pre_px, valid_px


def boundary_area_1km():
    """True study-area per 1 km unit from OSM boundary rasterized on the Q3 10 m grid."""
    gdf = gpd.read_file(BOUNDARY).to_crs("EPSG:32649")
    transform = from_origin(X0, Y0 + NY * RES, 10.0, 10.0)
    m = rasterize([(geom, 1) for geom in gdf.geometry], out_shape=(NY * 100, NX * 100),
                  transform=transform, fill=0, dtype=np.uint8)
    region_px = m.reshape(NY, 100, NX, 100).sum(axis=(1, 3)).astype(np.int64)
    return region_px[::-1, :]


def agg_worldpop():
    with rasterio.open(WORLDPOP) as src:
        b = transform_bounds("EPSG:32649", src.crs, X0, Y0, X0 + NX * RES, Y0 + NY * RES)
        win = rasterio.windows.from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        pop = src.read(1, window=win).astype(np.float64)
        wtransform = src.window_transform(win)
        wcrs = src.crs
        nod = src.nodata
        px_w_deg = abs(wtransform.a)
        px_h_deg = abs(wtransform.e)
        lat_c = (wtransform.f + wtransform.e * win.height / 2.0)
        km_per_deg_lat = 110.9
        km_per_deg_lon = 111.32 * math.cos(math.radians(lat_c))
        src_px_area = (px_w_deg * km_per_deg_lon) * (px_h_deg * km_per_deg_lat)
        density = pop / max(src_px_area, 1e-9)
        if nod is not None:
            density[pop == nod] = np.nan
        dst = np.full((NY, NX), np.nan, dtype=np.float64)
        dst_transform = from_origin(X0, Y0 + NY * RES, RES, RES)
        reproject(
            source=density, destination=dst,
            src_transform=wtransform, src_crs=wcrs,
            dst_transform=dst_transform, dst_crs="EPSG:32649",
            src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average,
        )
        pop_grid = dst * CELL_KM2
        meta = {"src_px_area_km2": src_px_area, "window": [int(win.col_off), int(win.row_off), int(win.width), int(win.height)]}
    return pop_grid, meta


def grid_index(x, y):
    col = np.floor((np.asarray(x) - X0) / RES).astype(int)
    row = np.floor((np.asarray(y) - Y0) / RES).astype(int)
    ok = (col >= 0) & (col < NX) & (row >= 0) & (row < NY)
    return col, row, ok


def add_counts(grid, col, row, ok, w=1.0):
    w_arr = np.full(len(col), w) if np.isscalar(w) else np.asarray(w)
    np.add.at(grid, (row[ok], col[ok]), w_arr[ok])


def parse_osm():
    bldg = np.zeros((NY, NX), dtype=np.float64)
    road_km = np.zeros((NY, NX), dtype=np.float64)
    hosp = np.zeros((NY, NX), dtype=np.float64)
    school = np.zeros((NY, NX), dtype=np.float64)
    shelter = np.zeros((NY, NX), dtype=np.float64)

    n_bldg = n_road_way = n_hosp = n_school = n_shelter = 0
    road_total_km = 0.0
    for f in sorted(glob.glob(f"{OSM_DIR}/*_poi.json")):
        js = json.load(open(f, encoding="utf-8"))
        for el in js.get("elements", []):
            tags = el.get("tags", {})
            if "center" in el:
                lat, lon = el["center"]["lat"], el["center"]["lon"]
            elif "lat" in el:
                lat, lon = el["lat"], el["lon"]
            else:
                continue
            # project single point
            g = gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs("EPSG:32649").iloc[0]
            col, row, ok = grid_index(g.x, g.y)
            if not bool(np.asarray(ok).reshape(-1)[0]):
                continue
            r_i = int(np.asarray(row).reshape(-1)[0])
            c_i = int(np.asarray(col).reshape(-1)[0])
            if "building" in tags:
                bldg[r_i, c_i] += 1
                n_bldg += 1
            if tags.get("amenity") in ("hospital", "clinic", "doctors", "pharmacy"):
                hosp[r_i, c_i] += 1
                n_hosp += 1
            if tags.get("amenity") == "school":
                school[r_i, c_i] += 1
                n_school += 1
            if tags.get("emergency") == "assembly_point" or "shelter" in tags:
                shelter[r_i, c_i] += 1
                n_shelter += 1

    for f in sorted(glob.glob(f"{OSM_DIR}/*_roads.json")):
        js = json.load(open(f, encoding="utf-8"))
        for el in js.get("elements", []):
            geom = el.get("geometry")
            if not geom or len(geom) < 2:
                continue
            n_road_way += 1
            coords = [(pt["lon"], pt["lat"]) for pt in geom]
            line = gpd.GeoSeries([LineString(coords)], crs="EPSG:4326").to_crs("EPSG:32649").iloc[0]
            road_total_km += line.length / 1000.0
            n_seg = max(int(np.ceil(line.length / 50.0)), 1)
            dists = np.linspace(0, line.length, n_seg + 1)
            pts = [line.interpolate(d) for d in dists]
            xs = np.array([p.x for p in pts])
            ys = np.array([p.y for p in pts])
            col, row, ok = grid_index(xs, ys)
            seg_len = (line.length / n_seg) / 1000.0
            add_counts(road_km, col, row, ok, w=seg_len)

    stats = {"buildings": int(n_bldg), "road_ways": int(n_road_way),
             "road_total_km_est": round(road_total_km, 1),
             "hospitals": int(n_hosp), "schools": int(n_school), "shelters_osm": int(n_shelter)}
    return bldg, road_km, hosp, school, shelter, stats


def pct_norm(x, lo=2, hi=98):
    v = np.asarray(x, dtype=float)
    finite = np.isfinite(v)
    if finite.sum() == 0:
        return np.zeros_like(v)
    p_lo, p_hi = np.percentile(v[finite], [lo, hi])
    v = np.clip(v, p_lo, p_hi)
    rng = max(p_hi - p_lo, 1e-12)
    out = (v - p_lo) / rng
    out[~finite] = 0.0
    return out


def main():
    os.makedirs("data/processed/A/q4_exposure", exist_ok=True)
    os.makedirs("results/A", exist_ok=True)

    new_px, pre_px, valid_px = agg_q3_map()
    region_px = boundary_area_1km()
    a_region = region_px * PIX_KM2
    a_valid = valid_px * PIX_KM2
    # clip a_valid by a_region (edge effects)
    a_valid = np.minimum(a_valid, a_region)
    new_km2 = new_px * PIX_KM2
    pre_km2 = pre_px * PIX_KM2
    obs_frac = np.divide(a_valid, a_region, out=np.zeros_like(a_valid), where=a_region > 0)
    ratio_obs = np.divide(new_km2, a_valid, out=np.zeros_like(new_km2), where=a_valid > 0)
    ratio_region = np.divide(new_km2, a_region, out=np.zeros_like(new_km2), where=a_region > 0)

    pop, pop_meta = agg_worldpop()
    bldg, road_km, hosp, school, shelter, osm_stats = parse_osm()

    # intensity class 0-3
    inten = np.zeros_like(ratio_region, dtype=int)
    inten[(ratio_region > INTENSITY_EDGES[1]) & (ratio_region <= INTENSITY_EDGES[2])] = 1
    inten[(ratio_region > INTENSITY_EDGES[2]) & (ratio_region <= INTENSITY_EDGES[3])] = 2
    inten[ratio_region > INTENSITY_EDGES[3]] = 3

    # valid unit: region area >= 0.5 km2
    unit_valid = a_region >= 0.5
    rows, cols = np.where(unit_valid)
    n_units = len(rows)

    # facility score: scarcity of hospitals+shelters(schools as shelter proxy)
    fac = hosp + shelter + 0.25 * school  # school weighted low as proxy
    fac_norm = pct_norm(fac)
    fac_scarcity = 1.0 - fac_norm

    R = ratio_region[rows, cols]  # primary: unit-area denominator (cloud treated as non-flooded, conservative)
    P = np.nan_to_num(pop[rows, cols], nan=0.0)
    B = bldg[rows, cols]
    L = road_km[rows, cols]
    I = inten[rows, cols] / 3.0
    F = fac_scarcity[rows, cols]

    # primary weights (sum=1): flood 0.30, population 0.25, buildings 0.15, roads 0.10, intensity 0.10, facilities 0.10
    W_MAIN = {"ratio": 0.30, "pop": 0.25, "bldg": 0.15, "road": 0.10, "inten": 0.10, "fac": 0.10}

    def score(weights, p_hi=98):
        r_n = np.clip(R, 0, 1)  # ratio already fraction
        p_n = pct_norm(P, 2, p_hi)
        b_n = pct_norm(B, 2, p_hi)
        l_n = pct_norm(L, 2, p_hi)
        i_n = I
        f_n = F
        s = (weights["ratio"] * r_n + weights["pop"] * p_n + weights["bldg"] * b_n +
             weights["road"] * l_n + weights["inten"] * i_n + weights["fac"] * f_n) * 100.0
        return s

    s_main = score(W_MAIN)

    # export exposure table
    df = pd.DataFrame({
        "unit_id": [f"Hz_{c:03d}_{r:03d}" for c, r in zip(cols, rows)],
        "col": cols, "row": rows,
        "center_x": X0 + (cols + 0.5) * RES, "center_y": Y0 + (rows + 0.5) * RES,
        "a_region_km2": a_region[rows, cols].round(4),
        "a_valid_km2": a_valid[rows, cols].round(4),
        "obs_frac": obs_frac[rows, cols].round(4),
        "new_km2": new_km2[rows, cols].round(4),
        "pre_water_km2": pre_km2[rows, cols].round(4),
        "ratio_obs": ratio_obs[rows, cols].round(5),
        "ratio_region": ratio_region[rows, cols].round(5),
        "intensity_class": inten[rows, cols],
        "pop_2020": np.round(P, 1),
        "bldg_n": bldg[rows, cols].astype(int),
        "road_km": road_km[rows, cols].round(3),
        "hospital_n": hosp[rows, cols].astype(int),
        "school_n": school[rows, cols].astype(int),
        "shelter_n": shelter[rows, cols].astype(int),
        "source_years": SOURCE_YEARS,
    })
    df["score"] = s_main.round(3)
    # rank: score desc, tie-break population desc
    ref = df.sort_values(["score", "pop_2020"], ascending=[False, False]).index
    df["rank"] = 0
    df.loc[ref, "rank"] = np.arange(1, len(df) + 1)
    df.to_csv("data/processed/A/q4_exposure/q4_exposure.csv", index=False, encoding="utf-8")
    df[["unit_id", "score", "rank", "source_years"]].rename(
        columns={"source_years": "weighting"}).to_csv("results/A/q4_scores.csv", index=False, encoding="utf-8")
    # NOTE: 'weighting' column must describe the weighting scheme; write separately below
    df[["unit_id", "score", "rank"]].assign(weighting="W_MAIN").to_csv(
        "results/A/q4_scores.csv", index=False, encoding="utf-8")

    # sensitivity
    from scipy.stats import spearmanr
    W_ALT = {"ratio": 0.20, "pop": 0.35, "bldg": 0.15, "road": 0.10, "inten": 0.10, "fac": 0.10}
    s_alt = score(W_ALT)
    s_p90 = score(W_MAIN, p_hi=90)
    # observed-ratio variant (cloud-conditional denominator)
    R_backup = R
    R = ratio_obs[rows, cols]
    s_obs = score(W_MAIN)
    R = R_backup
    top10 = set(df.nlargest(10, "score")["unit_id"])
    sens_rows = []
    for name, s in [("W_ALT_ratio020_pop035", s_alt), ("W_MAIN_normP90", s_p90), ("W_MAIN_ratio_obs", s_obs)]:
        tmp = df[["unit_id"]].copy()
        tmp["score"] = np.round(s, 3)
        rho = spearmanr(df["score"], tmp["score"]).statistic
        top10b = set(tmp.nlargest(10, "score")["unit_id"])
        overlap = len(top10 & top10b)
        sens_rows.append({"scheme": name, "spearman_vs_main": round(float(rho), 4),
                          "top10_overlap": overlap, "top10_overlap_pct": round(overlap / 10 * 100, 1),
                          "top1_unit": tmp.loc[tmp["score"].idxmax(), "unit_id"],
                          "sum_score": round(float(tmp["score"].sum()), 3)})
        tmp.to_csv(f"results/A/q4_scores_{name}.csv", index=False, encoding="utf-8")
    sens = pd.DataFrame(sens_rows)
    sens.to_csv("results/A/q4_sensitivity.csv", index=False, encoding="utf-8")

    # weighted top summary
    top5 = df.nlargest(5, "score")[["unit_id", "score", "rank", "new_km2", "ratio_obs", "intensity_class", "pop_2020", "bldg_n"]]

    manifest = {
        "task": "A-Q4-01/02",
        "metrics_version": "q4_v0.1",
        "split_sha256": "b2177d13c6bd7732515bd3b7fdc6ae26ea8f790aafd6a8f7c9fd58b2b3255122",
        "grid": {"crs": "EPSG:32649", "res_m": RES, "nx": NX, "ny": NY, "x0": X0, "y0": Y0,
                 "units_valid": int(n_units)},
        "inputs": {
            "q3_class_map": {"path": CLS_TIF, "sha256": sha256_file(CLS_TIF)},
            "worldpop": {"path": WORLDPOP, "sha256": sha256_file(WORLDPOP), "meta": pop_meta,
                         "license": "WorldPop CC BY 4.0", "year": 2020, "resolution": "1 km"},
            "osm": {"dir": OSM_DIR, "stats": osm_stats, "license": "ODbL 1.0", "fetched": "2026-11"},
        },
        "weighting_main": W_MAIN,
        "weighting_alt": W_ALT,
        "intensity_thresholds_ratio_region": INTENSITY_EDGES + [">0.20"],
        "intensity_labels": ["none", "general(0-1%]", "relatively_strong(1-5%]", "strong(5-20%]", "extremely_strong(>20%)"],
        "score_scale": "0-100 (weighted normalized)",
        "sensitivity": sens_rows,
        "sum_populated": round(float(np.nansum(pop)), 0),
        "sum_pop_in_units": round(float(P.sum()), 0),
        "contains_test": False,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": [
            "OSM coverage of buildings/facilities is sparse in rural China; counts are lower bounds.",
            "Schools used as shelter proxy where OSM shelter records are absent.",
            "No DEM (deferred by G2-A); terrain factor excluded.",
        ],
    }
    json.dump(manifest, open("results/A/q4_manifest.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("units:", n_units)
    print(f"CHECK sum new_km2 over units: {new_km2[rows, cols].sum():.2f} km2 (expect ~12.05)")
    print("populated total (study area):", round(float(np.nansum(pop)), 0))
    print("osm stats:", osm_stats)
    print("top5:\n", top5.to_string(index=False))
    print("\nsensitivity:\n", sens.to_string(index=False))


if __name__ == "__main__":
    main()
