"""Q3: Apply frozen Q2 A3 5ch model to Hengzhou City (2026-07-13 S2 + 2026-07-16 S1 RTC).

Outputs:
  data/processed/A/q3/q3_inundation_map.tif  (uint8: 0=non-water, 1=newly inundated, 2=pre-existing water, 255=nodata)
  data/processed/A/q3/q3_prob_map.tif        (float32 ensemble probability, NaN outside valid)
  results/A/q3_area_stats.csv                (template columns)
  results/A/q3_threshold_sensitivity.csv
  results/A/q3_manifest.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import rasterio
from rasterio.transform import from_origin
from rasterio.features import rasterize
import geopandas as gpd

# ---------------- config ----------------
CRS = "EPSG:32649"
X0, Y0, RES, W, H = 270000.0, 2562000.0, 10.0, 9100, 7700
TRANSFORM = from_origin(X0, Y0, RES, RES)
HZ_AREA_KM2 = 3452.8  # contract denominator

S2_DIR = "data/raw/s2_20260713"
S1_FILES = ["data/raw/s1_20260716/S1D_IW_GRDH_1SDV_20260716T104923_20260716T104948_003698_0069DD.tif",
            "data/raw/s1_20260716/S1D_IW_GRDH_1SDV_20260716T104948_20260716T105013_003698_0069DD.tif"]
MODEL_DIR = "models/q2_a3"
THRESHOLD = 0.31
SEEDS = [2026, 2027, 2028]
PATCH, STRIDE = 256, 192
MIN_VALID_FRAC = 0.30
SAR_DB_RANGE = (-25.0, 0.0)  # cross-sensor harmonization to 0-255 DN

OUT_TIF = "data/processed/A/q3/q3_inundation_map.tif"
PROB_TIF = "data/processed/A/q3/q3_prob_map.tif"
RES_DIR = "results/A"
BOUNDARY = "data/raw/osm/hengzhou_boundary_nominatim.geojson"
S2_TILES = ["49QCF", "49QCE", "49QBF"]


class SmallUNet(nn.Module):
    """Must match Q1/Q2 training code (p0_q1_b2.py SmallUNet)."""

    def __init__(self, in_ch=5):
        super().__init__()

        def block(a, b):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            )

        self.e1 = block(in_ch, 16)
        self.e2 = block(16, 32)
        self.e3 = block(32, 64)
        self.b = block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.d3 = block(128, 64)
        self.u2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.d2 = block(64, 32)
        self.u1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.d1 = block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        b = self.b(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], dim=1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], dim=1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], dim=1))
        return self.out(d1)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_models(device):
    models = []
    norm_meta = None
    for seed in SEEDS:
        ckpt = torch.load(f"{MODEL_DIR}/q2_a3_5ch_seed{seed}_v0.1.pt", map_location="cpu", weights_only=False)
        m = SmallUNet(5)
        m.load_state_dict(ckpt["state_dict"])
        m.to(device).eval()
        models.append(m)
        norm_meta = {"mean": np.array(ckpt["mean"], dtype=np.float32),
                     "std": np.array(ckpt["std"], dtype=np.float32),
                     "channels": ckpt["channels"], "seed": int(ckpt["seed"]),
                     "split_sha256": ckpt["split_sha256"], "model_id": ckpt["model_id"]}
    return models, norm_meta


def mosaic_s2():
    """Merge S2 tiles in order; later tiles fill nodata (SCL==0) of earlier ones."""
    bands = ["B02", "B03", "B04", "B08", "SCL"]
    out = np.zeros((5, H, W), dtype=np.uint16)
    have = np.zeros((H, W), dtype=bool)
    per_tile = {}
    for tile in S2_TILES:
        import glob
        paths = glob.glob(f"{S2_DIR}/{tile}_*.tif")
        if not paths:
            print(f"  [warn] no file for tile {tile}")
            continue
        p = paths[0]
        with rasterio.open(p) as ds:
            assert ds.crs.to_string() == CRS and ds.width == W and ds.height == H
            arr = ds.read()
        valid = arr[4] != 0  # SCL valid
        fresh = valid & ~have
        out[:, fresh] = arr[:, fresh]
        have |= fresh
        per_tile[tile] = {"path": p, "sha256": sha256_file(p), "valid_px": int(valid.sum())}
        print(f"  S2 {tile}: valid {valid.sum()/1e6:.1f} M px", flush=True)
    return out, have, per_tile


def mosaic_s1():
    """South scene first (covers whole Hengzhou), north scene fills NaNs."""
    out = np.full((H, W), np.nan, dtype=np.float32)
    per_scene = {}
    for p in S1_FILES:
        if not os.path.exists(p):
            print(f"  [warn] missing {p}")
            continue
        with rasterio.open(p) as ds:
            assert ds.crs.to_string() == CRS and ds.width == W and ds.height == H
            arr = ds.read(1)
        fill = np.isnan(out) & ~np.isnan(arr)
        out[fill] = arr[fill]
        per_scene[p] = {"sha256": sha256_file(p),
                        "valid_px": int(np.isfinite(arr).sum()),
                        "filled_px": int(fill.sum())}
        print(f"  S1 {os.path.basename(p)}: valid {np.isfinite(arr).sum()/1e6:.1f} M px, filled {fill.sum()/1e6:.2f} M", flush=True)
    return out, per_scene


def boundary_mask():
    gdf = gpd.read_file(BOUNDARY)
    gdf = gdf.to_crs(CRS)
    m = rasterize([(geom, 1) for geom in gdf.geometry], out_shape=(H, W),
                  transform=TRANSFORM, fill=0, dtype=np.uint8)
    return m.astype(bool), gdf


def build_input_stack(s2, s1, mask):
    """Return 5ch float32 [B,G,R,NIR,SAR] at native DN scale (0-255), NaN where invalid."""
    b, g, r, nir, scl = [s2[i].astype(np.float32) for i in range(5)]
    opt = np.stack([b, g, r, nir], axis=0) * (255.0 / 10000.0)  # reflectance -> 0-255 DN scale

    # cloud / invalid classes
    bad_scl = np.isin(scl.astype(np.int16), [0, 1, 3, 8, 9, 10, 11])
    opt_valid = (~bad_scl) & mask
    for c in range(4):
        opt[c][~opt_valid] = np.nan

    vv = s1.astype(np.float32)
    vv_ok = np.isfinite(vv) & (vv > 0) & mask
    db = np.full((H, W), np.nan, dtype=np.float32)
    db[vv_ok] = 10.0 * np.log10(vv[vv_ok])
    db = np.clip(db, SAR_DB_RANGE[0], SAR_DB_RANGE[1])
    sar = (db - SAR_DB_RANGE[0]) / (SAR_DB_RANGE[1] - SAR_DB_RANGE[0]) * 255.0
    sar[~vv_ok] = np.nan

    xs = np.stack([opt[0], opt[1], opt[2], opt[3], sar], axis=0)  # 5,H,W
    return xs


def predict_ensemble(models, norm, xs, device):
    mean = norm["mean"][:, None, None]
    std = norm["std"][:, None, None]
    valid = np.isfinite(xs).all(axis=0)
    prob_sum = np.zeros((H, W), dtype=np.float32)
    prob_cnt = np.zeros((H, W), dtype=np.float32)
    prob_by_seed = []

    ny = (H - PATCH) // STRIDE + 1
    nx = (W - PATCH) // STRIDE + 1
    total = ny * nx
    t0 = time.time()
    done = 0
    for seed_idx, model in enumerate(models):
        pseed = np.full((H, W), np.nan, dtype=np.float32)
        for iy in range(ny):
            y = iy * STRIDE
            if y + PATCH > H:
                y = H - PATCH
            for ix in range(nx):
                x = ix * STRIDE
                if x + PATCH > W:
                    x = W - PATCH
                vwin = valid[y:y + PATCH, x:x + PATCH]
                if vwin.mean() < MIN_VALID_FRAC:
                    continue
                xw = xs[:, y:y + PATCH, x:x + PATCH].copy()
                if not vwin.all():
                    for c in range(5):
                        ch = xw[c]
                        ch_mean = np.nanmean(ch) if np.isfinite(ch).any() else float(norm["mean"][c])
                        if not np.isfinite(ch_mean):
                            ch_mean = float(norm["mean"][c])
                        ch[~np.isfinite(ch)] = ch_mean
                xn = (xw - mean) / (std + 1e-9)
                t = torch.from_numpy(np.ascontiguousarray(xn)).unsqueeze(0).to(device)
                with torch.no_grad():
                    p = torch.sigmoid(model(t))[0, 0].cpu().numpy()
                ys, xs_ = y, x
                region = pseed[ys:ys + PATCH, xs_:xs_ + PATCH]
                stacked = np.stack([region, p], axis=0)
                with np.errstate(invalid="ignore"):
                    region[:] = np.nanmean(stacked, axis=0)
                done += 1
                if done % 400 == 0:
                    print(f"  seed {seed_idx+1}/3 window {done}/{total*3} ({time.time()-t0:.0f}s)", flush=True)
        prob_by_seed.append(pseed)
        good = np.isfinite(pseed)
        prob_sum[good] += pseed[good]
        prob_cnt[good] += 1
        print(f"  seed {SEEDS[seed_idx]} done ({time.time()-t0:.0f}s)", flush=True)
    prob = np.where(prob_cnt > 0, prob_sum / np.maximum(prob_cnt, 1), np.nan).astype(np.float32)
    return prob, prob_by_seed


def ndwi_water(s2, mask):
    b, g, r, nir, scl = [s2[i].astype(np.float32) for i in range(5)]
    bad_scl = np.isin(scl.astype(np.int16), [0, 1, 3, 8, 9, 10, 11])
    valid = (~bad_scl) & mask & (g > 0) & (nir > 0)
    ndwi = np.full((H, W), np.nan, dtype=np.float32)
    gg = g * (255.0 / 10000.0)
    nn = nir * (255.0 / 10000.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndwi[valid] = (gg[valid] - nn[valid]) / (gg[valid] + nn[valid] + 1e-9)
    return ndwi


def main():
    os.makedirs("data/processed/A/q3", exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, flush=True)

    models, norm = load_models(device)
    print("models loaded; norm mean:", norm["mean"].tolist(), flush=True)

    mask, gdf = boundary_mask()
    mask_px = int(mask.sum())
    print(f"boundary mask: {mask_px/1e6:.2f} M px ({mask_px*RES*RES/1e6:.1f} km2)", flush=True)

    s2, s2_valid, s2_meta = mosaic_s2()
    s1, s1_meta = mosaic_s1()
    xs = build_input_stack(s2, s1, mask)
    valid = np.isfinite(xs).all(axis=0) & mask
    print(f"valid 5ch pixels in study area: {valid.sum()/1e6:.2f} M ({valid.sum()*RES*RES/1e6:.1f} km2)", flush=True)

    prob, prob_by_seed = predict_ensemble(models, norm, xs, device)

    # --- water layers ---
    ndwi = ndwi_water(s2, mask)
    water_ndwi = np.isfinite(ndwi) & (ndwi > 0.0) & mask

    new_inund = np.isfinite(prob) & (prob >= THRESHOLD) & mask
    preexist = water_ndwi & ~new_inund

    # map classes
    cls = np.full((H, W), 255, dtype=np.uint8)
    cls[valid] = 0
    cls[preexist] = 2
    cls[new_inund] = 1

    profile = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint8",
                   crs=CRS, transform=TRANSFORM, nodata=255,
                   compress="deflate", tiled=True, blockxsize=512, blockysize=512)
    with rasterio.open(OUT_TIF, "w", **profile) as ds:
        ds.write(cls, 1)
        ds.set_band_description(1, "class: 0=non-water,1=newly inundated,2=pre-existing water,255=nodata")
    prob_profile = dict(profile)
    prob_profile.update(dtype="float32", nodata=float("nan"))
    with rasterio.open(PROB_TIF, "w", **prob_profile) as ds:
        ds.write(prob.astype(np.float32), 1)
        ds.set_band_description(1, "P(newly inundated); 3-seed ensemble mean")

    # --- areas ---
    px_km2 = RES * RES / 1e6
    def km2(b): return float(b.sum() * px_km2)

    area_new = km2(new_inund)
    area_pre = km2(preexist)
    area_water_ndwi = km2(water_ndwi)
    area_valid = km2(valid)
    area_mask = km2(mask)

    seed_areas = []
    for pseed in prob_by_seed:
        b = np.isfinite(pseed) & (pseed >= THRESHOLD) & mask
        seed_areas.append(km2(b))
    ci_low, ci_high = min(seed_areas), max(seed_areas)

    # threshold sensitivity
    sens = []
    for t in (0.20, 0.25, 0.31, 0.35, 0.40, 0.50):
        b = np.isfinite(prob) & (prob >= t) & mask
        sens.append({"threshold": t, "new_increase_km2": round(km2(b), 4),
                     "ratio": round(km2(b) / HZ_AREA_KM2, 6)})

    # --- CSV: template columns ---
    import csv
    with open(f"{RES_DIR}/q3_area_stats.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["unit_id", "area_km2", "net_increase_km2", "ratio", "ci_low", "ci_high", "source", "date"])
        wr.writerow(["Hengzhou", round(area_mask, 4), round(area_new, 4),
                     round(area_new / HZ_AREA_KM2, 6), round(ci_low, 4), round(ci_high, 4),
                     "S2_L2A_20260713+S1RTC_20260716", "2026-07-13/2026-07-16"])
    with open(f"{RES_DIR}/q3_threshold_sensitivity.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["threshold", "new_increase_km2", "ratio"])
        for r in sens:
            wr.writerow([r["threshold"], r["new_increase_km2"], r["ratio"]])

    # --- manifest ---
    manifest = {
        "task": "A-Q3-03",
        "metrics_version": "q3_v0.1",
        "split_sha256": norm["split_sha256"],
        "model": {"model_id": norm["model_id"], "seeds": SEEDS, "threshold": THRESHOLD,
                  "architecture": "SmallUNet(5ch) matching Q1/Q2 training code",
                  "channels": norm["channels"],
                  "norm_mean": norm["mean"].tolist(), "norm_std": norm["std"].tolist()},
        "inputs": {"s2": s2_meta, "s1": s1_meta,
                   "s2_date": "2026-07-13", "s1_date": "2026-07-16",
                   "boundary": BOUNDARY, "boundary_area_km2_epsg32649": round(area_mask, 4)},
        "grid": {"crs": CRS, "res_m": RES, "width": W, "height": H,
                 "transform": list(TRANSFORM[:6])},
        "outputs": {"inundation_map": {"path": OUT_TIF, "sha256": sha256_file(OUT_TIF)},
                    "prob_map": {"path": PROB_TIF, "sha256": sha256_file(PROB_TIF)}},
        "areas_km2": {"study_area": round(area_mask, 4),
                      "valid_5ch_observation": round(area_valid, 4),
                      "pre_existing_water_ndwi": round(area_pre, 4),
                      "total_ndwi_water_20260713": round(area_water_ndwi, 4),
                      "new_increase_ensemble": round(area_new, 4),
                      "new_increase_per_seed": [round(a, 4) for a in seed_areas]},
        "ratio_new_increase": round(area_new / HZ_AREA_KM2, 6),
        "threshold_sensitivity": sens,
        "ndwi_threshold": 0.0,
        "sar_harmonization": {"source": "S1 RTC VV linear", "transform": "dB=10log10(vv), clip[-25,0], scale to 0-255"},
        "cloud_mask": "SCL in {0,1,3,8,9,10,11}",
        "contains_test": False,
        "notes": [
            "No pixel-level ground truth exists for Hengzhou; areas are model-based estimates, not accuracy claims.",
            "49QBE excluded per G2-A; 07-12 excluded per G2-A.",
        ],
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(f"{RES_DIR}/q3_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n=== Q3 SUMMARY ===", flush=True)
    print(f"study area: {area_mask:.1f} km2 (contract 3452.8)", flush=True)
    print(f"valid observation: {area_valid:.1f} km2 ({area_valid/area_mask*100:.1f}%)", flush=True)
    print(f"pre-existing water (NDWI>0): {area_pre:.1f} km2", flush=True)
    print(f"new inundation (ensemble>={THRESHOLD}): {area_new:.1f} km2", flush=True)
    print(f"per-seed: {[round(a,1) for a in seed_areas]}", flush=True)
    print(f"ratio: {area_new/HZ_AREA_KM2*100:.2f}% of 3452.8 km2", flush=True)


if __name__ == "__main__":
    main()
