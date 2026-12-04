"""Download Q3 input imagery from Planetary Computer into a common EPSG:32649 10m grid.

Outputs (data/raw/):
  s2_20260713/<tile>.tif   : 5 bands uint16 [B02,B03,B04,B08,SCL] on common grid
  s1_20260716/<scene>.tif  : 1 band float32 VV (linear RTC) on common grid
  download_log.json        : provenance (item ids, hrefs, hashes, licenses)
"""
import json
import os
import sys
import time
import hashlib

import numpy as np
import requests
import rasterio
from rasterio.transform import from_origin, Affine
from rasterio.warp import reproject, Resampling, calculate_default_transform, transform_bounds
import planetary_computer

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
HZ_BBOX = [108.79, 22.48, 109.62, 23.14]

# Common destination grid: EPSG:32649, 10 m, covering Hengzhou bbox (+~2.5 km buffer west / 0.6 km north)
DST_CRS = "EPSG:32649"
DST_RES = 10.0
DST_X0, DST_Y0 = 270000.0, 2562000.0
DST_W, DST_H = 9100, 7700
DST_TRANSFORM = from_origin(DST_X0, DST_Y0, DST_RES, DST_RES)
DST_BOUNDS = (DST_X0, DST_Y0 - DST_H * DST_RES, DST_X0 + DST_W * DST_RES, DST_Y0)

S2_TILES = ["49QCF", "49QCE", "49QBF"]   # 07-13 approved; 49QBE excluded per G2-A
S2_BANDS = ["B02", "B03", "B04", "B08", "SCL"]

def search(collection, dt):
    body = {"collections": [collection], "bbox": HZ_BBOX, "datetime": dt, "limit": 50}
    r = requests.post(STAC, json=body, timeout=60)
    r.raise_for_status()
    return r.json()["features"]

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def process_asset(href, dst_arr, src_nodata, resampling, dst_nodata=0):
    """Read a remote COG window into dst_arr on the common grid."""
    with rasterio.open(href) as src:
        b = transform_bounds(DST_CRS, src.crs, *DST_BOUNDS)
        win = rasterio.windows.from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        if win.width <= 0 or win.height <= 0:
            return False
        arr = src.read(1, window=win)
        reproject(
            source=arr,
            destination=dst_arr,
            src_transform=src.window_transform(win),
            src_crs=src.crs,
            src_nodata=src_nodata,
            dst_transform=DST_TRANSFORM,
            dst_crs=DST_CRS,
            dst_nodata=dst_nodata,
            resampling=resampling,
        )
        del arr
    return True

def main():
    log = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "grid": {
        "crs": DST_CRS, "res_m": DST_RES, "width": DST_W, "height": DST_H,
        "transform": list(DST_TRANSFORM[:6])}, "files": [], "sources": []}

    t0 = time.time()

    # ---------- Sentinel-2 ----------
    os.makedirs("data/raw/s2_20260713", exist_ok=True)
    s2_items = search("sentinel-2-l2a", "2026-07-13T00:00:00Z/2026-07-13T23:59:59Z")
    by_tile = {it["properties"].get("s2:mgrs_tile"): it for it in s2_items}

    for tile in S2_TILES:
        it = by_tile.get(tile)
        if it is None:
            print(f"[S2] {tile}: not found", flush=True)
            continue
        item_id = it["id"]
        print(f"[S2] {tile} {item_id} cloud={it['properties'].get('eo:cloud_cover'):.1f}%", flush=True)
        dst_arr = np.zeros((len(S2_BANDS), DST_H, DST_W), dtype=np.uint16)
        ok_any = False
        for i, band in enumerate(S2_BANDS):
            href = planetary_computer.sign_url(it["assets"][band]["href"])
            rs = Resampling.nearest
            ok = process_asset(href, dst_arr[i], src_nodata=0 if band != "SCL" else None, resampling=rs)
            print(f"  band {band}: {'ok' if ok else 'no-overlap'} ({time.time()-t0:.0f}s)", flush=True)
            if ok:
                ok_any = True
        if not ok_any:
            continue
        out = f"data/raw/s2_20260713/{tile}_{item_id.split('_')[2]}.tif"
        profile = dict(driver="GTiff", width=DST_W, height=DST_H, count=len(S2_BANDS),
                       dtype="uint16", crs=DST_CRS, transform=DST_TRANSFORM,
                       compress="deflate", predictor=2, tiled=True, blockxsize=512, blockysize=512)
        with rasterio.open(out, "w", **profile) as ds:
            ds.write(dst_arr)
            for i, band in enumerate(S2_BANDS):
                ds.set_band_description(i + 1, band)
        sha = sha256_file(out)
        size = os.path.getsize(out)
        print(f"  saved {out} ({size/1e6:.0f} MB) sha256={sha[:16]}...", flush=True)
        log["files"].append({"path": out, "sha256": sha, "size_bytes": size})
        log["sources"].append({
            "dataset": "Sentinel-2 L2A", "item_id": item_id, "mgrs_tile": tile,
            "datetime": it["properties"]["datetime"], "cloud_cover": it["properties"].get("eo:cloud_cover"),
            "platform": it["properties"].get("platform"), "epsg": it["properties"].get("proj:epsg"),
            "license": "Copernicus Sentinel data: free, open, attribution required (Copernicus Data Space / ESA)",
            "provider": "Microsoft Planetary Computer STAC", "collection": "sentinel-2-l2a",
            "bands": S2_BANDS,
        })
        del dst_arr

    # ---------- Sentinel-1 RTC ----------
    os.makedirs("data/raw/s1_20260716", exist_ok=True)
    s1_items = search("sentinel-1-rtc", "2026-07-16T00:00:00Z/2026-07-16T23:59:59Z")
    for it in s1_items:
        item_id = it["id"]
        print(f"[S1] {item_id}", flush=True)
        dst_arr = np.full((DST_H, DST_W), np.nan, dtype=np.float32)
        href = planetary_computer.sign_url(it["assets"]["vv"]["href"])
        ok = process_asset(href, dst_arr, src_nodata=-32768.0, resampling=Resampling.nearest, dst_nodata=float("nan"))
        if not ok:
            print("  no overlap", flush=True)
            continue
        out = f"data/raw/s1_20260716/{item_id.replace('_rtc','')}.tif"
        profile = dict(driver="GTiff", width=DST_W, height=DST_H, count=1, dtype="float32",
                       crs=DST_CRS, transform=DST_TRANSFORM, nodata=float("nan"),
                       compress="deflate", tiled=True, blockxsize=512, blockysize=512)
        with rasterio.open(out, "w", **profile) as ds:
            ds.write(dst_arr, 1)
            ds.set_band_description(1, "VV_linear_RTC")
        sha = sha256_file(out)
        size = os.path.getsize(out)
        print(f"  saved {out} ({size/1e6:.0f} MB) sha256={sha[:16]}...", flush=True)
        log["files"].append({"path": out, "sha256": sha, "size_bytes": size})
        log["sources"].append({
            "dataset": "Sentinel-1 RTC (GRD, IW, VV)", "item_id": item_id,
            "datetime": it["properties"]["datetime"], "platform": it["properties"].get("platform"),
            "epsg": it["properties"].get("proj:code"), "polarization": "VV",
            "license": "Copernicus Sentinel data / ASF RTC: free, open (ESA + ASF)",
            "provider": "Microsoft Planetary Computer STAC", "collection": "sentinel-1-rtc",
        })
        del dst_arr

    with open("data/raw/download_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"DONE in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
