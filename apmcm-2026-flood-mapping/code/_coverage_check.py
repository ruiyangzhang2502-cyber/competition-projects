import json, requests, time
import geopandas as gpd
from shapely.geometry import shape
from pyproj import CRS

UA = {"User-Agent": "APMCM2026-research-agent/1.0 (offline academic work)"}
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"

# --- 1) save Hengzhou boundary from Nominatim ---
url = "https://nominatim.openstreetmap.org/search"
params = {"q": "横州市, 广西, 中国", "format": "json", "polygon_geojson": 1, "limit": 5, "accept-language": "zh,en"}
r = requests.get(url, params=params, headers=UA, timeout=60); r.raise_for_status()
res = r.json()
poly = next(x for x in res if (x.get("geojson") or {}).get("type") in ("Polygon", "MultiPolygon"))
gj = {"type": "FeatureCollection", "features": [{
    "type": "Feature",
    "properties": {"name": poly["display_name"], "osm_type": poly.get("osm_type"), "osm_id": poly.get("osm_id"),
                    "source": "OpenStreetMap via Nominatim", "license": "ODbL 1.0", "fetched": time.strftime("%Y-%m-%d")},
    "geometry": poly["geojson"]}]}
with open("data/raw/osm/hengzhou_boundary_nominatim.geojson", "w", encoding="utf-8") as f:
    json.dump(gj, f, ensure_ascii=False)
gdf = gpd.GeoDataFrame.from_features(gj["features"], crs="EPSG:4326")
geom = gdf.geometry.iloc[0]
print("geometry type:", geom.geom_type, "| valid:", geom.is_valid)
print("parts:", len(geom.geoms) if geom.geom_type == "MultiPolygon" else 1)
print("vertices:", sum(len(p.exterior.coords) + sum(len(r.coords) for r in p.interiors) for p in (geom.geoms if geom.geom_type=="MultiPolygon" else [geom])))

# --- 2) area in EPSG:32649 & equal-area check ---
for crs in ("EPSG:32649", "EPSG:6933"):
    a = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(crs).area.iloc[0] / 1e6
    print(f"area in {crs}: {a:.1f} km2")
print("target denominator: 3452.8 km2")

# --- 3) STAC item footprints vs boundary ---
def stac_items(collection, dt, limit=50):
    body = {"collections": [collection], "bbox": [108.79, 22.48, 109.62, 23.14], "datetime": dt, "limit": limit}
    rr = requests.post(STAC, json=body, timeout=60); rr.raise_for_status()
    return rr.json()["features"]

s2 = [x for x in stac_items("sentinel-2-l2a", "2026-07-13T00:00:00Z/2026-07-13T23:59:59Z")
      if x["properties"].get("s2:mgrs_tile") in ("49QCF", "49QCE", "49QBF", "49QBE")]
s1 = stac_items("sentinel-1-rtc", "2026-07-16T00:00:00Z/2026-07-16T23:59:59Z")

print("\n--- S2 07-13 candidate tiles ---")
for it in s2:
    b = it["bbox"]
    foot = shape(it["geometry"])
    inter = gpd.GeoSeries([foot], crs="EPSG:4326").intersection(gpd.GeoSeries([geom], crs="EPSG:4326")).iloc[0]
    frac = 0.0
    if not inter.is_empty:
        inter_proj = gpd.GeoSeries([inter], crs="EPSG:4326").to_crs("EPSG:32649").area.iloc[0] / 1e6
        frac = inter_proj
    print(it["id"], "| tile:", it["properties"].get("s2:mgrs_tile"), "| cloud:", it["properties"].get("eo:cloud_cover"),
          "| bbox:", [round(v,3) for v in b], "| overlap_km2: %.1f" % frac)

print("\n--- S1 RTC 07-16 ---")
for it in s1:
    print(it["id"], "| bbox:", [round(v,3) for v in it["bbox"]],
          "| assets:", list(it["assets"].keys())[:12])
