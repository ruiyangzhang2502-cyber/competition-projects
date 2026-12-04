"""Download Q4 exposure features from OSM via Overpass (block-wise).

Blocks: 5 x 4 tiles of ~0.17 deg covering Hengzhou bbox.
Per block: one POI query (buildings out center + hospitals/shelters/schools) and one road query (out geom).
Raw JSON saved under data/raw/osm/blocks/.
"""
import os
import time
import json
import requests

UA = {"User-Agent": "APMCM2026-research-agent/1.0 (academic modeling)"}
ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
LON_EDGES = [108.78, 108.95, 109.12, 109.29, 109.46, 109.63]
LAT_EDGES = [22.47, 22.64, 22.81, 22.98, 23.15]
OUT_DIR = "data/raw/osm/blocks"
MAX_TIME = 240
OVERPASS_TIMEOUT = 180


def query(q, tag):
    for ep in ENDPOINTS:
        for attempt in range(3):
            try:
                t0 = time.time()
                r = requests.post(ep, data={"data": q}, headers=UA, timeout=MAX_TIME)
                if r.status_code == 200 and r.text.lstrip().startswith("{"):
                    print(f"    {tag}: {len(r.content)/1e3:.0f} kB in {time.time()-t0:.0f}s ({ep.split('/')[2]})", flush=True)
                    return r.json()
                print(f"    {tag}: HTTP {r.status_code} from {ep} (attempt {attempt+1})", flush=True)
            except Exception as e:
                print(f"    {tag}: {type(e).__name__} {str(e)[:120]} (attempt {attempt+1})", flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    log = {"source": "OpenStreetMap via Overpass API", "license": "ODbL 1.0",
           "fetched": time.strftime("%Y-%m-%d"), "blocks": []}
    n = 0
    for i, (s, nn) in enumerate(zip(LAT_EDGES[:-1], LAT_EDGES[1:])):
        for j, (w, e) in enumerate(zip(LON_EDGES[:-1], LON_EDGES[1:])):
            n += 1
            block_id = f"b{i}{j}"
            bbox = f"{s},{w},{nn},{e}"
            poi_f = f"{OUT_DIR}/{block_id}_poi.json"
            road_f = f"{OUT_DIR}/{block_id}_roads.json"
            if os.path.exists(poi_f) and os.path.exists(road_f):
                print(f"[{n}/20] {block_id}: cached", flush=True)
                log["blocks"].append({"id": block_id, "bbox": [s, w, nn, e]})
                continue
            print(f"[{n}/20] {block_id} bbox={bbox}", flush=True)
            q_poi = f"""[out:json][timeout:{OVERPASS_TIMEOUT}];
(
  way["building"]({bbox});
  node["amenity"~"hospital|clinic|doctors|pharmacy"]({bbox});
  way["amenity"~"hospital|clinic|doctors|pharmacy"]({bbox});
  node["emergency"="assembly_point"]({bbox});
  node["shelter"]({bbox});
  way["shelter"]({bbox});
  node["amenity"="school"]({bbox});
  way["amenity"="school"]({bbox});
);
out center;"""
            q_road = f"""[out:json][timeout:{OVERPASS_TIMEOUT}];
way["highway"]({bbox});
out geom;"""
            jp = query(q_poi, block_id + "_poi")
            if jp is not None:
                json.dump(jp, open(poi_f, "w", encoding="utf-8"), ensure_ascii=False)
            jr = query(q_road, block_id + "_roads")
            if jr is not None:
                json.dump(jr, open(road_f, "w", encoding="utf-8"), ensure_ascii=False)
            log["blocks"].append({"id": block_id, "bbox": [s, w, nn, e],
                                  "poi_ok": jp is not None, "road_ok": jr is not None})
    json.dump(log, open("data/raw/osm/q4_osm_download_log.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
