import json, requests, time

UA = {"User-Agent": "APMCM2026-research-agent/1.0 (offline academic work)"}

# 1) Nominatim search
url = "https://nominatim.openstreetmap.org/search"
params = {"q": "横州市, 广西, 中国", "format": "json", "polygon_geojson": 1, "limit": 5, "accept-language": "zh,en"}
r = requests.get(url, params=params, headers=UA, timeout=60)
r.raise_for_status()
res = r.json()
print("Nominatim results:", len(res))
for x in res:
    print("-", x.get("display_name"), "| type:", x.get("type"), "| class:", x.get("class"),
          "| bbox:", x.get("boundingbox"), "| geojson:", (x.get("geojson") or {}).get("type"))

# 2) Overpass fallback if needed
if not any((x.get("geojson") or {}).get("type") in ("Polygon", "MultiPolygon") for x in res):
    print("No polygon in Nominatim; trying Overpass...")
    q = '[out:json][timeout:120];rel["boundary"="administrative"]["name"="横州市"];out geom;'
    for host in ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]:
        try:
            r = requests.post(host, data={"data": q}, headers=UA, timeout=180)
            print(host, "->", r.status_code, "bytes:", len(r.content))
            if r.status_code == 200:
                js = r.json()
                print("elements:", len(js.get("elements", [])))
                for el in js.get("elements", [])[:3]:
                    print("id:", el.get("id"), "tags:", {k: v for k, v in el.get("tags", {}).items() if k in ("name", "name:en", "admin_level", "boundary")}, "members:", len(el.get("members", [])))
                break
        except Exception as e:
            print(host, "ERR", type(e).__name__, str(e)[:200])
