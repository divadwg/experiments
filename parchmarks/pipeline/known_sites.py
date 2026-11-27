"""Download known heritage features in the study area (open data, OGL):
 - Historic England Aerial Investigation & Mapping (AIM): Detailed_Mapping, Monument_Extents, Project_Area
 - NHLE: Scheduled Monuments, Listed Building points, Parks and Gardens
 - OpenStreetMap modern features (buildings, roads, sports pitches, water, golf, tracks) for false-positive filtering
"""
import json, time, requests
from config import BBOX_BNG, DATA
HE = "https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services"
LAYERS = {"aim_detail": "HE_AIM_data/FeatureServer/0", "aim_monuments": "HE_AIM_data/FeatureServer/1",
          "aim_projects": "HE_AIM_data/FeatureServer/2",
          "nhle_scheduled": "National_Heritage_List_for_England_NHLE_v02_VIEW/FeatureServer/6",
          "nhle_listed": "National_Heritage_List_for_England_NHLE_v02_VIEW/FeatureServer/0",
          "nhle_parks": "National_Heritage_List_for_England_NHLE_v02_VIEW/FeatureServer/7"}

def esri(layer, pad=2000):
    minx, miny, maxx, maxy = BBOX_BNG
    feats, off = [], 0
    while True:
        r = requests.get(f"{HE}/{layer}/query", params=dict(
            geometry=f"{minx-pad},{miny-pad},{maxx+pad},{maxy+pad}", geometryType="esriGeometryEnvelope",
            inSR=27700, outSR=27700, spatialRel="esriSpatialRelIntersects", outFields="*",
            resultOffset=off, resultRecordCount=1000, f="geojson"), timeout=120).json()
        fs = r.get("features", []); feats += fs
        if len(fs) < 1000: break
        off += len(fs)
    return {"type": "FeatureCollection", "features": feats}

OVERPASS = """[out:json][timeout:180];(
 way["building"]({b}); way["highway"]({b}); way["leisure"~"pitch|golf_course|sports_centre|track|stadium"]({b});
 way["natural"="water"]({b}); way["waterway"]({b}); way["landuse"~"residential|industrial|quarry|military|landfill|cemetery|farmyard"]({b});
 way["power"]({b}); way["man_made"]({b}); way["aeroway"]({b}); way["barrier"]({b});
 node["place"]({b}); node["historic"]({b}); way["historic"]({b});
);out geom tags;"""

if __name__ == "__main__":
    for k, l in LAYERS.items():
        fc = esri(l); json.dump(fc, open(DATA / f"{k}.geojson", "w")); print(k, len(fc["features"]))
    from pyproj import Transformer
    t = Transformer.from_crs(27700, 4326, always_xy=True)
    minx, miny, maxx, maxy = BBOX_BNG
    lo0, la0 = t.transform(minx - 1500, miny - 1500); lo1, la1 = t.transform(maxx + 1500, maxy + 1500)
    b = f"{la0},{lo0},{la1},{lo1}"
    for url in ["https://overpass.private.coffee/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter", "https://overpass-api.de/api/interpreter"]:
        try:
            r = requests.post(url, data={"data": OVERPASS.format(b=b)}, timeout=240); r.raise_for_status()
            json.dump(r.json(), open(DATA / "osm.json", "w")); print("osm", len(r.json()["elements"])); break
        except Exception as e:
            print("overpass fail", url, e)
