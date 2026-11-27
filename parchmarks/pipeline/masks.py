"""Rasterise OSM modern features and known heritage polygons onto a grid."""
import json, numpy as np
from shapely.geometry import shape, LineString, Polygon, Point
from shapely.ops import transform as stransform
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from config import DATA, BBOX_BNG

_t = Transformer.from_crs(4326, 27700, always_xy=True)
BUF = {"building": 6, "highway": 7, "barrier": 3, "waterway": 5, "natural": 3, "man_made": 8,
       "power": 3, "aeroway": 10, "leisure": 3, "landuse": 0}

def osm_modern():
    out = []
    for el in json.load(open(DATA / "osm.json"))["elements"]:
        if el["type"] != "way" or "geometry" not in el: continue
        tags = el.get("tags", {})
        key = next((k for k in BUF if k in tags), None)
        if key is None: continue
        xy = [_t.transform(p["lon"], p["lat"]) for p in el["geometry"]]
        if len(xy) < 2: continue
        closed = xy[0] == xy[-1] and len(xy) >= 4
        g = Polygon(xy) if closed and key in ("building", "leisure", "landuse", "natural", "aeroway") else LineString(xy)
        out.append((g.buffer(max(BUF[key], 1)), key, tags))
    return out

def osm_historic():
    out = []
    for el in json.load(open(DATA / "osm.json"))["elements"]:
        tags = el.get("tags", {})
        if "historic" not in tags: continue
        if el["type"] == "node": out.append((Point(*_t.transform(el["lon"], el["lat"])), tags))
        elif "geometry" in el:
            xy = [_t.transform(p["lon"], p["lat"]) for p in el["geometry"]]
            if len(xy) >= 2: out.append((LineString(xy).centroid, tags))
    return out

def places():
    return [(Point(*_t.transform(e["lon"], e["lat"])), e["tags"].get("name"), e["tags"].get("place"))
            for e in json.load(open(DATA / "osm.json"))["elements"]
            if e["type"] == "node" and "place" in e.get("tags", {}) and e["tags"].get("name")]

def known_heritage():
    out = []
    for name in ["aim_detail", "aim_monuments", "nhle_scheduled"]:
        for f in json.load(open(DATA / f"{name}.geojson"))["features"]:
            if f["geometry"]: out.append((shape(f["geometry"]), name, f["properties"]))
    return out

def raster(geoms, res, buffer=0):
    minx, miny, maxx, maxy = BBOX_BNG
    T = from_origin(minx, maxy, res, res)
    shp = (int((maxy - miny) / res), int((maxx - minx) / res))
    gs = [g.buffer(buffer) if buffer else g for g in geoms]
    return rasterize(((g, 1) for g in gs if not g.is_empty), out_shape=shp, transform=T, fill=0, dtype="uint8").astype(bool)
