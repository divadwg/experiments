"""Pack each candidate's six evidence clips into one sprite and add locator coordinates."""
import json
from PIL import Image, ImageDraw
from pyproj import Transformer
from config import DATA, BBOX_BNG
import masks
APP = DATA.parent / "app"; ORDER = ["dry", "green", "anomaly", "lidar", "aerial", "oldmap"]
(APP / "sprites").mkdir(exist_ok=True)
t = Transformer.from_crs(4326, 27700, always_xy=True)
minx, miny, maxx, maxy = BBOX_BNG
C = json.load(open(APP / "candidates.json"))
for c in C:
    sp = Image.new("RGB", (300 * 6, 300), (205, 208, 200))
    for i, k in enumerate(ORDER):
        ev = c["evidence"].get(k)
        if ev: sp.paste(Image.open(APP / ev["src"]).convert("RGB").resize((300, 300)), (i * 300, 0))
        else: ImageDraw.Draw(sp).text((i * 300 + 70, 140), "No clear image", fill=(90, 90, 90))
    sp.save(APP / "sprites" / f"{c['id']}.jpg", "JPEG", quality=80)
    c["sprite"] = f"sprites/{c['id']}.jpg"
    c["panels"] = [dict(key=k, date=(c["evidence"].get(k) or {}).get("date"), present=k in c["evidence"]) for k in ORDER]
    x, y = t.transform(c["lon"], c["lat"])
    c["fx"], c["fy"] = round((x - minx) / (maxx - minx), 4), round((maxy - y) / (maxy - miny), 4)
    del c["evidence"]
labels = []
for g, name, kind in masks.places():
    if kind in ("town", "village") and minx < g.x < maxx and miny < g.y < maxy:
        labels.append(dict(name=name, kind=kind, fx=round((g.x - minx) / (maxx - minx), 4), fy=round((maxy - g.y) / (maxy - miny), 4)))
json.dump(dict(area=dict(name="Upper Thames gravels: Lechlade, Fairford and Kempsford", km=[16, 14],
                         bbox_bng=BBOX_BNG, drought=["2026-07-09", "2026-09-06"]),
               places=labels, candidates=C), open(APP / "candidates.json", "w"), separators=(",", ":"))
print(len(C), "sprites;", len(labels), "place labels", [l["name"] for l in labels])
