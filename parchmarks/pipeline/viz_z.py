import numpy as np, json, sys
from PIL import Image, ImageDraw
from config import DATA, BBOX_BNG
f = np.load(DATA / "s2_fields.npz"); z = f["z"]
x0, y0, x1, y1 = [int(v) for v in sys.argv[1:5]]; S = 4
minx, miny, maxx, maxy = BBOX_BNG
c0, c1 = (x0 - minx) // 10, (x1 - minx) // 10; r0, r1 = (maxy - y1) // 10, (maxy - y0) // 10
sub = z[r0:r1, c0:c1]; ok = np.isfinite(sub); v = np.clip((np.nan_to_num(sub) + 4) / 8, 0, 1)
rgb = np.stack([v, v, v], -1); rgb[~ok] = [0.25, 0.3, 0.45]
rgb[ok & (sub > 3.5)] = [1, 0.85, 0]; rgb[ok & (sub < -3.5)] = [0, 0.9, 1]
im = Image.fromarray((rgb * 255).astype(np.uint8)).resize(((c1 - c0) * S, (r1 - r0) * S), Image.NEAREST)
dr = ImageDraw.Draw(im)
for name, col in [("aim_detail", (255, 40, 40)), ("nhle_scheduled", (255, 0, 255))]:
    for ft in json.load(open(DATA / f"{name}.geojson"))["features"]:
        g = ft["geometry"]; polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for p in polys:
            pts = [((x - x0) / 10 * S, (y1 - y) / 10 * S) for x, y in p[0]]
            dr.line(pts + pts[:1], fill=col, width=2)
im.save(sys.argv[5])
