"""Select candidates for review, render evidence clips, cross-reference history, write app/candidates.json."""
import json, io, math, time, concurrent.futures as cf
import numpy as np, requests
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import Point
from pyproj import Transformer
from config import DATA, BBOX_BNG, BASELINE, DROUGHT
import masks

APP = DATA.parent / "app"; CH = APP / "chips"
minx, miny, maxx, maxy = BBOX_BNG
to_ll = Transformer.from_crs(27700, 4326, always_xy=True)

raw = json.load(open(DATA / "candidates_raw.json"))
s2 = [c for c in raw if "s2" in c["sources"]]
lid = sorted([c for c in raw if c["sources"] == ["lidar"] and not c["known"]], key=lambda c: -c["score"])[:15]
sel = sorted(s2, key=lambda c: -c["score"]) + lid
print("selected", len(sel))

S = np.load(DATA / "s2_stack.npz"); dates = S["dates"]
ndvi = (S["nir"].astype(float) - S["red"]) / (S["nir"].astype(float) + S["red"] + 1e-6)
clear = np.isin(S["scl"], [4, 5])
F = np.load(DATA / "s2_fields.npz"); z, fields = F["z"], F["fields"]
L = np.load(DATA / "lidar.npz"); lrm = L["lrm_cm"]
dry = (dates >= DROUGHT[0]) & (dates <= DROUGHT[1]); base = (dates >= BASELINE[0]) & (dates <= BASELINE[1])

def gridref(x, y, digits=6):
    L = "ABCDEFGHJKLMNOPQRSTUVWXYZ"; e100, n100 = int(x // 100000), int(y // 100000)
    l1 = (19 - n100) - (19 - n100) % 5 + (e100 + 10) // 5; l2 = (19 - n100) * 5 % 25 + e100 % 5
    h = digits // 2
    return f"{L[l1]}{L[l2]} {int(x % 100000) // 10 ** (5 - h):0{h}d} {int(y % 100000) // 10 ** (5 - h):0{h}d}"

def rgb_window(i, r, c, half):
    def band(b):
        a = S[b][i, max(r - half, 0):r + half, max(c - half, 0):c + half].astype(float); return a
    rgb = np.stack([band("red"), band("green"), band("blue")], -1)
    lo, hi = np.percentile(rgb, 2), np.percentile(rgb, 98)
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1) ** 0.85

def save(arr_or_im, name, size=300, marker=None, q=82):
    im = arr_or_im if isinstance(arr_or_im, Image.Image) else Image.fromarray((np.clip(arr_or_im, 0, 1) * 255).astype(np.uint8))
    im = im.convert("RGB").resize((size, size), Image.BICUBIC)
    if marker:
        d = ImageDraw.Draw(im); cx = cy = size / 2; rr = marker * size
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(255, 214, 0), width=2)
    im.save(CH / name, "JPEG", quality=q); return f"chips/{name}"

def tiles(url, lon, lat, zoom, half_m, out_px, sub=False):
    n = 2 ** zoom
    fx = (lon + 180) / 360 * n; fy = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    mpp = 156543.03 * math.cos(math.radians(lat)) / n
    half_px = half_m / mpp
    x0, x1 = int(fx - half_px / 256) , int(fx + half_px / 256)
    y0, y1 = int(fy - half_px / 256), int(fy + half_px / 256)
    canvas = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256), (200, 200, 200))
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            for a in range(3):
                try:
                    rq = requests.get(url.format(z=zoom, x=tx, y=ty), timeout=30, headers={"User-Agent": "parchmark-prototype"})
                    if rq.status_code == 200:
                        canvas.paste(Image.open(io.BytesIO(rq.content)).convert("RGB"), ((tx - x0) * 256, (ty - y0) * 256))
                    break
                except Exception: time.sleep(1 + a)
    px, py = (fx - x0) * 256, (fy - y0) * 256
    return canvas.crop((int(px - half_px), int(py - half_px), int(px + half_px), int(py + half_px)))

ESRI = "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
NLS = "https://mapseries-tilesets.s3.amazonaws.com/1inch_2nd_ed/{z}/{x}/{y}.png"

# ---- context layers ----
known = masks.known_heritage(); places = masks.places(); hist = masks.osm_historic()
listed = json.load(open(DATA / "nhle_listed.geojson"))["features"]

def context(x, y):
    p = Point(x, y)
    near_places = sorted(((p.distance(g), n, k) for g, n, k in places), key=lambda t: t[0])[:3]
    aim = {}
    for g, layer, pr in known:
        d = p.distance(g)
        if layer != "nhle_scheduled" and d < 1500 and pr.get("MONUMENT_TYPE"):
            key = (pr["MONUMENT_TYPE"], pr.get("PERIOD"))
            aim[key] = min(aim.get(key, 1e9), d)
    sched = sorted(((p.distance(g), pr.get("Name"), pr.get("ListEntry"), pr.get("hyperlink")) for g, layer, pr in known
                    if layer == "nhle_scheduled" and p.distance(g) < 3000), key=lambda t: t[0])[:3]
    churches = sorted(((p.distance(Point(*f["geometry"]["coordinates"][:2])), f["properties"].get("Name")) for f in listed
                       if f["geometry"] and "church" in (f["properties"].get("Name") or "").lower()), key=lambda t: t[0])[:1]
    return dict(places=[dict(name=n, kind=k, dist_m=round(d)) for d, n, k in near_places],
                mapped_nearby=[dict(type=t.replace("\\", " / ").title(), period=(pr or "").replace("\\", " / ").title(), dist_m=round(d))
                               for (t, pr), d in sorted(aim.items(), key=lambda kv: kv[1])[:6]],
                scheduled_nearby=[dict(name=n, entry=e, url=u, dist_m=round(d)) for d, n, e, u in sched],
                nearest_church=[dict(name=n, dist_m=round(d)) for d, n in churches],
                osm_historic=[dict(kind=t.get("historic"), name=t.get("name")) for g, t in hist if p.distance(g) < 300][:3])

def interpret(m, ctx):
    """Rule-based first guess from shape, sign and setting. Lists the readings a reviewer should weigh."""
    ideas, checks = [], []
    if m["src"] == "s2":
        lin = m["elongation"] > 3 and m["length_m"] > 70
        pos = m["sign"].startswith("parched")
        if lin and pos:
            ideas += ["Buried road, trackway or causeway (compacted metalling parches first)",
                      "Removed field boundary or old hedge bank",
                      "Modern buried pipeline or cable trench"]
            checks += ["Does the line match a boundary on the 1890s map? Then it is a removed field boundary.",
                       "Is it dead straight for a long way, crossing several fields? That suggests a pipeline or a Roman road."]
        elif lin and not pos:
            ideas += ["Infilled ditch: enclosure side, boundary ditch or drove-way",
                      "Silted former stream channel (palaeochannel), common on these gravels",
                      "Modern land drain"]
            checks += ["A sinuous line is more likely a natural channel; straight or angular suggests a dug ditch."]
        elif pos:
            ideas += ["Buried stone footings or a yard surface (villa or farmstead)",
                      "Gravel island or shallow soil over the terrace (natural)",
                      "Recent disturbance: old track, feeder site, spoil"]
            checks += ["Look for right angles or rectangles in the drought image: those suggest buildings."]
        else:
            ideas += ["Infilled pit, pond or ditch terminal (retains water, grass stays green)",
                      "Ring ditch of a ploughed-out barrow if it forms a circle",
                      "Water trough, dung heap or feeding area (modern, check the 2022 imagery)"]
            checks += ["A green ring 15 to 40 m across is the classic barrow signature on Thames gravels."]
        if m["area_m2"] >= 3000 and not lin:
            ideas.insert(0, "Large enclosure or settlement area (Iron Age or Romano-British)")
    else:
        ideas += ["Ploughed-down round barrow (Bronze Age burial mound)",
                  "Medieval or later spoil, mill mound or windmill mound",
                  "Modern heap or levelled farm feature"]
        checks += ["Real barrows are smooth domes, often with a faint surrounding ditch in the LiDAR."]
    mapped_types = " ".join(d["type"].lower() for d in ctx["mapped_nearby"])
    if "ring ditch" in mapped_types or "barrow" in mapped_types:
        ideas.append("Part of a known barrow cemetery nearby (mapped ring ditches within 1.5 km)")
    if "enclosure" in mapped_types:
        ideas.append("Outlier of a known enclosure complex nearby")
    if "ridge and furrow" in mapped_types and m["src"] == "s2" and m.get("elongation", 1) > 3:
        checks.append("Medieval ridge and furrow is mapped nearby: parallel stripes 5 to 10 m apart are ploughing, not a monument.")
    return ideas[:5], checks[:3]

def series_at(r, c):
    out = []
    for i, d in enumerate(dates):
        fid = fields[r, c]
        if fid == 0 or not clear[i, r, c]: continue
        m = (fields == fid) & clear[i]
        if m.sum() < 20: continue
        win = ndvi[i, max(r - 1, 0):r + 2, max(c - 1, 0):c + 2][clear[i, max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]]
        out.append([str(d), round(float(np.median(ndvi[i][m])), 3), round(float(win.mean()), 3)])
    return out

def build(k_c):
    k, cand = k_c
    m = cand["members"][0] if cand["members"][0]["src"] == "s2" or cand["sources"] == ["lidar"] else cand["members"][0]
    x, y = cand["x"], cand["y"]; lon, lat = to_ll.transform(x, y)
    cid = f"LT{k + 1:03d}"; r10, c10 = int((maxy - y) / 10), int((x - minx) / 10)
    # best drought date: clear and strongest local contrast
    best_i, best_v = None, -1
    for i in np.where(dry)[0]:
        if clear[i, max(r10 - 32, 0):r10 + 32, max(c10 - 32, 0):c10 + 32].mean() < 0.97: continue
        v = abs(ndvi[i, r10, c10] - np.median(ndvi[i, max(r10 - 6, 0):r10 + 7, max(c10 - 6, 0):c10 + 7]))
        if v > best_v: best_v, best_i = v, i
    green_i = max((i for i in np.where(base)[0] if clear[i, max(r10 - 30, 0):r10 + 30, max(c10 - 30, 0):c10 + 30].mean() > 0.95),
                  key=lambda i: dates[i], default=None)
    ev = {}
    if best_i is not None:
        ev["dry"] = dict(src=save(rgb_window(best_i, r10, c10, 32), f"{cid}_dry.jpg", marker=0.12), date=str(dates[best_i]))
    if green_i is not None:
        ev["green"] = dict(src=save(rgb_window(green_i, r10, c10, 32), f"{cid}_green.jpg", marker=0.12), date=str(dates[green_i]))
    zw = z[max(r10 - 32, 0):r10 + 32, max(c10 - 32, 0):c10 + 32]
    zv = np.clip((np.nan_to_num(zw) + 5) / 10, 0, 1)
    zrgb = np.stack([0.55 + 0.45 * zv, 0.5 + 0.5 * zv, 0.62 - 0.1 * zv], -1) * np.isfinite(zw)[..., None] + (~np.isfinite(zw))[..., None] * np.array([0.82, 0.83, 0.86])
    zrgb = np.where((zw > 3)[..., None], [0.96, 0.62, 0.05], zrgb); zrgb = np.where((zw < -3)[..., None], [0.05, 0.55, 0.75], zrgb)
    ev["anomaly"] = dict(src=save(Image.fromarray((zrgb * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST), f"{cid}_anom.jpg", marker=0.12))
    r1, c1 = int(maxy - y), int(x - minx)
    lw = lrm[max(r1 - 120, 0):r1 + 120, max(c1 - 120, 0):c1 + 120].astype(float) / 100
    ev["lidar"] = dict(src=save(np.clip((lw + 0.35) / 0.7, 0, 1), f"{cid}_lidar.jpg", marker=0.1))
    if (CH / f"{cid}_aerial.jpg").exists(): ev["aerial"] = dict(src=f"chips/{cid}_aerial.jpg", date="2022-06-15")
    else:
      try:
        ev["aerial"] = dict(src=save(tiles(ESRI, lon, lat, 18, 160, 300), f"{cid}_aerial.jpg", marker=0.1), date="2022-06-15")
      except Exception as e: print("esri fail", cid, e)
    if (CH / f"{cid}_oldmap.jpg").exists(): ev["oldmap"] = dict(src=f"chips/{cid}_oldmap.jpg", date="c. 1890s")
    else:
      try:
        ev["oldmap"] = dict(src=save(tiles(NLS, lon, lat, 15, 640, 300), f"{cid}_oldmap.jpg", marker=0.05), date="c. 1890s")
      except Exception as e: print("nls fail", cid, e)
    ctx = context(x, y)
    ideas, checks = interpret(m, ctx)
    known_hit = cand["known"][0] if cand["known"] else None
    return dict(id=cid, method="Sentinel-2 parchmark" if "s2" in cand["sources"] else "LiDAR mound",
                sources=cand["sources"], gridref_1km=gridref(x, y, 4), gridref=gridref(x, y, 8),
                lat=round(lat, 5), lon=round(lon, 5),
                metrics={k_: (round(v, 2) if isinstance(v, float) else v) for k_, v in m.items()
                         if k_ in ("sign", "area_m2", "peak_z", "consistency", "elongation", "length_m", "radius_m", "amp_m", "sectors", "score")},
                control=bool(known_hit),
                control_label=(f"{(known_hit['type'] or 'Mapped feature').title()}" + (f", {known_hit['period'].replace(chr(92), ' / ').title()}" if known_hit and known_hit.get("period") else "")) if known_hit else None,
                control_url=known_hit.get("url") if known_hit else None,
                evidence=ev, series=series_at(r10, c10) if fields[r10, c10] else [],
                context=ctx, ideas=ideas, checks=checks)

with cf.ThreadPoolExecutor(6) as ex:
    out = list(ex.map(build, enumerate(sel)))
json.dump(out, open(APP / "candidates.json", "w"), separators=(",", ":"))
print("wrote", len(out), "controls", sum(o["control"] for o in out))
