"""Find candidate features from (a) Sentinel-2 drought parchmarks and (b) LiDAR rings and mounds,
then separate them into 'known' (overlapping mapped heritage) and 'unmapped'."""
import json, numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from shapely.geometry import Point, MultiPoint
from shapely.strtree import STRtree
from pyproj import Transformer
from config import DATA, BBOX_BNG
import masks

minx, miny, maxx, maxy = BBOX_BNG
to_ll = Transformer.from_crs(27700, 4326, always_xy=True)

def px2bng(r, c, res): return minx + (c + 0.5) * res, maxy - (r + 0.5) * res

modern = masks.osm_modern()
modern10 = masks.raster([g for g, k, t in modern if k != "landuse" or t.get("landuse") in
                         ("residential", "industrial", "quarry", "landfill", "cemetery", "farmyard", "military")], 10)

# ---------- (a) Sentinel-2 parchmarks ----------
F = np.load(DATA / "s2_fields.npz"); z, consist, fields = F["z"], F["consist"], F["fields"]
dist = ndi.distance_transform_edt(fields > 0)
s2c = []
for sign in (1, -1):
    zz = np.nan_to_num(z * sign)
    grow = (zz >= 3.0) & (consist >= 0.6) & ~modern10
    lab, n = ndi.label(grow, structure=np.ones((3, 3)))
    seeds = np.unique(lab[(zz >= 4.5) & grow]); seeds = seeds[seeds > 0]
    objs = ndi.find_objects(lab)
    for i in seeds:
        sl = objs[i - 1]; m = lab[sl] == i
        area = int(m.sum())
        if area < 2 or area > 400: continue
        rr, cc = np.nonzero(m); rr = rr + sl[0].start; cc = cc + sl[1].start
        edge_frac = float((dist[rr, cc] <= 1.5).mean())
        if edge_frac > 0.4 or dist[int(rr.mean()), int(cc.mean())] < 2: continue
        if len(np.unique(fields[rr, cc])) > 1: continue
        if area >= 3:
            ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([rr, cc]).astype(float)) + 1e-3 * np.eye(2)))
            elong = float(np.sqrt(ev[1] / ev[0]))
        else: elong = 1.0
        zs = zz[rr, cc]
        x, y = px2bng(rr.mean(), cc.mean(), 10)
        s2c.append(dict(src="s2", x=x, y=y, sign="parched (positive)" if sign > 0 else "greener (negative)",
                        area_m2=area * 100, peak_z=float(zs.max()), mean_z=float(zs.mean()),
                        consistency=float(consist[rr, cc].mean()), edge_frac=edge_frac, elongation=elong,
                        length_m=float(10 * (np.ptp(rr) ** 2 + np.ptp(cc) ** 2) ** 0.5 + 10),
                        score=float(zs.max() * np.sqrt(area) * consist[rr, cc].mean() * (1 - edge_frac))))
print("s2 candidates", len(s2c))

# ---------- (b) LiDAR ring ditches and mounds (2 m grid) ----------
L = np.load(DATA / "lidar.npz"); lrm = L["lrm_cm"].astype(np.float32) / 100; valid = L["valid"]
lrm2 = lrm.reshape(lrm.shape[0] // 2, 2, lrm.shape[1] // 2, 2).mean((1, 3))
valid2 = valid.reshape(valid.shape[0] // 2, 2, valid.shape[1] // 2, 2).all((1, 3))
modern2 = masks.raster([g for g, k, t in modern], 2)
open_land = np.repeat(np.repeat(np.isin(np.load(DATA / "s2_anomaly.npz")["wc"], [30, 40]), 5, 0), 5, 1)
ok2 = valid2 & ~modern2 & open_land
noise = np.sqrt(np.maximum(ndi.uniform_filter(lrm2 ** 2, 25) - ndi.uniform_filter(lrm2, 25) ** 2, 1e-6))

def disc(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]; return (x * x + y * y) <= r * r
def ring_kernel(r_m, w_m=3):
    r, w = r_m / 2, max(w_m / 2, 1); R = int(r + w + 4)
    y, x = np.mgrid[-R:R + 1, -R:R + 1]; d = np.hypot(x, y)
    ring = (np.abs(d - r) <= w / 2).astype(float); inner = (d <= r - w).astype(float); outer = ((d > r + w) & (d <= r + w + 4)).astype(float)
    k = ring / ring.sum() - 0.5 * inner / max(inner.sum(), 1) - 0.5 * outer / outer.sum()
    return k
def mound_kernel(r_m):
    r = r_m / 2; R = int(r + 5)
    y, x = np.mgrid[-R:R + 1, -R:R + 1]; d = np.hypot(x, y)
    inn = (d <= r).astype(float); out = ((d > r + 1) & (d <= r + 5)).astype(float)
    return inn / inn.sum() - out / out.sum()

lc = []
yy, xx = np.mgrid[-40:41, -40:41]; DD = np.hypot(xx, yy); ANG = (np.arctan2(yy, xx) + np.pi) / (2 * np.pi) * 8 // 1 % 8
def sectors(r, c, rad, kind):
    if r < 40 or c < 40 or r >= lrm2.shape[0] - 40 or c >= lrm2.shape[1] - 40: return 0, 0
    w = lrm2[r - 40:r + 41, c - 40:c + 41]; rp = rad / 2
    good, contrast = 0, []
    if kind == "ring ditch":
        inner_all = w[DD <= rp - 2]; outer_all = w[(DD > rp + 2) & (DD <= rp + 6)]
        if abs(np.median(inner_all) - np.median(outer_all)) > 0.1 or inner_all.std() > 0.12: return 0, 0
    else:
        centre = w[DD <= 1.5].mean(); base = w[(DD > rp + 1) & (DD <= rp + 5)].mean()
        h = centre - base
        if not (0.2 <= h <= 2.0) or rp < 4 or h / rp > 0.12: return 0, 0
        prof = [w[np.abs(DD - q) <= 0.7].mean() for q in np.arange(0, rp + 2, 1.0)]
        steps = np.diff(prof)
        if (steps > 0.03).any() or (-steps).max() > 0.35 * h: return 0, 0   # monotonic, no cliff edge
    for s_ in range(8):
        sec = ANG == s_
        if kind == "ring ditch":
            a = w[sec & (np.abs(DD - rp) <= 1)].mean()
            bi = w[sec & (DD <= rp - 2)].mean(); bo = w[sec & (DD > rp + 2) & (DD <= rp + 6)].mean()
            d = min(bi, bo) - a; ok_ = d > 0.03
        else:
            mid = w[sec & (np.abs(DD - rp * 0.5) <= 1)].mean() - base
            d = mid; ok_ = mid > 0.45 * h   # dome, not a spike
        contrast.append(d); good += ok_
    return good, float(np.median(contrast))
for kind, kernels, sign, thr in [("mound", {r: mound_kernel(r) for r in (10, 16, 24)}, 1, 0.2)]:
    best = np.full(lrm2.shape, -np.inf, np.float32); bestr = np.zeros(lrm2.shape, np.uint8)
    for r, k in kernels.items():
        resp = sign * fftconvolve(lrm2, k, mode="same")
        upd = resp > best; best[upd] = resp[upd]; bestr[upd] = r
    best[~ok2] = -np.inf
    peaks = (best == ndi.maximum_filter(best, 15)) & (best > thr)
    pr, pc = np.nonzero(peaks); order = np.argsort(-best[pr, pc])[:3000]
    n_kind = 0
    for r, c in zip(pr[order], pc[order]):
        rad = int(bestr[r, c]); good, med = sectors(r, c, rad, kind)
        if good < (6 if kind == "ring ditch" else 7): continue
        x, y = px2bng(r, c, 2)
        lc.append(dict(src="lidar", kind=kind, x=x, y=y, radius_m=rad / 2, amp_m=float(best[r, c]),
                       sectors=int(good), median_contrast_m=med, local_roughness_m=float(noise[r, c]),
                       score=float(best[r, c] / max(noise[r, c], 0.03) * good / 8 * 5)))
        n_kind += 1
    print(kind, "peaks", len(pr), "kept", n_kind)
print("lidar candidates", len(lc))

# ---------- merge, known/unmapped ----------
known = masks.known_heritage(); kt = STRtree([g for g, _, _ in known])
hist = masks.osm_historic(); ht = STRtree([g for g, _ in hist]) if hist else None
cands = s2c + lc
for c in cands:
    p = Point(c["x"], c["y"])
    hits = [known[i] for i in kt.query(p.buffer(25), predicate="intersects")]
    c["known"] = [dict(layer=n, type=pr.get("MONUMENT_TYPE") or pr.get("Name") or pr.get("NAME"),
                       period=pr.get("PERIOD"), uid=pr.get("HE_UID") or pr.get("ListEntry"),
                       url=pr.get("HE_URL1") or pr.get("hyperlink")) for g, n, pr in hits][:5]
    if ht is not None:
        c["osm_historic"] = [hist[i][1] for i in ht.query(p.buffer(40))][:3]
    lon, lat = to_ll.transform(c["x"], c["y"]); c["lon"], c["lat"] = lon, lat
# cluster S2 + LiDAR detections within 30 m into one candidate
cands.sort(key=lambda c: -c["score"])
groups = []
for c in cands:
    for g in groups:
        if np.hypot(g[0]["x"] - c["x"], g[0]["y"] - c["y"]) < 30: g.append(c); break
    else: groups.append([c])
out = []
for g in groups:
    head = dict(g[0]); head["sources"] = sorted({m["src"] for m in g}); head["members"] = g
    head["known"] = [k for m in g for k in m.get("known", [])]
    out.append(head)
json.dump(out, open(DATA / "candidates_raw.json", "w"), indent=0, default=float)
kn = sum(bool(o["known"]) for o in out)
print("groups", len(out), "known", kn, "unmapped", len(out) - kn, "both sources", sum(len(o["sources"]) == 2 for o in out))
