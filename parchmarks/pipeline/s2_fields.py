"""Field-relative drought anomaly.

1. Segment the landscape into fields: strong NDVI edges in green, dry and
   per-date images mark hedges, tracks and boundaries; grass pixels away from
   those edges, connected, form field interiors.
2. For every clear date, each pixel's NDVI relative to its own field's median.
3. Drought median minus baseline median of that relative value = the parch
   contrast that appeared only when the grass dried.
4. z = contrast / robust spread of contrast inside that field, so uniformly
   noisy (mown, striped, grazed) fields are down-weighted automatically.
"""
import numpy as np
from scipy import ndimage as ndi
from config import DATA, BASELINE, DROUGHT

s = np.load(DATA / "s2_stack.npz"); a = np.load(DATA / "s2_anomaly.npz")
dates = s["dates"]; red, nir = s["red"].astype(float), s["nir"].astype(float)
ndvi = (nir - red) / (nir + red + 1e-6); clear = np.isin(s["scl"], [4, 5])
grass = a["wc"] == 30
dry = (dates >= DROUGHT[0]) & (dates <= DROUGHT[1]); base = (dates >= BASELINE[0]) & (dates <= BASELINE[1])

def grad(x):
    x = ndi.gaussian_filter(np.nan_to_num(x, nan=np.nanmedian(x)), 0.7)
    return np.hypot(ndi.sobel(x, 0), ndi.sobel(x, 1))
comp = [a["ndvi_dry"], a["ndvi_base"]] + [np.where(clear[i], ndvi[i], np.nan) for i in np.where(dry)[0][::3]]
edge = np.nanmax(np.stack([grad(c) for c in comp]), 0)
thr = np.nanpercentile(edge[grass], 80)
boundary = (edge > thr) | ~grass
interior = grass & ~ndi.binary_dilation(boundary, iterations=1)
fields, nf = ndi.label(interior)
sizes = ndi.sum(np.ones_like(fields), fields, np.arange(1, nf + 1))
keep = np.zeros(nf + 1, bool); keep[1:] = sizes >= 40   # >= 0.4 ha
fields = np.where(keep[fields], fields, 0)
idx = np.unique(fields[fields > 0])
print("fields", len(idx), "interior frac of grass", (fields > 0).sum() / grass.sum())

def field_relative(x, ok):
    lab = np.where(ok, fields, 0)
    med = np.zeros(fields.max() + 1)
    med[idx] = ndi.median(x, lab, idx)
    cnt = np.zeros(fields.max() + 1); cnt[idx] = ndi.sum(np.ones_like(x), lab, idx)
    out = x - med[fields]
    return np.where((fields > 0) & ok & (cnt[fields] >= 20), out, np.nan)

rel = np.stack([field_relative(ndvi[i], clear[i]) for i in range(len(dates))])
rd, rb = np.nanmedian(rel[dry], 0), np.nanmedian(rel[base], 0)
contrast = rd - np.nan_to_num(rb)
consist = np.nanmean(np.sign(rel[dry]) == np.sign(contrast)[None], 0)
lab = np.where(np.isfinite(contrast), fields, 0)
spread = np.zeros(fields.max() + 1)
med = np.zeros_like(spread); med[idx] = ndi.median(np.nan_to_num(contrast), lab, idx)
spread[idx] = 1.4826 * ndi.median(np.abs(np.nan_to_num(contrast) - med[fields]), lab, idx)
z = (contrast - med[fields]) / np.maximum(spread[fields], 0.01)
z[fields == 0] = np.nan
np.savez_compressed(DATA / "s2_fields.npz", fields=fields.astype(np.int32), contrast=contrast.astype(np.float32),
                    z=z.astype(np.float32), consist=consist.astype(np.float32), edge=edge.astype(np.float32),
                    rel_dry=rel[dry].astype(np.float16), dry_dates=dates[dry])
print("|z|>3.5 frac", np.nanmean(np.abs(z) > 3.5).round(4), "contrast pct", np.nanpercentile(contrast, [1, 50, 99]).round(3))
