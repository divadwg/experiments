"""Drought-only local NDVI anomaly from the Sentinel-2 stack.

Idea: a parchmark is a local NDVI contrast that appears in the dry weeks and is
absent when the grass is green. For every clear date we take a local high-pass
of NDVI (pixel minus a ~70 m neighbourhood). The median high-pass over drought
dates minus the median over green baseline dates cancels persistent features
(trees, hedges, troughs, buildings). Dividing by the date-to-date scatter gives
a z-score, and we count how consistently each pixel keeps its sign.
"""
import numpy as np, rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import Affine
from scipy import ndimage as ndi
from config import DATA, BASELINE, DROUGHT, CRS

def worldcover(transform, shape):
    href = "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N51W003_Map.tif"
    with rasterio.open(href) as s, WarpedVRT(s, crs=CRS, transform=transform, width=shape[1], height=shape[0],
                                            resampling=Resampling.nearest) as v:
        return v.read(1)

def highpass(x, valid, sigma=3.5):
    w = ndi.gaussian_filter(valid.astype(float), sigma)
    m = ndi.gaussian_filter(np.where(valid, x, 0), sigma) / np.maximum(w, 1e-3)
    return np.where(valid & (w > 0.5), x - m, np.nan)

if __name__ == "__main__":
    s = np.load(DATA / "s2_stack.npz")
    dates = s["dates"]; T = Affine(*s["transform"])
    red, nir, scl = s["red"].astype(float), s["nir"].astype(float), s["scl"]
    ndvi = (nir - red) / (nir + red + 1e-6)
    clear = np.isin(scl, [4, 5])
    hp = np.stack([highpass(ndvi[i], clear[i]) for i in range(len(dates))])
    dry = (dates >= DROUGHT[0]) & (dates <= DROUGHT[1]); base = (dates >= BASELINE[0]) & (dates <= BASELINE[1])
    hp_dry = np.nanmedian(hp[dry], 0); hp_base = np.nanmedian(hp[base], 0)
    n_dry = np.isfinite(hp[dry]).sum(0)
    spread = 1.4826 * np.nanmedian(np.abs(hp[dry] - hp_dry), 0)  # robust per-pixel scatter
    diff = hp_dry - np.nan_to_num(hp_base)
    noise = np.sqrt(spread ** 2 / np.maximum(n_dry, 1) + 0.004 ** 2)
    z = diff / noise
    consist = np.nanmean(np.sign(hp[dry]) == np.sign(diff)[None], 0)
    wc = worldcover(T, ndvi.shape[1:])
    ndvi_dry = np.nanmedian(np.where(clear[dry], ndvi[dry], np.nan), 0)
    ndvi_base = np.nanmedian(np.where(clear[base], ndvi[base], np.nan), 0)
    np.savez_compressed(DATA / "s2_anomaly.npz", z=z.astype(np.float32), diff=diff.astype(np.float32),
                        consist=consist.astype(np.float32), n_dry=n_dry.astype(np.uint8), wc=wc,
                        ndvi_dry=ndvi_dry.astype(np.float32), ndvi_base=ndvi_base.astype(np.float32),
                        transform=np.array(T)[:6], dry_dates=dates[dry])
    g = wc == 30
    print("dry dates", dry.sum(), "grass frac", g.mean().round(3), "|z|>3 in grass", (np.abs(z[g]) > 3).mean().round(4))
