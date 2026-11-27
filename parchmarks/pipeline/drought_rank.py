"""Rank candidate regions by how strongly grassland browned in summer 2026.

For each region, read every clear Sentinel-2 L2A scene May-Sep 2026 at ~60 m,
mask to ESA WorldCover grassland and clear-sky pixels (SCL), and track the
median grassland NDVI over time. Score = drop from late-May baseline to the
driest date. Outputs JSON with per-region time series.
"""
import json, sys, concurrent.futures as cf
import numpy as np, rasterio
from rasterio.warp import transform_bounds
from rasterio.enums import Resampling
from pystac_client import Client

REGIONS = {
 "Cotswolds (Cirencester)": (-1.97, 51.72), "Upper Thames (Lechlade)": (-1.69, 51.69),
 "Marlborough Downs": (-1.80, 51.45), "Berkshire Downs (Lambourn)": (-1.50, 51.55),
 "Cranborne Chase": (-2.00, 50.95), "Chilterns": (-0.85, 51.70),
 "South Downs (West Sussex)": (-0.60, 50.92), "Dorset (Dorchester)": (-2.45, 50.72),
 "Hampshire Downs": (-1.35, 51.15), "Breckland": (0.70, 52.45),
 "Lincolnshire Wolds": (-0.10, 53.30), "Yorkshire Wolds": (-0.55, 54.05),
}
HALF = 0.09  # ~10 km half-width in lon, adjusted in lat below
RES = 60

def wc_url(lon, lat):
    la = int(np.floor(lat / 3) * 3); lo = int(np.floor(lon / 3) * 3)
    ns = f"N{la:02d}"; ew = f"{'E' if lo >= 0 else 'W'}{abs(lo):03d}"
    return f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns}{ew}_Map.tif"

def read(href, bbox4326, shape, resampling=Resampling.average):
    with rasterio.open(href) as ds:
        b = transform_bounds("EPSG:4326", ds.crs, *bbox4326)
        w = rasterio.windows.from_bounds(*b, transform=ds.transform)
        return ds.read(1, window=w, out_shape=shape, resampling=resampling, boundless=True, fill_value=0)

def region_series(name, lon, lat):
    bbox = (lon - HALF * 1.6, lat - HALF, lon + HALF * 1.6, lat + HALF)
    shape = (int(20000 / RES), int(20000 / RES))
    grass = read(wc_url(lon, lat), bbox, shape, Resampling.mode) == 30
    items = Client.open("https://earth-search.aws.element84.com/v1").search(
        collections=["sentinel-2-l2a"], bbox=bbox, datetime="2026-04-15/2026-09-30",
        query={"eo:cloud_cover": {"lt": 40}}).item_collection()
    series = {}
    for it in items:
        d = it.datetime.strftime("%Y-%m-%d")
        try:
            scl = read(it.assets["scl"].href, bbox, shape, Resampling.nearest)
            ok = grass & np.isin(scl, [4, 5])
            if ok.mean() < 0.05 * max(grass.mean(), 1e-6) or ok.sum() < 300:
                continue
            red = read(it.assets["red"].href, bbox, shape).astype(float)
            nir = read(it.assets["nir"].href, bbox, shape).astype(float)
            ndvi = (nir - red) / (nir + red + 1e-6)
            v = float(np.median(ndvi[ok]))
            if d not in series or ok.sum() > series[d][1]:
                series[d] = (v, int(ok.sum()))
        except Exception as e:
            print(name, d, "skip", e, file=sys.stderr)
    s = sorted(series.items())
    base = [v for d, (v, n) in s if d <= "2026-06-05"]
    dry = min(s, key=lambda x: x[1][0]) if s else None
    return name, {"lonlat": [lon, lat], "grass_frac": float(grass.mean()),
                  "series": [(d, round(v, 3), n) for d, (v, n) in s],
                  "baseline": round(float(np.max(base)), 3) if base else None,
                  "driest": [dry[0], round(dry[1][0], 3)] if dry else None}

if __name__ == "__main__":
    out = {}
    with cf.ThreadPoolExecutor(6) as ex:
        for name, r in ex.map(lambda kv: region_series(kv[0], *kv[1]), REGIONS.items()):
            out[name] = r
            print(name, r["baseline"], r["driest"], len(r["series"]), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
