"""Fetch EA 1 m LiDAR composite DTM for the study area and build a local relief model (LRM)."""
import concurrent.futures as cf, io, time, numpy as np, requests, rasterio
from scipy import ndimage as ndi
from config import BBOX_BNG, DATA

URL = ("https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-1m/wcs"
       "?service=WCS&request=GetCoverage&version=2.0.1"
       "&coverageId=13787b9a-26a4-4775-8523-806d13af58fc__Lidar_Composite_Elevation_DTM_1m"
       "&format=image/tiff&subset=E({},{})&subset=N({},{})")
minx, miny, maxx, maxy = BBOX_BNG
S = 2000
W, H = maxx - minx, maxy - miny

def tile(e, n):
    for a in range(5):
        try:
            r = requests.get(URL.format(e, e + S, n, n + S), timeout=120); r.raise_for_status()
            with rasterio.open(io.BytesIO(r.content)) as d:
                a_ = d.read(1).astype(np.float32); a_[a_ < -1000] = np.nan
                return e, n, a_
        except Exception as ex:
            time.sleep(2 ** a)
    return e, n, None

if __name__ == "__main__":
    dtm = np.full((H, W), np.nan, np.float32)
    jobs = [(e, n) for e in range(minx, maxx, S) for n in range(miny, maxy, S)]
    with cf.ThreadPoolExecutor(6) as ex:
        for e, n, a in ex.map(lambda j: tile(*j), jobs):
            if a is None: print("FAILED", e, n); continue
            r0 = maxy - (n + S); c0 = e - minx
            dtm[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a[:S, :S]
            print("ok", e, n, flush=True)
    valid = np.isfinite(dtm)
    fill = np.where(valid, dtm, np.nanmedian(dtm))
    # Local relief: DTM minus smoothed trend (removes natural topography, keeps banks, ditches, mounds)
    lrm = fill - ndi.gaussian_filter(fill, 12)
    lrm[~valid] = 0
    np.savez_compressed(DATA / "lidar.npz", lrm_cm=np.clip(lrm * 100, -3000, 3000).astype(np.int16),
                        dtm_dm=np.where(valid, dtm * 10, -1).astype(np.int16), valid=valid)
    print("coverage", valid.mean())
