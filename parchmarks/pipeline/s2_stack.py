"""Download a Sentinel-2 L2A time series for the study area, warped to a 10 m BNG grid."""
import concurrent.futures as cf, numpy as np, rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from pystac_client import Client
from config import BBOX_BNG, CRS, S2_RES, DATA

minx, miny, maxx, maxy = BBOX_BNG
W, H = int((maxx - minx) / S2_RES), int((maxy - miny) / S2_RES)
T = from_origin(minx, maxy, S2_RES, S2_RES)
BANDS = ["blue", "green", "red", "nir", "swir16", "scl"]

def read(href, nearest=False):
    with rasterio.open(href) as src, WarpedVRT(src, crs=CRS, transform=T, width=W, height=H,
            resampling=Resampling.nearest if nearest else Resampling.bilinear) as v:
        return v.read(1)

def fetch(it):
    try:
        arr = {b: read(it.assets[b].href, b == "scl") for b in BANDS}
    except Exception as e:
        return None
    clear = np.isin(arr["scl"], [4, 5])
    if clear.mean() < 0.3:
        return None
    return it.datetime.strftime("%Y-%m-%d"), it.id, arr

if __name__ == "__main__":
    bbox = transform_bounds(CRS, "EPSG:4326", *BBOX_BNG)
    items = Client.open("https://earth-search.aws.element84.com/v1").search(
        collections=["sentinel-2-l2a"], bbox=bbox, datetime="2026-04-15/2026-09-30",
        query={"eo:cloud_cover": {"lt": 60}}).item_collection()
    print(len(items), "items", flush=True)
    best = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(fetch, items):
            if not r: continue
            d, iid, arr = r
            c = np.isin(arr["scl"], [4, 5]).mean()
            if d not in best or c > best[d][0]:
                best[d] = (c, arr)
            print(d, iid, round(c, 2), flush=True)
    dates = sorted(best)
    out = {"dates": np.array(dates)}
    for b in BANDS:
        out[b] = np.stack([best[d][1][b] for d in dates]).astype(np.uint16 if b != "scl" else np.uint8)
    np.savez_compressed(DATA / "s2_stack.npz", transform=np.array(T)[:6], **out)
    print("saved", dates)
