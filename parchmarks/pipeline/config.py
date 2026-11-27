# Study area: Upper Thames gravels around Lechlade / Fairford / Kempsford (British National Grid)
BBOX_BNG = (410000, 192000, 426000, 206000)  # minx, miny, maxx, maxy (16 x 14 km)
CRS = "EPSG:27700"
S2_RES = 10
LIDAR_RES = 1
BASELINE = ("2026-04-15", "2026-06-20")   # grass green
DROUGHT = ("2026-07-09", "2026-09-06")    # grass bleached (from drought_rank.py)
DATA = __import__("pathlib").Path(__file__).resolve().parent.parent / "data"
