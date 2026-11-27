# Parchmark finder: Upper Thames, summer 2026

Finds possible buried archaeology from the summer 2026 drought using free data,
then shows each candidate to people for a yes/no verdict.

Pipeline (`pipeline/`, run in order):
1. `drought_rank.py` ranks 12 regions by how much grassland browned (Sentinel-2 NDVI). Upper Thames near Lechlade was chosen.
2. `s2_stack.py` downloads every clear Sentinel-2 L2A date, Apr to Sep 2026, on a 10 m British National Grid.
3. `lidar.py` downloads the Environment Agency 1 m DTM and builds a local relief model.
4. `known_sites.py` downloads Historic England NHLE and Aerial Investigation & Mapping layers plus OpenStreetMap modern features.
5. `s2_anomaly.py` then `s2_fields.py` segment fields and measure each pixel against its own field: drought-only contrast, z-scored per field.
6. `detect.py` extracts parchmark candidates and LiDAR mound candidates, removes modern features, flags overlap with mapped heritage.
7. `export.py` and `sprites.py` render evidence clips and cross-reference nearby records and place names into `app/candidates.json`.

`app/` is the review page (published as a private claude.ai artifact). Raw rasters in `data/*.npz` are not committed.
