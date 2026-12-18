# Fonction pour filtrer géographiquement

import os
import numpy as np
import pandas as pd
import geopandas as gpd
from tqdm import tqdm

LAT_CH, LON_CH = 12, 13          # position of lat / lon in the *_inputs.npy files


def circular_mean_deg(lon):
    """Mean of longitudes in degrees, safe across the antimeridian (result in (-180, 180])."""
    rad = np.deg2rad(lon)
    return float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())))


def build_tile_regions(dataset, countries_path, out_path=None, overwrite=False):
    """Assign a country / continent to every tile of `dataset`, from the centre of the tile.

    Saves one row per tile to a CSV so that this only has to be run once per split.
    Tiles whose centre falls in no polygon (ocean, small islands) get empty labels (NaN).
    """
    if out_path is None:
        split = os.path.basename(dataset.folder)
        out_path = os.path.join(dataset.folder, f"{split}_tile_regions.csv")

    if os.path.exists(out_path) and not overwrite:
        print(f"Table already exists, reading {out_path}")
        return pd.read_csv(out_path)

    # 1. centre of every tile (mean of the 4 central pixels of the 20x20 grid)
    rows = []
    for rel in tqdm(dataset.data, desc="Reading tile coordinates"):
        arr = np.load(os.path.join(dataset.folder, rel), mmap_mode="r")   # only reads what we index
        lat = np.asarray(arr[LAT_CH, 9:11, 9:11], dtype=np.float64)
        lon = np.asarray(arr[LON_CH, 9:11, 9:11], dtype=np.float64)
        rows.append({
            "rel_path": rel,
            "idx": int(os.path.basename(rel).split("_")[0]),
            "year": int(os.path.dirname(rel)),
            "centre_lat": float(lat.mean()),
            "centre_lon": circular_mean_deg(lon),
        })
    df = pd.DataFrame(rows)

    # 2. spatial join: which country polygon contains the centre?
    countries = gpd.read_file(countries_path)[["NAME", "ISO_A3", "CONTINENT", "SUBREGION", "geometry"]]
    countries = countries.rename(columns={"NAME": "country", "ISO_A3": "iso_a3",
                                          "CONTINENT": "continent", "SUBREGION": "subregion"})

    points = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["centre_lon"], df["centre_lat"]),
                              crs=countries.crs)
    joined = gpd.sjoin(points, countries, how="left", predicate="intersects")
    joined = joined[~joined.index.duplicated(keep="first")]     # a point on a border can match twice

    table = pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))

    # 3. save and summarise
    table.to_csv(out_path, index=False)
    print(f"Saved {len(table)} tiles to {out_path}")
    print(table["continent"].value_counts(dropna=False).to_string())
    return table