from torch.utils.data import Dataset

import os
import numpy as np
import torch
import glob 
import pandas as pd


class SeasFireDataset(Dataset):

    # Label class names
    LABEL_CLASSES = ("Not burned", "Burned")

    # Channel order of the *_inputs.npy files
    CHANNELS = ["lst_day", "mslp", "ndvi", "pop_dens", "rel_hum", "ssrd", "sst", "swvl1", "t2m_mean", "tp", "vpd", "ws10", "lat", "lon"]
    IN_CHANNELS = ["lst_day", "mslp", "ndvi", "pop_dens", "rel_hum", "ssrd", "sst", "swvl1", "t2m_mean", "tp", "vpd", "ws10"]

    # Mean and std of the channels
    MEAN = np.array([
        272.1774597167969,    # lst_day
        100963.546875,        # mslp
        0.35941123962402344,  # ndvi
        1.8986153602600098,   # pop_dens (log)
        72.35107421875,       # rel_hum
        14.198402404785156,   # ssrd
        286.8868103027344,    # sst
        0.24020743370056152,  # swvl1
        278.7074890136719,    # t2m_mean
        2.276329517364502,    # tp (log)
        5.276480674743652,    # vpd
        6.345646858215332,    # ws10
        0.0,                  # lat
        0.0,                  # lon
    ], dtype=np.float32)
    
    STD = np.array([
        31.80580711364746,    # lst_day
        38843.5234375,        # mslp
        0.2859730124473572,   # ndvi
        1.9834328889846802,   # pop_dens (log)
        27.36105728149414,    # rel_hum
        8.997922897338867,    # ssrd
        26.914033889770508,   # sst
        0.1251412183046341,   # swvl1
        76.129150390625,      # t2m_mean
        1.3078293800354004,   # tp (log)
        5.637251853942871,    # vpd
        2.8155810832977295,   # ws10
        51.96072234550504,    # lat
        103.92264751567228,   # lon
    ], dtype=np.float32)

    # Constructor
    def __init__(self, data_root, split="train", regions=None, exclude=None, region_table=None, region_column="continent"):
        self.folder = os.path.join(data_root, split) # Folder containing all the year folders for the split (train, val or test)

        paths = glob.glob(os.path.join(self.folder, "*", "*_inputs.npy")) # Ex: 'seas_npy_update/train/2002/0_inputs.npy'
        rel_paths = [os.path.relpath(p, self.folder) for p in paths] # Ex: '2002/0_inputs.npy'. Contains the year and index information

        # Sorts by index
        self.data = sorted(rel_paths, key=lambda p: int(os.path.basename(p).split("_")[0]))

        if len(self.data) == 0:
            raise FileNotFoundError(f"No *_inputs.npy files found in {self.folder}")

        # Optional filtering by region (needs the table made by build_tile_regions)
        if regions is not None or exclude is not None:
            self.data = self._filter_by_region(regions, exclude, region_table, region_column)
            

    def _filter_by_region(self, regions, exclude, region_table, region_column):
        # Default location of the table: <split>/<split>_tile_regions.csv
        if region_table is None:
            split = os.path.basename(self.folder)
            region_table = os.path.join(self.folder, f"{split}_tile_regions.csv")
        if not os.path.exists(region_table):
            raise FileNotFoundError(f"Region table not found: {region_table}. Run build_tile_regions first.")

        table = pd.read_csv(region_table)
        if region_column not in table.columns:
            raise ValueError(f"Column '{region_column}' not in the table. Available: {list(table.columns)}")

        # Accept a single string as well as a list
        regions = [regions] if isinstance(regions, str) else regions
        exclude = [exclude] if isinstance(exclude, str) else exclude

        # Catch typos instead of silently matching nothing
        valid = sorted(table[region_column].dropna().unique())
        for name in (regions or []) + (exclude or []):
            if name not in valid:
                raise ValueError(f"Unknown {region_column} '{name}'. Valid values: {valid}")

        # The table must cover every tile found on disk
        missing = set(self.data) - set(table["rel_path"])
        if missing:
            raise ValueError(f"{len(missing)} tiles are not in the region table, rebuild it with overwrite=True.")

        keep = pd.Series(True, index=table.index)
        if regions is not None:
            keep &= table[region_column].isin(regions)
        if exclude is not None:
            keep &= ~table[region_column].isin(exclude)      # unlabelled (NaN) tiles are kept here

        keep_paths = set(table.loc[keep, "rel_path"])
        filtered = [p for p in self.data if p in keep_paths]  # keeps the sorted order

        if len(filtered) == 0:
            raise ValueError("No tile left after filtering.")
            
        return filtered
        

    # How many samples there are
    def __len__(self):
        return len(self.data)
        

    def __getitem__(self, idx):
        rel = self.data[idx]

        # Build the file path for inputs and labels
        input_file = os.path.join(self.folder, rel)
        target_file = os.path.join(self.folder, rel.replace("_inputs", "_targets"))

        # Load the files
        x = np.load(input_file)

        length_inchannels = len(self.IN_CHANNELS)
        x = x[:length_inchannels] # Supprime les features latitude longitude
        y = np.load(target_file)

        # Normalize and deal with NaNs
        x = (x - self.MEAN[:length_inchannels, None, None]) / self.STD[:length_inchannels, None, None]
        x = np.nan_to_num(x, nan=0.0)

        # Convert to tensors
        x = torch.from_numpy(x)
        y = torch.from_numpy(y)

        return x, y