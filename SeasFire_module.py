# This class prepocesses the SeasFire dataset

from torch.utils.data import Dataset

import os
import numpy as np
import torch
import glob 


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


    def __init__(self, data_root, split="train"):
        self.folder = os.path.join(data_root, split) # Folder containing all the year folders for the split (train, val or test)

        paths = glob.glob(os.path.join(self.folder, "*", "*_inputs.npy")) # Ex: 'seas_npy_update/train/2002/0_inputs.npy'
        rel_paths = [os.path.relpath(p, self.folder) for p in paths] # Ex: '2002/0_inputs.npy'. Contains the year and index information

        # Sorts by index
        self.data = sorted(rel_paths, key=lambda p: int(os.path.basename(p).split("_")[0]))

        if len(self.data) == 0:
            raise FileNotFoundError(f"No *_inputs.npy files found in {self.folder}")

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