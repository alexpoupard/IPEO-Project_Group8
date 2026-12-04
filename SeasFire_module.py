# This class prepocesses the SeasFire dataset

from torch.utils.data import Dataset

from PIL import Image

import os
import glob
import torchvision.transforms as T
import torch