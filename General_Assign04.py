###############################################################################
# IMPORTS
###############################################################################

import os
import numpy as np
import torch
from torchvision import datasets

###############################################################################
# CONSTANTS
###############################################################################

BASE_DIR = "assign04"
OUT_DIR = os.path.join(BASE_DIR, "output")

# Where the prepared images live (by default: ./data/PBC).
# Set the environment variable ASSIGN04_DATA_DIR to use a different location
# (e.g., one shared copy of the data for several repositories).
DATA_ROOT = "data"
DATA_DIR = os.environ.get("ASSIGN04_DATA_DIR", os.path.join(DATA_ROOT, "PBC"))
DATA_CSV = os.path.join(DATA_DIR, "Assign04_ground_truth.csv")

# The eight classes, in ALPHABETICAL order.
# (ImageFolder assigns class indices alphabetically by folder name, so
#  CLASS_NAMES[i] is the name of class index i.)
CLASS_NAMES = [
    "band_neutrophil",
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature_granulocyte",
    "lymphocyte",
    "monocyte",
    "segmented_neutrophil",
]

# Short codes (same order as CLASS_NAMES), used when printing tables
CLASS_CODES = ["BNE", "BA", "EO", "ERB", "IG", "LY", "MO", "SNE"]

# The two neutrophil classes (their boundary is subjective even for experts)
BAND_INDEX = CLASS_NAMES.index("band_neutrophil")
SEGMENTED_INDEX = CLASS_NAMES.index("segmented_neutrophil")

# Number of images PER CLASS in each split
SPLIT_COUNTS = {"train": 150, "val": 100, "test": 300}

###############################################################################
# CHECK WHETHER THE DATA HAS BEEN PREPARED
###############################################################################

def is_data_ready():
    for split in SPLIT_COUNTS:
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(DATA_DIR, split, class_name)
            if not os.path.isdir(class_dir):
                return False
            if len(os.listdir(class_dir)) != SPLIT_COUNTS[split]:
                return False
    return True

###############################################################################
# LOAD ONE SPLIT OF THE DATA ("train", "val", or "test")
###############################################################################

def load_data(split, transform):
    if not is_data_ready():
        print("ERROR: Data not found (or incomplete) in:", DATA_DIR)
        print("Run Prepare_Assign04.py first!")
        exit(1)

    data = datasets.ImageFolder(root=os.path.join(DATA_DIR, split),
                                transform=transform)

    if data.classes != CLASS_NAMES:
        print("ERROR: Unexpected class folders in:", os.path.join(DATA_DIR, split))
        print("Found:   ", data.classes)
        print("Expected:", CLASS_NAMES)
        exit(1)

    return data

###############################################################################
# CHOOSE THE DEVICE
###############################################################################

def get_device():
    device = ("cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    return device

###############################################################################
# TREAT BAND AND SEGMENTED NEUTROPHILS AS ONE CLASS
###############################################################################

def merge_neutrophils(labels):
    # Returns a copy where every segmented neutrophil label is replaced by
    # the band neutrophil label (so both count as just "neutrophil")
    merged = np.array(labels).copy()
    merged[merged == SEGMENTED_INDEX] = BAND_INDEX
    return merged
