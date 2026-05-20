import os

BASE_DIR = os.getcwd()
RAW_DIR = os.path.join(BASE_DIR, "rawObj")
EXTRACTED_DIR = os.path.join(BASE_DIR, "objects")
POLISHED_DIR = os.path.join(BASE_DIR, "polished_objects")
BG_DIR = os.path.join(BASE_DIR, "backgrounds")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

CONFIG_FILE = os.path.join(BASE_DIR, "threshold_config.json")
TONE_FILE = os.path.join(BASE_DIR, "tone_config.json")

CLASSES = {
    "triangle": 0,
    "rectangle": 1,
    "arch": 2,
    "half-circle": 3,
    "cylinder": 4,
    "cube": 5
}

def init_dirs():
    for d in [RAW_DIR, EXTRACTED_DIR, POLISHED_DIR, BG_DIR, DATASET_DIR]:
        os.makedirs(d, exist_ok=True)