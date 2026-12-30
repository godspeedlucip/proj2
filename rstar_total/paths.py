"""Configure the experiment without opening any files at import time."""

import os
from pathlib import Path


def location(variable, default):
    return Path(os.environ.get(variable, default)).expanduser().resolve()


DATA = location("RSTAR_DATA", "data/heart_main_junyun_20s")
OUT = location("RSTAR_OUT", "runs/rstar-total")
BASELINE = location("RSTAR_BASELINE", "runs/baseline/full")
LOW = OUT / "contexts"
WEIGHTS = location("RSTAR_WEIGHTS", "weights")
SAM = location("RSTAR_SAM", WEIGHTS / "sam_vit_b_01ec64.pth")
VGG16 = location("RSTAR_VGG16", WEIGHTS / "vgg16-397923af.pth")
VGG19 = location("RSTAR_VGG19", WEIGHTS / "vgg19-dcbb9e9d.pth")
