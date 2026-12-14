"""Stage II access and read-only H TIFF inputs shared by the pilot and evaluation."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np
import tifffile as tf
import torch

HERE = Path(__file__).resolve().parent
# The RSTAR Stage II checkout and the experimental data are separate.
SOURCE = Path(os.environ.get("RSTAR_FDA_CODE", HERE.parent / "RSTAR-pida")).expanduser().resolve()
ROOT = Path(os.environ.get("RSTAR_FDA_ROOT", HERE.parent)).expanduser().resolve()
DATA = ROOT / "data/真实数据"
PUBLIC_REL = Path("RSTAR/githubcode/checkpoints/checkpoints_Tetris2.pth")
PUBLIC = SOURCE / PUBLIC_REL
PUBLIC_HASH = "02dd0a7f9e854d36f4d0ae05f53e31dbc017a961a01a4a3554439a0b995ce42d"
VIEW = Path(os.environ.get("RSTAR_FDA_VIEW", ROOT / "data/viewer_all_z")).expanduser().resolve()
REAL = VIEW / "cycle1/prior.tif"
SIM = DATA / "H版分相核验"
CASE = os.environ.get("RSTAR_FDA_CASE")
TEST_Z = (112, 170, 210)


def read_json(p):
    return Path(p).read_text(encoding="utf-8-sig")


def fingerprint(p):
    digest = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def get_network(code, checkpoint, public, device):
    sys.path.insert(0, str(code.resolve()))
    from rstar4d.models.model import model_from_checkpoint
    if public:
        if fingerprint(checkpoint) != PUBLIC_HASH:
            raise ValueError("Unknown public Stage II file")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if public:
        norm = dict(offset=0., scale=.02)
        loss = dict(kind="public_code", ssim_weight=.1, l1_weight=1.)
        model = model_from_checkpoint(state, stage=2, profile="official_v1")
    else:
        if state.get("stage") != 2 or "state_dict" not in state or "model_profile" not in state:
            raise ValueError("Need a versioned Stage II checkpoint (no automatic fallback)")
        if state.get("intensity_domain", "mu") != "mu":
            raise ValueError("Only physical attenuation input is supported")
        norm = state["normalization"]
        loss = state["config"]["loss"].copy()
        if any(v for k,v in loss.items() if k.startswith("prior_") and k.endswith("_weight")):
            raise ValueError("Auxiliary supervision requires integration into the original trainer")
        model = model_from_checkpoint(state)
    if not np.isfinite([norm["offset"],norm["scale"]]).all() or norm["scale"] <= 0:
        raise ValueError("Invalid normalization")
    loss.update(normalization_scale=norm["scale"], normalization_offset=norm["offset"])
    return model.to(device).eval(), norm, loss


def normalized(x, norm, device):
    x = torch.as_tensor(np.array(x, dtype="f4", copy=True), device=device)
    return (x + norm["offset"]) / norm["scale"]


def network_input(phase, prior):
    if phase.ndim != 5 or prior.shape != phase[:, 0].shape:
        raise ValueError("Expected BTZYX phase images and BZYX prior")
    return torch.stack((phase, prior[:, None].expand_as(phase)), 1)


class HCase:
    def __init__(self, root, rel):
        p, g = root / "h_pair" / rel, root / "gt_direct_no_h" / rel
        h = json.loads(read_json(p / "reconstruction_config.json"))
        y = json.loads(read_json(g / "gt_config.json"))
        info = h["prior_noise"]["contrast"]
        if (h["phase_view_indices"] != y["view_indices"] or h["settings"] != y["settings"]
                or info["case"] != y["case"] or info["series"] != y["series"]
                or info["sha256"] != y["bundle_sha256"] or not np.isclose(info["beta"], y["beta"])
                or y["max_abs_phase_mean_modulation"] > 1e-6):
            raise ValueError("Inconsistent H input / GT " + rel)
        self.name = info["case"]
        self.prior = tf.memmap(p / "prior_image.tif", mode="r")
        def read(folder, suffix):
            return [tf.memmap(folder / f"phase_{i:02d}_{suffix}.tif", mode="r") for i in range(1, 11)]
        self.phase, self.gt, self.valid = read(p, "reconstruction"), read(g, "gt"), read(g, "gt_valid_mask")
        if any(v.shape != self.prior.shape for v in self.phase+self.gt+self.valid):
            raise ValueError("Volume shape mismatch")

    def batch(self, sl, norm, device):
        def stack(seq):
            return np.stack([v[sl] for v in seq])
        prior = normalized(self.prior[sl], norm, device)[None]
        phase = normalized(stack(self.phase), norm, device)[None]
        target = normalized(stack(self.gt), norm, device)[None,None]
        mask = torch.as_tensor(stack(self.valid), device=device, dtype=torch.bool)[None,None]
        return network_input(phase, prior), target, mask


def starts_for_train(z, depth):
    # Entire held-out slabs and a buffer excluded in both domains. Keep Z stride parity.
    return [k for k in range(12, z-depth-11, 2) if all(k+depth <= i-12 or k >= i+12 for i in TEST_Z)]


def patch(shape, rng, depth, side):
    z, h, w = shape
    start = int(rng.choice(starts_for_train(z, depth)))
    def span(n):
        a = int(rng.integers(16, n-side-15))
        return slice(a, a+side)
    return (slice(start, start+depth), span(h), span(w))
