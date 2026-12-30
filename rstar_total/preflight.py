"""Audit the source of initial tensors independently from the smoke runs."""

import torch

from rstar4d.utils.io import atomic_json, read_json, sha256

from .check_reader import ready
from .features import VGG16, VGG19, VGG_HASH
from .model import PARENTS, SAM, Study
from .paths import LOW, OUT


def initial():
    ids = {}
    counts = {}
    assert sha256(VGG16) == VGG_HASH[16] and sha256(VGG19) == VGG_HASH[19]
    for job, kind in PARENTS.items():
        torch.manual_seed(2026)
        # No cardiac weights. A head template is only used to check identical initial weights.
        model = Study(job, None, None if kind else "scratch")
        h = model.hashes()
        if kind:
            h.pop("parent")
        else:
            assert all(
                p.requires_grad == (model.category(k) != "constant")
                for k, p in model.host.named_parameters()
            )
            assert (
                len([k for k, p in model.host.named_parameters() if model.category(k) == "rstar"]) == 232
            )
        ids[job] = h
        counts[job] = {
            g["name"]: sum(x.numel() for x in g["params"]) for g in model.optimizer().param_groups
        }
        print(job, counts[job], flush=True)
        del model
    assert ids["S"]["rstar"] == ids["P"]["rstar"] == ids["SP"]["rstar"]
    assert ids["S"]["stam"] == ids["SP"]["stam"] and ids["P"]["pida"] == ids["SP"]["pida"]
    assert ids["M"] == ids["SPM"] and len(ids["M"]) == 6
    weights = {str(f): sha256(f) for f in (VGG16, VGG19, SAM)}
    atomic_json(
        OUT / "preflight/initial.json", dict(initialization=ids, counts=counts, pretrained=weights)
    )
    return ids


def run():
    ids = initial()
    index, cfg = ready()
    assert read_json(OUT / "preflight/reader.json")["source"] == index["digest"]
    atomic_json(
        OUT / "preflight/ready.json",
        dict(
            train=47,
            heldout=13,
            testing=False,
            validation=False,
            data=index["digest"],
            contexts=sha256(LOW / "index.json"),
            initialization=ids,
        ),
    )


if __name__ == "__main__":
    run()
