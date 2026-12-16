"""Small paired experiment on fixed, unseen spatial slabs. No independent real test scan."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
import tifffile as tf
from PIL import Image
from scipy.ndimage import gaussian_filter

from alignment import prior_features
from study import (PUBLIC, REAL, SIM, CASE, DATA, ROOT, VIEW, TEST_Z, HCase,
                   get_network, fingerprint, normalized, read_json, simulated_input)

def load_real(key, prior):
    raw = sorted((DATA / "联影-重建-无导丝/result" / key).glob("phase_*_512X512X*.raw"))
    if len(raw) != {"cycle1":11, "cycle2":10}[key]:
        raise ValueError("Unexpected phase count")
    volumes = []
    for i, name in enumerate(raw, 1):
        if not name.name.startswith(f"phase_{i:02d}_"):
            raise ValueError("Unexpected phase order")
        volumes.append(np.memmap(name, dtype="<i2", mode="r").reshape(-1,512,512)[30:286,26:314,120:408])
    def get(sl):
        return np.stack([v[sl] for v in volumes])*np.float32(.00002)
    for z in TEST_Z:
        with Image.open(VIEW/key/"slices"/f"z{z:03d}.png") as img:
            grid = np.asarray(img.convert("L")).reshape(-1,288,4,288)
        for values, codes in [(prior[z],grid[0,:,0]), (get(z),grid[1:,:,2])]:
            if abs(values.clip(0,.05)*5100-codes).max() > .501:
                raise ValueError("Display and raw input differed")
    return get


def sl(z):
    return slice(z-4,z+4)


def source_scores(y, gt, valid):
    err = (y-gt)[valid].astype("f8")
    paired = valid[:-1] & valid[1:]
    a, b = (np.diff(v, axis=0)[paired] for v in (y, gt))
    return dict(psnr=float(10*np.log10(.05**2/np.mean(err**2))), mae=float(abs(err).mean()),
                diff_corr=float(np.corrcoef(a,b)[0,1]), diff_mae=float(abs(a-b).mean()),
                diff_rms_ratio=float(np.linalg.norm(a)/np.linalg.norm(b)))


def target_scores(images, ref, candidate):
    """Fixed original masks for all comparisons. T, three axial slices, Y, X."""
    # The scanner-specific geometry is only needed for this diagnostic.
    sys.path.insert(0, str(ROOT / "proj/RSTAR-OSCNet"))
    from directions import Z, directional
    fields = []
    for j, z in enumerate(TEST_Z):
        k, = np.where(Z==z)[0]
        for t in range(len(images[0])):
            stack = np.stack([y[t,j] for y in images])
            v, mask = directional(stack,k)
            g = gaussian_filter(stack, (0,1.2,1.2))
            grad = np.hypot(*np.gradient(g, axis=(1,2)))
            edge = (grad[0]>.0015)&(g[0]>.020)&(g[0]<.040)
            bright = stack[0] >= .040
            a, b = stack[ref], stack[candidate]
            fields.append(dict(z=z, phase=t+1, radial_pct=100*(v[candidate,0]/v[ref,0]-1),
                      cross_pct=100*(v[candidate,1]/v[ref,1]-1),
                      edge_pct=float(100*(grad[candidate,edge].mean()/grad[ref,edge].mean()-1)),
                      bright_mae=float(abs(a[bright]-b[bright]).mean()) if bright.any() else None,
                      soft_mae=float(abs(a[mask]-b[mask]).mean())))
    out = {k:float(np.median([r[k] for r in fields if r[k] is not None]))
           for k in ("radial_pct","cross_pct","edge_pct","bright_mae","soft_mae")}
    def temporal(a):
        return (a-a.mean(axis=0)).std()
    out["temporal_pct"] = float(100*(temporal(images[candidate])/temporal(images[ref])-1))
    out["radial_by_page"] = {str(z+1):float(np.median([r["radial_pct"] for r in fields if r["z"]==z])) for z in TEST_Z}
    return out, fields


def feature_scores(net, norm, device, sim, real):
    """Fixed patch descriptors. Not the optimized critic or the true Wasserstein distance."""
    def describe(vol):
        crops = [vol[sl(z),y:y+64,x:x+64] for z in TEST_Z for x in range(16,272,64) for y in range(16,272,64)]
        f = prior_features(net, normalized(np.stack(crops),norm,device))
        return torch.cat([f.mean((2,3)), f.std((2,3))], dim=1).double()
    a, b = describe(sim), describe(real)
    # Each channel's one-dimensional empirical W1 on means and stds, then average.
    gap = (a.sort(0).values-b.sort(0).values).abs().mean().item()
    scale = torch.cat([a,b]).std(dim=0).mean().item()
    return dict(marginal_w1=gap, descriptor_spread=scale, ratio=gap/scale)


@torch.no_grad()
def run(folder, device, *, replay_case=None):
    settings = json.loads(read_json(folder/"settings.json"))
    if settings.get("mode", "paired") != "paired":
        raise ValueError("The three-way pilot comparison requires --mode paired")
    basepath = PUBLIC if settings["public"] else (
        None if settings.get("scratch") else Path(settings["checkpoint"]))
    if (settings["cases"] != [CASE] or len(settings["target"]) != 1 or
            Path(settings["target"][0]).resolve() != REAL.resolve() or Path(settings["source"]).resolve() != SIM.resolve()):
        raise ValueError("Check RSTAR_FDA_CASE, RSTAR_FDA_ROOT and RSTAR_FDA_VIEW for the single-case pilot")
    if basepath and fingerprint(basepath) != settings["checkpoint_sha256"]:
        raise ValueError("Base checkpoint mismatch")
    if settings.get("replay_gate") and replay_case is None:
        raise ValueError("Rebuild the controlled projections with factorial.py")
    sim = HCase(SIM, CASE) if replay_case is None else replay_case
    prior = tf.imread(REAL)
    getter = {k:load_real(k,prior) for k in ("cycle1","cycle2")}
    gt, mask = [np.stack([v[list(TEST_Z)] for v in seq]) for seq in (sim.gt,sim.valid)]
    mask = mask.astype(bool)
    methods = ["base","supervised","aligned"]
    scores, all_real = {}, {k:[] for k in getter}
    for method in methods:
        path = basepath if method=="base" else folder/(method+".pt")
        if path is None:
            torch.manual_seed(settings["seed"])
        model, norm, _ = get_network(path,method=="base" and settings["public"],device)
        from rstar4d.inference.sliding_window import predict_volume
        def predict(read, p):
            return np.stack([predict_volume(model,read(sl(z)),p[sl(z)],norm,
                       mode="full",device=device,amp=False)[:,4] for z in TEST_Z], axis=1)
        out = predict(lambda i:np.stack([v[i] for v in sim.phase]), sim.prior)
        scores[method] = dict(source=source_scores(out,gt,mask),
                              feature=feature_scores(model,norm,device,sim.prior,prior))
        profile = settings.get("sim_input", "native")
        if profile != "native":
            # Keep the original source score comparable across all ablations.
            adjusted = predict(lambda i: simulated_input(np.stack([v[i] for v in sim.phase]), profile),
                               simulated_input(sim.prior, profile))
            scores[method]["source_with_sim_profile"] = source_scores(adjusted,gt,mask)
        for k, reader in getter.items():
            all_real[k].append(predict(reader,prior))
        print(method, scores[method], flush=True)
        del model
    rows = []
    for k, images in all_real.items():
        for i, j, label in [(0,1,"supervised_vs_base"),(0,2,"aligned_vs_base"),(1,2,"aligned_vs_supervised")]:
            s, details = target_scores(images,i,j)
            scores.setdefault(label, {})[k] = s
            rows += [dict(cycle=k, contrast=label, **r) for r in details]
        # Unwindowed phase 1 predictions only, for the fixed-window comparison.
        np.save(folder/(k+"_phase01.npy"),np.stack([v[0] for v in images]))
    with (folder/"real_detail.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(scores["aligned_vs_supervised"],flush=True)
    (folder/"scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders",nargs="+",type=Path)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    torch.set_num_threads(4)
    for folder in args.folders:
        run(folder,args.device)
