"""Ablation on simplified projections. Vary only gating and the alignment objective.
No recalibrated H residual is implied. Each new geometry goes through a new projection.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import tifffile as tf

import train
import evaluate
from replay import paired_projections, reconstruct, SLICES, profiles
from study import CASE, SIM, REAL, HERE, HCase, fingerprint, read_json


def run(base, seeds, out, device):
    config = json.loads(read_json(base / "pilot/settings.json"))
    if (not config["public"] or config["cases"] != [CASE]
            or config.get("mode", "paired") != "paired"
            or config.get("scope", "prior-only") != "prior-only"):
        raise ValueError("Expected the public --mode paired --scope prior-only pilot matching RSTAR_FDA_CASE")
    config.setdefault("scope", "prior-only")
    config.setdefault("save_every", 100)
    config.setdefault("mode", "paired")
    config.setdefault("sim_input", "native")
    if config["sim_input"] != "native":
        raise ValueError("The original projection replay comparison expects native intensities")
    reference = json.loads(read_json(base/"replay.json"))
    if reference["gate_sha256"] != fingerprint(base/"view_mapping.csv"):
        raise ValueError("Gating source has changed")
    table = np.genfromtxt(base/"view_mapping.csv",delimiter=",",names=True,dtype=int)
    gates = np.stack([table["H10"],table["cycle2_10"]])
    torch.set_num_threads(4)
    scan, lines, poly, beta = paired_projections(gates)
    target = tf.imread(REAL)
    with np.load(base/"profiles.npz",allow_pickle=False) as v:
        saved = {k:v[k] for k in v.files}
    for i, gate in enumerate(("H_gate_clean","C2_gate_clean")):
        case = HCase(SIM,CASE)
        whole = reconstruct(scan,lines[i],gates[i],poly,full=True)
        np.testing.assert_allclose(profiles(whole[:,SLICES]),saved[gate],rtol=2e-4,atol=2e-6)
        # No temporal modulation; both arms use identical per-phase attenuation GT and masks.
        case.prior = whole[0]
        case.phase = list(whole[1:])
        for seed in seeds:
            folder = out / gate / str(seed)
            folder.mkdir(exist_ok=False,parents=True)
            settings = dict(config, replay_gate=gate, beta=beta, out=str(folder),
                            view_hash=reference["gate_sha256"],seed=seed,device=device,
                            target=[str(REAL)],source=str(SIM))
            (folder/"settings.json").write_text(json.dumps(settings,indent=2,ensure_ascii=False),encoding="utf-8")
            args = argparse.Namespace(**settings)
            args.out = folder
            print("Start",gate,seed,flush=True)
            a = train.run(args,0.,"supervised",[case],[target])
            b = train.run(args,args.weight,"aligned",[case],[target])
            pilot = json.loads(read_json(base/("pilot" if seed==2026 else f"seed{seed}")/"supervised.json"))
            assert [x["zyx"] for x in a]==[x["zyx"] for x in b]==[x["zyx"] for x in pilot]
            evaluate.run(folder,device,replay_case=case)
        del case,whole


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=HERE/"results")
    p.add_argument("--out",type=Path,default=HERE/"results/paired")
    p.add_argument("--seeds",nargs="+",type=int,choices=(2026,2027,2028),default=[2026,2027,2028])
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    run(args.base,args.seeds,args.out,args.device)
