"""Aggregate matched per-view comparisons without using phase count as sample size."""
import csv
from pathlib import Path
import json

import numpy as np
import torch
from study import HERE, PUBLIC, PUBLIC_HASH, TEST_Z, read_json, starts_for_train

RESULTS = HERE/"results"
SEEDS = [2026,2027,2028]
GATES = ["H_original","H_gate_clean","C2_gate_clean"]


def folder(gate,seed):
    if gate=="H_original":
        return RESULTS/("pilot" if seed==2026 else f"seed{seed}")
    return RESULTS/"paired"/gate/str(seed)


def read_scores(gate,seed):
    root = folder(gate,seed)
    config = json.loads(read_json(root/"settings.json"))
    assert config["seed"]==seed and config["steps"]==200 and config["checkpoint_sha256"]==PUBLIC_HASH
    scores = json.loads(read_json(root/"scores.json"))
    with (root/"real_detail.csv").open(encoding="utf-8") as f:
        details = {(r["cycle"],int(r["z"]),int(r["phase"]),r["contrast"]):r for r in csv.DictReader(f)}
    assert len(details) == (10+11)*3*len(TEST_Z)
    return scores,details


def contrast(data, ref, new):
    """Ratio per frame, then median. Real input is identical across training variants."""
    a, ra = data[ref[0]]
    b, rb = data[new[0]]
    r, n = ref[1]+"_vs_base",new[1]+"_vs_base"
    result = {}
    for cycle, phases in (("cycle1",11),("cycle2",10)):
        for key in ["radial_pct","cross_pct","edge_pct"]:
            rows = []
            for z in TEST_Z:
                def ratio(t):
                    left = float(ra[(cycle,z,t,r)][key])
                    right = float(rb[(cycle,z,t,n)][key])
                    return 100*((100+right)/(100+left)-1)
                diff = [ratio(t) for t in range(1,phases+1)]
                if key=="radial_pct":
                    result[f"{cycle}_radial_{z+1}_pct"]=float(np.median(diff))
                rows.extend(diff)
            result[cycle+"_"+key]=float(np.median(rows))
        result[cycle+"_temporal_pct"]=100*((100+b[n][cycle]["temporal_pct"])/(100+a[r][cycle]["temporal_pct"])-1)
    return result


def verify(gate,seed,before):
    d = folder(gate,seed)
    reference = json.loads(read_json(folder("H_original",seed)/"supervised.json"))
    for method in ("supervised","aligned"):
        training = json.loads(read_json(d/(method+".json")))
        assert len(training)==len(reference)==200
        starts = starts_for_train(256,8)
        assert all(s["zyx"]==r["zyx"] and s["zyx"][0] in starts for s,r in zip(training,reference))
        ck = torch.load(d/(method+".pt"),map_location="cpu",weights_only=True)
        assert ck["schema_version"]==1 and ck["checkpoint_kind"]=="weights"
        assert ck["adaptation"]["seed"]==seed and ck["adaptation"]["base_sha256"]==PUBLIC_HASH
        weights = ck["state_dict"]
        assert weights.keys()==before.keys()
        assert [k for k in weights if not torch.equal(weights[k],before[k])]==["conv1.conv1.weight"]
        assert torch.equal(weights["conv1.conv1.weight"][:,0],before["conv1.conv1.weight"][:,0])
        assert torch.isfinite(weights["conv1.conv1.weight"]).all()
    for cycle in ("cycle1","cycle2"):
        p = np.load(d/f"{cycle}_phase01.npy")
        assert p.shape==(3,3,288,288) and np.isfinite(p).all()
        np.testing.assert_allclose(p[0],np.load(RESULTS/"pilot"/f"{cycle}_phase01.npy")[0],atol=1e-7)


def write(name,rows):
    with (RESULTS/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean_by(rows,key):
    groups = {}
    for row in rows:
        groups.setdefault(row[key],[]).append(row)
    assert all(len(v)==len(SEEDS) for v in groups.values())
    return [{key:k,**{s:float(np.mean([r[s] for r in group])) for s in group[0] if s not in (key,"seed")}}
            for k,group in groups.items()]


def main():
    torch.set_num_threads(2)
    before = torch.load(PUBLIC,map_location="cpu",weights_only=True)
    sources, real = [],[]
    for seed in SEEDS:
        data={g:read_scores(g,seed) for g in GATES}
        for g in GATES:
            verify(g,seed,before)
            scores = data[g][0]
            for method in ("base","supervised","aligned"):
                sources.append(dict(seed=seed,model=g+"_"+method,**scores[method]["source"],**scores[method]["feature"]))
            delta = contrast(data,(g,"supervised"),(g,"aligned"))
            for cycle in ("cycle1","cycle2"):
                for key in ("radial_pct","cross_pct","edge_pct","temporal_pct"):
                    assert abs(delta[cycle+"_"+key]-scores["aligned_vs_supervised"][cycle][key]) < 5e-5
            real.append(dict(seed=seed,comparison=g+"_add_alignment",**delta))
        for m1,m2 in [("supervised","supervised"),("aligned","aligned"),("supervised","aligned")]:
            delta = contrast(data,("H_gate_clean",m1),("C2_gate_clean",m2))
            real.append(dict(seed=seed,comparison="H_"+m1+"_to_C2_"+m2,**delta))
    write("source_by_seed.csv",sources)
    write("real_by_seed.csv",real)
    write("source_mean.csv",mean_by(sources,"model"))
    write("real_mean.csv",mean_by(real,"comparison"))
    print("Checked 18 weights, paired sampling, matching original baselines and 9 output sets.")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RESULTS)
    RESULTS = parser.parse_args().root
    main()
