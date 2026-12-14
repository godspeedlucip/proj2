"""Isolate the phase assignment effect with a common, calibrated dynamic anatomy.
Both arms hold the phase CTs, beta, scanner, view order and FDK constant.
This diagnostic is NOT a replacement for the calibrated H simulator.
"""
from __future__ import annotations
import argparse
from copy import copy
from pathlib import Path
import json
import sys

import numpy as np
import tifffile as tf
from study import ROOT, DATA, REAL, SIM, CASE, HERE, HCase, fingerprint

sys.path.insert(0, str(ROOT/"get_data"))
import generate_h_pair as driver
from prior_h_projection import _project, _patch, _read, crop, TigreTool

PAGES = np.array([113,131,151,160,171,191,211,222,231])
SLICES = PAGES-1


def paired_projections(gates):
    if not CASE or "/" not in CASE:
        raise ValueError("Set RSTAR_FDA_CASE to the relative round4/series path for replay")
    rel = CASE.split("/",1)[1]
    directory = ROOT / "data/pig/AHFP-Round-4" / rel
    paths = {i:directory / f"IM{i:05d}_ct.nii.gz" for i in range(1,11)}
    settings = driver.recon.load_series_settings(driver.SET/"round4_heart_gt_settings.csv")[rel]
    cal = driver.SET / "round4_heart_calibration.csv"
    poly, _, _, _ = driver.load_series_calibration(cal, rel)
    cfg = driver.h.configure(driver.pg.load_noise(cal,rel,"iso",settings,directory,projection_only=True),
                             cal,rel,directory,settings)
    cfg.check_mapping({i:np.flatnonzero(gates[0]==i) for i in paths})
    scan = driver.heart.HeartScan(paths[1], settings)
    spec = cfg.signature["contrast"]
    plan = scan.plan
    remap = np.r_[plan.stride[::-1],plan.offset[::-1]]
    camera = np.zeros((600,6),"f4")
    camera[:,0] = scan.angles
    camera[:,1:3] = [settings.dso_mm,settings.dsd_mm]
    lines = np.full((2,600,474,648),np.nan,"f4")
    with np.load(spec["file"],allow_pickle=False) as z:
        np.testing.assert_array_equal(scan.angles,z["angle_rad"])
        np.testing.assert_array_equal(gates[0],z["phase"])
        lo, hi = z["high_lo"],z["high_hi"]
        for phase, path in paths.items():
            ids = np.flatnonzero((gates==phase).any(axis=0))
            hu = _read(path,scan)
            # Identical CT, projector and high-enhancement material in both groups.
            main = _project(hu,plan.shape,plan.off_origin,remap,camera[ids],local=False)
            mask = np.unpackbits(z[f"high_p{phase}"],count=int(np.prod(hi-lo))).reshape(hi-lo).view(bool)
            q = np.clip(TigreTool.hu_to_mu(hu[crop(lo,hi)]) - np.float32(.020),0,.020)*mask
            main += np.float32(spec["beta"])*_patch(q,scan,lo,camera[ids])
            for j in (0,1):
                use = gates[j,ids]==phase
                lines[j,ids[use]] = main[use]
            print("phase",phase,"unique projections",len(ids),flush=True)
            del hu, main, q
    shared = gates[0]==gates[1]
    np.testing.assert_array_equal(lines[0,shared],lines[1,shared])
    if not np.isfinite(lines).all():
        raise ValueError("Missing projected views")
    return scan, lines, poly, spec["beta"]


def reconstruct(scan, views, gate, poly, *, full=False):
    result = []
    for phase in range(11):
        ids = np.flatnonzero(gate==phase) if phase else np.arange(600)
        sub = copy(scan)
        sub.angles = np.ascontiguousarray(scan.angles[ids])
        y = driver.apply_reconstruction_calibration(driver.pg._ram_lak(views[ids],sub,noise=False),poly)
        result.append(y if full else y[SLICES])
        print("FDK",phase,len(ids),flush=True)
        del y
    return np.stack(result)


def profiles(x, bins=36, low=.03, high=.25):
    """Hann-windowed axial Fourier power in fixed frequency bands, normalized per slice."""
    h, w = x.shape[-2:]
    fy, fx = np.meshgrid(np.fft.fftfreq(h),np.fft.fftfreq(w),indexing="ij")
    freq = np.hypot(fy,fx)
    use = (freq>=low)&(freq<high)
    angle = np.arctan2(fy,fx)%np.pi
    idx = np.floor(angle[use]/np.pi*bins+.5).astype(int)%bins
    counts = np.bincount(idx,minlength=bins)
    win = np.outer(np.hanning(h),np.hanning(w))
    d = (x[1:]-x[0]).astype("f8")
    d -= d.mean(axis=(-1,-2),keepdims=True)
    magnitude = abs(np.fft.fft2(d*win))**2
    power = np.array([[np.bincount(idx, weights=plane[use], minlength=bins)/counts for plane in phase]
                      for phase in magnitude])
    return power/power.sum(-1,keepdims=True)


def compare(p, q):
    def corr(a,b):
        return float(np.corrcoef(a.ravel(),b.ravel())[0,1])
    def centered(a):
        return a-a.mean(0,keepdims=True)
    return dict(mean_phase_correlation=float(np.mean([corr(a,b) for a,b in zip(p.mean(1),q.mean(1))])),
                pooled_phase_angle=corr(p.mean(1), q.mean(1)),
                phase_centered=corr(centered(p.mean(1)),centered(q.mean(1))),
                first_page_113=corr(p[:,0],q[:,0]),
                by_page=[corr(a,b) for a,b in zip(p.transpose(1,0,2),q.transpose(1,0,2))])


def main(out):
    table = np.genfromtxt(out/"view_mapping.csv",delimiter=",",names=True,dtype=int)
    np.testing.assert_array_equal(table["projection_index0"],np.arange(600))
    gates = np.stack([table["H10"], table["cycle2_10"]])
    if any(set(row)!=set(range(1,11)) for row in gates):
        raise ValueError("Each view must have one phase from 1 to 10")
    case = HCase(SIM,CASE)
    orig = np.stack([v[SLICES] for v in [case.prior,*case.phase]])
    raw = sorted((DATA/"联影-重建-无导丝/result/cycle2").glob("phase_*_512X512X*.raw"))
    assert len(raw)==10
    actual = np.stack([tf.imread(REAL)[SLICES]]+[
        np.memmap(f,dtype="<i2",mode="r").reshape(-1,512,512)[SLICES+30,26:314,120:408]*np.float32(.00002)
        for f in raw])
    scan, lines, poly, beta = paired_projections(gates)
    sets = dict(real=actual,H_original=orig)
    for i, name in enumerate(("H_gate_clean","C2_gate_clean")):
        sets[name] = reconstruct(scan, lines[i],gates[i],poly)
    report = dict(pages=PAGES.tolist(),beta=beta,gate_sha256=fingerprint(out/"view_mapping.csv"),
                  same_views=int((gates[0]==gates[1]).sum()),comparisons={})
    for lo,hi in [(.03,.25),(.03,.10),(.10,.25)]:
        v = {k:profiles(x,low=lo,high=hi) for k,x in sets.items()}
        report["comparisons"][f"{lo:g}-{hi:g}"] = {k:compare(x,v["real"]) for k,x in v.items() if k!="real"}
        if hi == .25 and lo==.03:
            np.savez(out/"profiles.npz",**v)
    print(report["comparisons"]["0.03-0.25"])
    (out/"replay.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"results")
    main(parser.parse_args().out)
