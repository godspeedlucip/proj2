"""Fit a versioned isotropic ROI for each series while retaining intensity calibration."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import tifffile

from heart_grid import PHASES, PITCH, PROFILE, SHAPE, fit_boxes, source_image


def bbox(mask):
    mask = np.asanyarray(mask)
    bounds = []
    for axis in range(3):
        indices = np.flatnonzero(np.any(mask, axis=tuple(i for i in range(3) if i != axis)))
        if not len(indices):
            raise ValueError("Empty reference or phase heart mask")
        bounds.append([int(indices[0]), int(indices[-1]+1)])
    return np.array(bounds)


def reference_size(prior, mask):
    with tifffile.TiffFile(prior) as f:
        info = json.loads(f.imagej_metadata["Info"])
        if (f.series[0].axes != "ZYX" or f.series[0].shape != SHAPE or
                not np.allclose(info["output_spacing_zyx_mm"], PITCH)):
            raise ValueError("Expected the native isotropic ZYX heart Prior")
    with tifffile.TiffFile(mask) as f:
        mask_info = json.loads(f.imagej_metadata["Info"])
        for k in ("raw_crop_0_based_half_open_zyx", "axis_order_and_orientation", "output_spacing_zyx_mm"):
            if info[k] != mask_info[k]:
                raise ValueError(f"Reference mask differs from Prior in {k}")
        if f.series[0].axes != "ZYX" or f.series[0].shape != SHAPE:
            raise ValueError("Reference mask axes or shape mismatch")
        return np.diff(bbox(f.asarray()), axis=1).ravel() * PITCH


def update(round_root, source, destination, target, evidence, manual):
    with source.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        folder = round_root / row["series"]
        reference = source_image(folder / "IM00001_ct.nii.gz")
        native_pitch = np.array(reference.header.get_zooms()[:3], float)
        boxes, phases = [], []
        for phase in PHASES:
            path = folder / f"IM{phase:05d}_mask.nii.gz"
            if path.is_file():
                image = source_image(path, reference)
                boxes.append(bbox(image.dataobj))
                phases.append(phase)
        origin = "annotated_masks"
        if not boxes:
            if not manual or manual["series"] != row["series"] or round_root.name != f"AHFP-Round-{manual['round']}":
                raise ValueError(f"Missing masks and manual envelope for {folder}")
            boxes = [np.asarray(manual["conservative_box_0_based_half_open_zyx"])]
            origin = "manual_envelope_requires_review"
        fit = fit_boxes(boxes, native_pitch, target)
        union = np.array([np.min(np.array(boxes)[:,:,0],axis=0),np.max(np.array(boxes)[:,:,1],axis=0)])
        row.update(geometry_profile=PROFILE, geometry_source_scale=fit["scale"],
                   geometry_target_scale=fit["target_scale"], geometry_evidence=origin,
                   geometry_annotated_phases=" ".join(map(str,phases)), geometry_reference=evidence,
                   geometry_source_boundary_axes=" ".join(a for i,a in enumerate("zyx")
                        if union[0,i]==0 or union[1,i]==reference.shape[i]))
        for i,a in enumerate("zyx"):
            for key,value in [(f"center_{a}_index",fit["center"][i]),(f"output_{a}",SHAPE[i]),
                              (f"voxel_{a}_mm",PITCH),(f"margin_{a}_mm",fit["margin"][i]),
                              (f"native_length_{a}_mm",fit["native"][i]),(f"scaled_length_{a}_mm",fit["scaled"][i]),
                              (f"reference_length_{a}_mm",target[i]),(f"size_error_{a}_mm",fit["scaled"][i]-target[i]),
                              (f"heart_fraction_{a}",fit["scaled"][i]/(SHAPE[i]*PITCH))]:
                row["geometry_"+key] = value
        for obsolete in ("geometry_peak_heart_fraction","geometry_exact_grid_heart_fraction","geometry_outside_source_z_mm"):
            row.pop(obsolete,None)
        print(round_root.name,row["series"],phases,flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(destination)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("round-root","input-csv","output-csv","reference-prior","reference-mask"):
        p.add_argument("--"+opt,type=Path,required=True)
    p.add_argument("--reference-description",required=True)
    p.add_argument("--manual-envelope",type=Path)
    args=p.parse_args()
    target=reference_size(args.reference_prior,args.reference_mask)
    manual=json.loads(args.manual_envelope.read_text(encoding="utf8")) if args.manual_envelope else None
    update(args.round_root,args.input_csv,args.output_csv,target,args.reference_description,manual)


if __name__=="__main__":
    main()
