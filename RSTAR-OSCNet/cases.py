import json
import os
from pathlib import Path
import numpy as np
import tifffile as tf

HOME=Path(__file__).resolve().parent
BASE=Path(os.environ.get('RSTAR_BASE',HOME.parent))
DATA=Path(os.environ.get('RSTAR_DATA',BASE/'data'))
VIEW=Path(os.environ.get('RSTAR_VIEW',BASE.parent/'fsdownload'/'viewer_all_z'))
REAL=VIEW/'cycle1'
OTHER=VIEW.parent/'RSTAR_STAM_PIDA_MARVEL_full'
_manifest=HOME/'cases.local.json'
LOCAL=json.loads(_manifest.read_text(encoding='utf-8-sig')) if _manifest.is_file() else {}


def split(name):
    if name in LOCAL:
        return LOCAL[name]
    return {d.name:d.name for d in sorted((DATA/name).glob('*')) if d.is_dir()}


TRAIN,TEST=split('train'),split('test')
assert set(TRAIN).isdisjoint(TEST)
assert set(TRAIN.values()).isdisjoint(TEST.values())
PITCH=.456449


def pair(case):
    """Returns grain-retaining target and signed additive structure."""
    animal={**TRAIN,**TEST}[case]
    folder=DATA/('train' if case in TRAIN else 'test')/case
    if folder.is_dir():
        c=tf.imread(folder/'prior_image_clean.tif')+tf.imread(folder/'prior_noise_grain.tif')
        a=tf.imread(folder/'prior_noise_streak.tif')
    elif case in ('R2_01','R4_02','R5_06'):
        d=DATA/'E版随机十例_Prior'/'分量'/case
        c=tf.imread(d/'dynamic.tif')+tf.imread(d/'grain_E.tif')
        a=tf.imread(d/'streak.tif')
    elif case=='R6_09':
        d=DATA/'H版浓度比例标定'/'实测增强匹配两例'/case
        c=tf.imread(d/'matched_grain.tif')
        a=tf.imread(d/'matched_streak.tif')
        assert np.max(abs(c+a-tf.imread(d/'matched_prior_H.tif')))<2e-8
    else:
        d=DATA/'H版随机五例实测对比'/'contrast_h_prior'
        (f,)=d.glob(f'round{case[1]}/*_{animal}/*/prior_image.tif')
        c=tf.imread(f.parent/'prior_image_clean.tif')+tf.imread(f.parent/'prior_noise_grain.tif')
        a=tf.imread(f.parent/'prior_noise_streak.tif')
        assert np.max(abs(c+a-tf.imread(f)))<2e-8
    assert a.shape==c.shape==(256,288,288)
    return c,a


def save(path,x):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    a=x.astype('f4',copy=False)
    if not np.isfinite(a).all():
        raise FloatingPointError(str(path))
    tf.imwrite(path,a,imagej=True,photometric='minisblack',resolution=(1/PITCH,1/PITCH),
               metadata={'axes':'ZYX','unit':'mm','spacing':PITCH})
    assert np.array_equal(tf.memmap(path,mode='r'),a)
