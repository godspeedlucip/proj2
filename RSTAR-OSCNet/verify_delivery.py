"""Audit saved volumes, phase counts, location, window rendering and metadata."""
import hashlib
import json
import numpy as np
import tifffile as tf
from PIL import Image
from cases import HOME,REAL,VIEW
from viewer import PAGES,TAGS,gray


def audit():
    d=HOME/'public_comparison'
    ui=HOME/'viewer'
    metrics=json.loads((ui/'metrics.js').read_text(encoding='utf-8').split('=',1)[1].strip().rstrip(';'))
    for k,n in [('cycle1',11),('cycle2',10)]:
        assert metrics[k]==json.loads((d/k/'metrics.json').read_text())
        files={tag:sorted((d/k/tag).glob('phase_*.tif')) for tag in TAGS}
        assert all(len(v)==n for v in files.values())
        for tag,paths in files.items():
            for path in paths:
                v=tf.memmap(path,mode='r')
                assert v.dtype==np.float32 and v.shape==(256,288,288) and np.isfinite(v).all()
                with tf.TiffFile(path) as f:
                    assert f.is_imagej and f.series[0].axes=='ZYX'
                    assert f.imagej_metadata['spacing']==.456449
        for page in PAGES:
            z=page-1
            x={tag:np.stack([tf.memmap(f,mode='r')[z] for f in paths]) for tag,paths in files.items()}
            for key,window in [('normal',(0,.05)),('tissue',(.012,.038)),('diff',(-.001,.001))]:
                with Image.open(ui/f'{k}_{page}_{key}.png') as f:
                    pixels=np.asarray(f).reshape(n,288,-1,288)
                if key=='diff':
                    assert pixels.shape[2]==4
                    for i,tag in enumerate(TAGS[1:]):
                        assert np.array_equal(pixels[:,:,i],gray(x[tag]-x['baseline'],*window))
                else:
                    assert pixels.shape[2]==6
                    for i,tag in enumerate(TAGS):
                        assert np.array_equal(pixels[:,:,i+1],gray(x[tag],*window))
                    if key=='normal':
                        with Image.open(VIEW/k/'slices'/f'z{z:03d}.png') as f:
                            assert np.array_equal(pixels[:,:,0],np.asarray(f.convert('L')).reshape(n+1,288,4,288)[1:,:,0])
        print(k,n*len(TAGS),'TIFFs checked,',len(PAGES)*n,'viewer positions checked')
    ck=HOME/'control/prior_1000.pt'
    print('Selected checkpoint SHA-256',hashlib.sha256(ck.read_bytes()).hexdigest())


if __name__=='__main__':
    audit()
