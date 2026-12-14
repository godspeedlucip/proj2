"""Render physical measurements to an offline viewer, with shared fixed windows."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import tifffile as tf
from PIL import Image,ImageDraw,ImageFont
from cases import HOME,VIEW
from directions import Z

ROOT=HOME/'public_comparison'
OUT=HOME/'viewer'
PAGES=sorted([int(z+1) for z in Z]+[114])
TAGS=['baseline','osc','abhc','adapt','control']


def gray(x,lo=0,hi=.05):
    return np.rint(np.clip((x-lo)*(255/(hi-lo)),0,255)).astype('u1')


def render(cycle):
    d=ROOT/cycle
    n=11 if cycle=='cycle1' else 10
    vols={k:[tf.memmap(f,mode='r') for f in sorted((d/k).glob('phase_*.tif'))] for k in TAGS}
    assert all(len(a)==n for a in vols.values())
    def one(page):
        z=page-1
        with Image.open(VIEW/cycle/'slices'/f'z{z:03d}.png') as image:
            ref=np.asarray(image.convert('L')).reshape(n+1,288,4,288)[1:,:,0]
        raw={k:np.stack([x[z] for x in v]) for k,v in vols.items()}
        base=raw['baseline']
        for window,limits in [('normal',(0,.05)),('tissue',(.012,.038))]:
            stack=[ref] if window=='normal' else [gray(ref.astype('f4')/5100,*limits)]
            stack+=[gray(raw[k],*limits) for k in TAGS]
            canvas=np.concatenate(stack,axis=-1).reshape(n*288,-1)
            Image.fromarray(canvas).save(OUT/f'{cycle}_{page}_{window}.png',compress_level=2)
        canvas=np.concatenate([gray(raw[k]-base,-.001,.001) for k in TAGS[1:]],axis=-1).reshape(n*288,-1)
        Image.fromarray(canvas).save(OUT/f'{cycle}_{page}_diff.png',compress_level=2)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one,PAGES))


def preview():
    target=Image.new('RGB',(1184,716),'#081724')
    g=ImageDraw.Draw(target)
    font='C:/Windows/Fonts/msyh.ttc'
    title=ImageFont.truetype(font,24)
    small=ImageFont.truetype(font,17)
    g.text((12,12),'Cycle 1    /    相位 01                                     公开权重配对实验',font=title,fill='#f4f8fa')
    for i,t in enumerate(['原 H E200 · 仅作定位','公开 RSTAR','公开 RSTAR + OSCNet','差值 · 第三列减第二列']):
        g.text((12+i*294,59),t,font=small,fill='#9ddcd9' if i==2 else '#e1ebf3')
    for j,page in enumerate([113,171]):
        with Image.open(OUT/f'cycle1_{page}_normal.png') as s,Image.open(OUT/f'cycle1_{page}_diff.png') as d:
            for i in range(4):
                col=[0,1,5,3][i]
                tile=(s if i<3 else d).crop((288*col,0,288*(col+1),288))
                x,y=6+294*i,88+294*j
                target.paste(tile,(x,y))
                if i==0:
                    g.rectangle((x,y,x+80,y+25),fill='#081724')
                    g.text((x+5,y+1),'第 '+str(page)+' 层',font=small,fill='white')
    g.text((12,682),'显示范围 0–0.05 /mm       差值窗 ±0.001 /mm，灰色为零       两行分别对应 z = 112 和 170',font=small,fill='#bdd2e0')
    target.save(OUT/'preview.png')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for cycle in ['cycle1','cycle2']:
        render(cycle)
    preview()
    data={c:json.loads((ROOT/c/'metrics.json').read_text()) for c in ['cycle1','cycle2']}
    (OUT/'metrics.js').write_text('const metrics = '+json.dumps(data)+';',encoding='utf-8')
