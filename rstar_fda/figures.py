"""Figures from measured view indices, spectra and unwindowed predictions only."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parent / "results"
FONT = FontProperties(family=["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"])
plt.rcParams.update({"font.family":FONT.get_name(),"font.size":11,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.spines.bottom":False,"xtick.major.size":0,"ytick.major.size":0,
                     "axes.labelcolor":"#394F64","xtick.color":"#394F64","ytick.color":"#394F64"})
NAVY = "#142e43"
TEAL = "#008378"
AMBER = "#bf631e"


def label(fig,x,y,s,size=11,color=NAVY,weight="normal",**kwargs):
    fig.text(x,y,s,ha="left",va="center",fontsize=size,color=color,fontweight=weight,**kwargs)


def gates():
    table = np.genfromtxt(ROOT/"view_mapping.csv",delimiter=",",names=True,dtype=int)
    info = json.loads((ROOT/"replay.json").read_text(encoding="utf-8"))
    m = info["comparisons"]["0.03-0.25"]
    a, b = [m[k]["pooled_phase_angle"] for k in ("H_gate_clean","C2_gate_clean")]
    v = np.load(ROOT/"profiles.npz")
    fig = plt.figure(figsize=(13,8.9),facecolor="white")
    label(fig,.06,.948,f"按实测视角重新分相后，方向谱相关系数从 {a:.3f} 升至 {b:.3f}",20,weight="bold")
    label(fig,.06,.898,"同一只模拟猪心  |  600 帧、10 相、9 个轴位层面  |  两组模拟都关闭造影时间调制、颗粒噪声和附加条纹",11,"#4b6679")
    label(fig,.06,.833,"01    逐帧分相表",13,weight="bold")
    label(fig,.27,.833,"600 帧中有 63 帧的原相位编号相同。灰色虚线标记两组使用同一相位的投影。",10,"#4b6679")
    ax = fig.add_axes([.081,.637,.856,.15])
    x = np.arange(600)
    ax.vlines(x[table["H10"]==table["cycle2_10"]],.5,10.5,color="#bdcbd1",ls="--",lw=.7,zorder=0)
    for k,col,name in [("H10",AMBER,"H 分相"),("cycle2_10",TEAL,"实测 Cycle 2")]:
        ax.step(x,table[k],where="mid",lw=1.65,color=col,label=name)
    ax.set(xlim=(-1,600),ylim=(.3,10.7),xticks=[0,100,200,300,400,500,599],yticks=[1,5,10],
           ylabel="相位",xlabel="投影序号（从 0 开始）")
    ax.grid(axis="y",lw=.4,alpha=.25)
    ax.legend(ncol=2,loc="lower right",bbox_to_anchor=(1.,-.52),frameon=False,fontsize=10)
    label(fig,.06,.515,"02    分相 FDK 减去各自的 Prior 后，逐相比较方向谱",13,weight="bold")
    for i,(name,key,col) in enumerate([("模拟 · H 分相","H_gate_clean",AMBER),
                                          ("模拟 · Cycle 2 分相","C2_gate_clean",TEAL),
                                          ("实测 · Cycle 2","real",NAVY)]):
        left=.084+i*.298
        ax=fig.add_axes([left,.226,.258,.19])
        im=ax.imshow(v[key].mean(1),aspect="auto",interpolation="nearest",cmap="magma",
                     norm=PowerNorm(.58,vmin=0,vmax=.18))
        ax.set_title(name,color=col,fontsize=12,pad=11,fontweight="bold")
        ax.set(xticks=np.arange(0,36,6),xticklabels=[f"{j}°" for j in range(0,180,30)],
               yticks=[0,4,9],yticklabels=[1,5,10])
        if i==0:
            ax.set_ylabel("相位")
    ax = fig.add_axes([.083,.140,.233,.014])
    fig.colorbar(im,cax=ax,orientation="horizontal",ticks=[0,.02,.06,.12,.18],format=PercentFormatter(1,decimals=0))
    ax.tick_params(labelsize=9)
    label(fig,.36,.149,"横轴为频谱方向。每相、每层按 36 个方向归一化，再对九层取平均。",10,"#4b6679")
    label(fig,.36,.11,"颜色为频带内相对功率，三图共用色标。频率范围为 0.03 至 0.25 周期 / 像素。",10,"#4b6679")
    label(fig,.06,.046,"方向谱描述输入的纹理分布，不能单独判断重建误差或运动恢复是否改善。",11,NAVY,weight="bold")
    fig.savefig(ROOT/"view_alignment.png",dpi=145)
    plt.close(fig)


def examples():
    fig = plt.figure(figsize=(13.5,8),facecolor="#101b26")
    label(fig,.041,.94,"第 113 层  |  加入 Prior 对齐后，哪些区域发生了变化？",19,"white","bold")
    label(fig,.041,.881,"原 H 模拟训练   /   公开 RSTAR Stage II 起点   /   随机种子 2026   /   两套分相均展示各自第 1 相",11,"#bbcfdf")
    titles=["原始公开权重","纯监督微调","监督微调 + 特征对齐","对齐组 − 纯监督组"]
    for j,t in enumerate(titles):
        label(fig,.09+j*.226,.803,t,12,"#e0f0ff","bold")
    for i in range(2):
        p=np.load(ROOT/"pilot"/f"cycle{i+1}_phase01.npy")[:,0]
        bottom=.429-.337*i
        label(fig,.013,bottom+.155,f"Cycle {i+1}",11,"#abc5df","bold")
        for j,x in enumerate([*p,p[2]-p[1]]):
            ax = fig.add_axes([.088+j*.226,bottom,.187,.315])
            if j<3:
                ax.imshow(x,cmap="gray",vmin=0,vmax=.05,interpolation="nearest")
            else:
                ax.imshow(x,cmap="RdBu_r",vmin=-.001,vmax=.001,interpolation="nearest")
            ax.axis("off")
    label(fig,.041,.041,"前三列共用 0 至 0.05 $\\mathrm{mm}^{-1}$ 灰度窗。差值窗为 ±0.001 $\\mathrm{mm}^{-1}$，红色表示升高，蓝色表示降低。两行来自同一次扫描。",10,"#c0d8e6")
    fig.savefig(ROOT/"reconstruction.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    ROOT = parser.parse_args().root
    gates()
    examples()
