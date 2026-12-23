from collections import defaultdict
from pathlib import Path
import json
import statistics as stats
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from paths import ARTIFACTS as W
COLORS={"XGBoost":"#145d91","Random Forest":"#9b5404","RBF-SVM":"#397358"}
MARKERS={"XGBoost":"o","Random Forest":"s","RBF-SVM":"^"}
FAMILIES=tuple(COLORS)
ARMS=("Raw","PCA","PCA Fixed ZZ","PCA Centered ZZ","MI","MI Fixed ZZ","MI Centered ZZ")
LABELS={"Raw":"Full classical","PCA":"PCA-8 classical","PCA Fixed ZZ":"PCA-8 fixed ZZ",
        "PCA Centered ZZ":"PCA-8 CKTA ZZ","MI":"MI-8 classical",
        "MI Fixed ZZ":"MI-8 fixed ZZ","MI Centered ZZ":"MI-8 CKTA ZZ"}
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
                     "font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelcolor":"#202833","xtick.color":"#202833","ytick.color":"#202833",
                     "axes.titlecolor":"#16283d","figure.facecolor":"white"})

def load(pattern):
    return [r for path in sorted(W.glob(pattern)) for r in json.loads(path.read_text(encoding="utf8"))]

def group(rows, keys):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups

def avg(rows,key):
    return stats.mean(r[key] for r in rows)

def sd(rows,key):
    return stats.stdev(r[key] for r in rows) if len(rows)>1 else 0

def pm(rows,key,digits=3):
    mean=f"{avg(rows,key):.{digits}f}"
    return mean if len(rows)==1 else f"{mean} ± {sd(rows,key):.{digits}f}"

def points(ax, data, title, arms, measure="macro_f1", names=True):
    gr=group(data,("arm","family"))
    n=len(arms)
    for i in range(n):
        if i%2==0: ax.axhspan(i-.48,i+.48,color="#eef3f6",zorder=0)
    for j,fam in enumerate(FAMILIES):
        for i,arm in enumerate(arms):
            obs=gr.get((arm,fam))
            if not obs: continue
            ax.errorbar(avg(obs,measure),i+(j-1)*.18,xerr=sd(obs,measure),
                        fmt=MARKERS[fam],color=COLORS[fam],markersize=4,elinewidth=.9,
                        capsize=1.8,linestyle="none",clip_on=False,zorder=3)
    ax.set_xlim(-.015,1.015)
    ax.set_ylim(n-.48,-.48)
    ax.set_yticks(range(n),[LABELS[i] for i in arms] if names else [""]*n)
    ax.tick_params(axis="y",length=0,pad=4)
    ax.xaxis.set_major_locator(MultipleLocator(.2))
    ax.grid(axis="x",color="#c9d2da",linewidth=.55,zorder=1)
    ax.set_title(title,loc="left",fontweight="bold",pad=6)
    ax.set_xlabel("Average precision" if measure=="ap" else "Macro-F1")
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#9aa8b5")

def legend(fig):
    legend=[Line2D([],[],marker=MARKERS[f],color=COLORS[f],linestyle="None",label=f,markersize=5) for f in FAMILIES]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.55,.014),ncol=3,
               frameon=False,borderaxespad=0,handletextpad=.3,columnspacing=1.0)

def comparison_plots(cu,esa,unsw):
    if cu:
        fig,axs=plt.subplots(2,2,figsize=(6.5,4.85))
        for i,name in enumerate(("raw","augmented")):
            for j,protocol in enumerate(("default","tuned")):
                subset=[r for r in cu if r["name"]==name and r["protocol"]==protocol]
                points(axs[i,j],subset,f"{name.capitalize()} / {protocol}",ARMS,names=j==0)
                if not subset: axs[i,j].text(.55,3,"Pending",ha="center",color="#394e66")
        fig.subplots_adjust(left=.22,right=.985,bottom=.13,top=.94,wspace=.18,hspace=.58)
        legend(fig)
        fig.savefig(W/"figure_cucd.png",dpi=320)
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.65))
    for j,protocol in enumerate(("Default","Tuned")):
        points(axs[j],[r for r in esa if r["protocol"]==protocol],protocol,ARMS,measure="ap",names=j==0)
    fig.subplots_adjust(left=.22,right=.985,bottom=.24,top=.88,wspace=.18)
    legend(fig)
    fig.savefig(W/"figure_esa_clean.png",dpi=320)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.40))
    for j,source in enumerate(("Satellite1","Satellite2")):
        dest=3-int(source[-1])
        points(axs[j],[r for r in unsw if r["source"]==source],f"Satellite {source[-1]} to {dest}",
               ARMS[:4],names=j==0)
    fig.subplots_adjust(left=.22,right=.985,bottom=.27,top=.87,wspace=.18)
    legend(fig)
    fig.savefig(W/"figure_unsw_clean.png",dpi=320)
    plt.close(fig)

def noise_plot(noise):
    if not noise: return
    arms=ARMS[1:4]
    styles=(("#145d91","o"),("#9b5404","s"),("#397358","^"))
    fig,axs=plt.subplots(1,3,figsize=(6.5,2.55),sharey=True)
    for ax,family in zip(axs,FAMILIES):
        g=group([r for r in noise if r["family"]==family],("arm","rho"))
        for arm,(color,marker) in zip(arms,styles):
            rho=sorted({key[1] for key in g if key[0]==arm})
            x=np.array(rho)*100
            center=np.array([avg(g[arm,n],"macro_f1") for n in rho])
            spread=np.array([sd(g[arm,n],"macro_f1") for n in rho])
            ax.plot(x,center,color=color,marker=marker,markersize=3.4,linewidth=1.05)
            ax.fill_between(x,np.maximum(0,center-spread),np.minimum(1,center+spread),
                            color=color,alpha=.11,lw=0)
        ax.set_title(family,fontweight="bold")
        ax.set_xlabel("Noise (%)")
        ax.set_xticks([0,20,40,60])
        ax.set_xlim(-2,72)
        ax.set_ylim(0,1.03)
        ax.grid(axis="y",color="#d2dbe3",lw=.6)
    axs[0].set_ylabel("Macro-F1")
    handles=[Line2D([],[],marker=m,color=c,label=LABELS[a],markersize=4) for a,(c,m) in zip(arms,styles)]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.53,.014),columnspacing=1)
    fig.subplots_adjust(left=.095,right=.99,bottom=.25,top=.88,wspace=.17)
    fig.savefig(W/"figure_cucd_noise.png",dpi=320)
    plt.close(fig)
