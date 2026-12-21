"""Knife start and hand position after the first descent (Figure 5 of the report).
usage: reach_figure.py <video root> <output.png>   needs r1_inrange, r1_official_s42, r2_official_s42, r2_inrange_s42"""
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def first_low(track):  # first local minimum of the hand height below 0.90 m: hand x, y and knife start x, y
    j = next(j for j in range(5, len(track) - 1) if track[j][9] < 0.90 and track[j + 1][9] >= track[j][9] - 0.0005)
    return track[j][7], track[j][8], track[3][1], track[3][2]


D = {d: [first_low(json.loads(l)["track"]) for l in open(f"{sys.argv[1]}/{d}/tracks.jsonl")] for d in ("r1_inrange", "r1_official_s42", "r2_official_s42", "r2_inrange_s42")}
for d, h in D.items():
    h = np.array(h); print(d, "corr x, y", *(round(np.corrcoef(h[:, i], h[:, i + 2])[0, 1], 2) for i in (0, 1)), "median distance (m)", np.median(np.hypot(*(h[:, :2] - h[:, 2:]).T)).round(3))
INK="#12463A"; OR="#E08A00"; HA="#3B6FB6"; RD="#C8322B"
plt.rcParams.update({"font.size":13,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#8C9994"})
fig,ax=plt.subplots(1,2,figsize=(9.4,4.4),sharex=True,sharey=True,layout="constrained")
for a,(pin,pout),t,own in((ax[0],("r1_inrange","r1_official_s42"),"Round 1 policy","r1"),(ax[1],("r2_official_s42","r2_inrange_s42"),"Round 2 policy","r2")):
    for (x,y),lab,k in(((6.75,3.0),"Round 1 knife area","r1"),((6.90,3.10),"evaluation knife area","r2")):
        a.add_patch(Rectangle((x,y),.1,.1,fill=k==own,fc="#E3EFEA",ec=INK,lw=1.4,ls="-" if k==own else "--",zorder=0))
        a.text(x+.05,y+.108 if k=="r2" else y-.036,("evaluation area" if k=="r2" else "Round 1 area")+("\nits data" if k==own else "\noutside its data"),ha="center",va="bottom" if k=="r2" else "top",fontsize=11.5,color=INK,linespacing=1.0)
    for d in(pin,pout):
        H=np.array(D[d]); 
        for h in H: a.plot([h[2],h[0]],[h[3],h[1]],color="#B8C2BE",lw=.6,zorder=1)
        a.plot(H[:,2],H[:,3],"o",ms=4,color=OR,zorder=2,label="knife at the start" if d==pin else None)
        a.plot(H[:,0],H[:,1],"x",ms=5,mew=1.4,color=HA if d==pin else RD,zorder=3,label="hand after first descent (knife inside its data)" if d==pin else "same, knife outside its data")
    a.set(title=t,xlabel="x (m)",aspect="equal",xlim=(6.72,7.03),ylim=(2.925,3.25))
ax[0].set_ylabel("y (m)"); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc="outside lower center",ncol=3,frameon=False)
fig.savefig(sys.argv[2],dpi=200)
