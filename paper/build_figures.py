from pathlib import Path
import csv, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
D=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"data"
F=ROOT/"figures"; F.mkdir(exist_ok=True)
def read(name):
    with (D/name).open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def budget(c): return "10%" if c.startswith("10%") else c
names={"A":"ResNet-18","B":"FixMatch","C":"Dual-Head","D":"SimCLR"}
colors={"A":"#355d82","B":"#c57b38","C":"#418a75","D":"#825b9c"}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
runs=[r for r in read("per_seed_runs.csv") if r["model"] in names and budget(r["condition"]) in ("10%","100%")]
for a in names:
    for b in ("10%","100%"):
        cohort=[r for r in runs if r["model"]==a and budget(r["condition"])==b]
        if len({r["variant"] for r in cohort})>1 or len({r["seed"] for r in cohort})!=len(cohort):
            raise ValueError(f"Ambiguous primary cohort: {a} {b}; choose one protocol before plotting.")
fig,axes=plt.subplots(1,2,figsize=(7,2.7),sharey=True)
for ax,metric in zip(axes,["macro_f1","rare_macro_f1"]):
    for i,a in enumerate(names):
        for j,b in enumerate(("10%","100%")):
            values=[float(r[metric])*100 for r in runs if r["model"]==a and budget(r["condition"])==b and r.get(metric)]
            if not values: continue
            y=i+(j-.5)*.28
            ax.barh(y,np.mean(values),height=.25,color=colors[a],alpha=.55 if j==0 else 1,xerr=np.std(values,ddof=1) if len(values)>1 else None,capsize=2)
            ax.scatter(values,[y]*len(values),s=8,c="black",zorder=3)
    ax.set_xlim(0,105);ax.set_title(metric.replace("_"," ").title());ax.set_xlabel("Percent");ax.grid(axis="x",alpha=.2)
axes[0].set_yticks(range(4),list(names.values()));axes[0].invert_yaxis()
fig.text(.5,.005,"Light: 10% labels; dark: 100%. Dots: individual seeds.",ha="center",fontsize=8)
fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(F/"comparison.pdf");plt.close(fig)
rows=read("per_class_runs.csv")
classes=["Near-full","Donut","Random","Scratch","Loc","Center","Edge-Loc","Edge-Ring","none"]
fig,ax=plt.subplots(figsize=(7,3.8))
slots=[(a,b) for b in ("10%","100%") for a in names]
z=np.full((len(slots),9),np.nan)
for i,(a,b) in enumerate(slots):
    for j,c in enumerate(classes):
        v=[float(r["f1"]) for r in rows if r["model"]==a and budget(r["condition"])==b and r["class"]==c and r.get("f1")]
        if v:z[i,j]=np.mean(v)
im=ax.imshow(z,vmin=0,vmax=1,cmap="Blues",aspect="auto")
ax.set_xticks(range(9),classes,rotation=30,ha="right")
ax.set_yticks(range(len(slots)),[names[a]+" "+b for a,b in slots])
ax.axhline(3.5,color="white",lw=2)
for i in range(len(slots)):
    for j in range(9):
        if np.isfinite(z[i,j]):ax.text(j,i,f"{z[i,j]:.2f}",ha="center",va="center",color="white" if z[i,j]>.65 else "black",fontsize=8)
fig.colorbar(im,ax=ax,label="Mean F1");fig.tight_layout();fig.savefig(F/"per_class.pdf");plt.close(fig)
hist=read("history.csv")
fig,axes=plt.subplots(1,2,figsize=(7,2.6))
for ax,b in zip(axes,("10%","100%")):
    for a in names:
        g=[r for r in hist if r["model"]==a and budget(r["condition"])==b and r.get("val.macro_f1")]
        ep=sorted(set(int(r["epoch"]) for r in g))
        if not ep:continue
        vals=[np.array([float(r["val.macro_f1"]) for r in g if int(r["epoch"])==e]) for e in ep]
        mu=np.array([v.mean() for v in vals]);sd=np.array([v.std(ddof=1) if len(v)>1 else np.nan for v in vals])
        ax.plot(ep,mu,color=colors[a],label=names[a]);ax.fill_between(ep,mu-sd,mu+sd,color=colors[a],alpha=.13)
    ax.set_title(b+" labeled");ax.set_xlabel("Epoch");ax.set_ylim(0,1);ax.grid(alpha=.2)
axes[0].set_ylabel("Validation macro-F1");axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(F/"learning.pdf");plt.close(fig)
# Optional supplementary control; never mixed into the four-model chart.
if (D/"resnet10_control_per_seed.csv").is_file():
    ctrl=read("resnet10_control_per_seed.csv")
    pc=read("resnet10_control_per_class.csv")
    fig,axes=plt.subplots(1,2,figsize=(7,3.0))
    ms=["macro_f1","balanced_accuracy","accuracy","rare_macro_f1"]
    ns=["Supervised ResNet-10","Dual-Head ResNet-10"]
    for i,n in enumerate(ns):
        values=np.array([[float(r[m])*100 for m in ms] for r in ctrl if r["model"]==n])
        yy=np.arange(4)+(i-.5)*.3
        axes[0].barh(yy,values.mean(0),height=.28,xerr=values.std(0,ddof=1),capsize=2,color=["#355d82","#418a75"][i],label=n)
        means=[];sds=[]
        for c in classes:
            vs=[float(r["f1"])*100 for r in pc if r["control_model"]==n and r["class"]==c]
            means.append(np.mean(vs));sds.append(np.std(vs,ddof=1))
        axes[1].bar(np.arange(9)+(i-.5)*.32,means,width=.3,yerr=sds,capsize=1.5,color=["#355d82","#418a75"][i])
    axes[0].set_yticks(range(4),["Macro-F1","Balanced acc.","Accuracy","Rare F1"]);axes[0].invert_yaxis();axes[0].set_xlim(0,105);axes[0].set_xlabel("Percent");axes[0].legend(fontsize=6,loc="lower right")
    axes[1].set_xticks(range(9),classes,rotation=45,ha="right");axes[1].set_ylabel("Per-class F1 (%)");axes[1].set_ylim(0,110)
    fig.suptitle("ResNet-10 control at 100% labels (three seeds)",fontsize=10)
    fig.tight_layout();fig.savefig(F/"resnet10_control.pdf");plt.close(fig)
print("Wrote four-model comparison, both-budget per-class and learning figures, plus supplemental control when available.")
