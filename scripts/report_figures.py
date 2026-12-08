"""Turn saved wafer experiment JSON (directories or ZIPs) into report-ready figures and CSVs.

No retraining or checkpoint downloads. Test performance is never used to select
checkpoints. Legacy protocols are kept separate from newly fingerprinted runs.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

CLASSES = ["none","Center","Donut","Edge-Loc","Edge-Ring","Loc","Near-full","Random","Scratch"]
RARE = ["Near-full","Donut","Random"]  # fixed a priori for WM-811K; not chosen from test scores
METRICS = ["macro_f1","balanced_accuracy","accuracy","macro_precision","macro_recall",
           "defect_macro_f1","defect_macro_recall","rare_macro_f1","rare_macro_recall",
           "duplicate_fraction","elapsed_seconds","best_epoch","labeled_samples_seen","unlabeled_samples_seen"]
PRIORS = ["matched","uniform","reversed"]
SEEDS = {42,123,456}
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.alpha":.18,"axes.axisbelow":True,"savefig.facecolor":"white"})


def stable_id(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str).encode()).hexdigest()[:10]


def read_sources(sources):
    for source in map(Path,sources):
        if source.is_file() and source.suffix.lower()==".zip":
            with zipfile.ZipFile(source) as z:
                names=set(z.namelist())
                for p in sorted(names):
                    if PurePosixPath(p).name!="protocol.json":
                        continue
                    root=PurePosixPath(p).parent
                    def get(name):
                        q=str(root/name)
                        return json.loads(z.read(q)) if q in names else None
                    yield str(source)+"!"+str(root),get("protocol.json"),get("history.json"),get("test_metrics.json")
        elif source.is_dir():
            for p in sorted(source.rglob("protocol.json")):
                def get(name):
                    q=p.parent/name
                    return json.loads(q.read_text(encoding="utf8")) if q.is_file() else None
                yield str(p.parent),get("protocol.json"),get("history.json"),get("test_metrics.json")
        else:
            raise FileNotFoundError(source)


def protocol_keys(p):
    # Separate data cohorts using recorded hashes when available. Old runs lack
    # hashes; matching sizes/seed alone do NOT establish identical sample IDs.
    cohort={k:p.get(k) for k in ("split_hashes","label_hash","data_seed","split_mode",
                                "preparation_seed","prepared_image_size","train_split_size",
                                "validation_size","test_size")}
    cfg=p.get("run_config")
    # Paths and model RNG seed are deliberately excluded; data RNG is retained.
    cfg={k:v for k,v in cfg.items() if k not in ("seed","output","data_dir","init_backbone","workers")} if cfg else None
    prior=p.get("controlled_prior") or {}
    pre=p.get("pretraining_protocol") or {}
    pre_cfg=pre.get("run_config") or {}
    pre_cfg={k:v for k,v in pre_cfg.items() if k not in ("seed","output","data_dir","init_backbone","workers")}
    group={**cohort,"labeled_ids_hash":p.get("labeled_ids_hash"),"label_fraction":p.get("label_fraction"),
           "method":p.get("method"),"backbone":p.get("backbone"),"transformer_mode":p.get("transformer_mode"),
           "unlabeled_source":p.get("unlabeled_source"),"prior":prior.get("mode"),
           "u_size":prior.get("n_selected",p.get("real_unlabeled_size",0)),
           "unlabeled_ids_hash":p.get("unlabeled_ids_hash"),"device":p.get("device"),
           "hardware":p.get("hardware"),"balanced_sampling":p.get("balanced_sampling",False),
           "amp_enabled":p.get("amp_enabled"),"config":cfg,"git_commit":p.get("git_commit"),
           "git_dirty":p.get("git_dirty"),"pretraining_config":pre_cfg,"pretraining_u_hash":pre.get("unlabeled_ids_hash"),"pretraining_commit":pre.get("git_commit")}
    comparison=stable_id({**cohort,"fraction":p.get("label_fraction"),"labeled_ids_hash":p.get("labeled_ids_hash")})
    # The same prior-shift series must differ only in the U prior/realization.
    series=dict(group)
    for k in ("prior","unlabeled_ids_hash"):
        series.pop(k,None)
    if series["config"]:
        series["config"]={k:v for k,v in series["config"].items() if k!="prior_mode"}
    budget=dict(group)
    for k in ("label_fraction","labeled_ids_hash","unlabeled_ids_hash"):
        budget.pop(k,None)
    if budget["config"]:
        budget["config"]={k:v for k,v in budget["config"].items() if k!="label_fraction"}
    return stable_id(group),stable_id(cohort),comparison,stable_id(series),stable_id(budget)


def collect(sources):
    rows=[]; classes=[]; histories=[]; matrices={}; protocols=[]; warnings=[]; seen=set()
    for path,p,h,m in read_sources(sources):
        if not p or not h:
            warnings.append(f"Skipped missing protocol/history: {path}")
            continue
        if p.get("classes")!=CLASSES:
            raise ValueError(f"Class order differs: {path}")
        if p.get("completed") is False or (p.get("run_config") and not p.get("completed")):
            warnings.append(f"Skipped incomplete run: {path}")
            continue
        pretrain=p.get("method")=="simclr-pretrain"
        if not m and not pretrain:
            warnings.append(f"Skipped missing test metrics: {path}")
            continue
        if pretrain and not p.get("completed"):
            warnings.append(f"Legacy pretraining completeness cannot be verified: {path}")
        gid,cohort,comparison,series,budget=protocol_keys(p)
        seed=int(p["seed"])
        if (gid,seed) in seen:
            raise ValueError(f"Duplicate seed in identical protocol group: {path}; remove duplicate input.")
        seen.add((gid,seed))
        prior=p.get("controlled_prior") or {}
        label=f'{p["method"]} {p["backbone"]} {100*p["label_fraction"]:g}% {p["unlabeled_source"]}'
        if prior.get("mode"):
            label+=" / "+prior["mode"]
        if p.get("transformer_mode"):
            label+=" / "+p["transformer_mode"]
        if p.get("balanced_sampling"):
            label+=" / balanced"
        label+=f' / {p.get("device","unknown")} [{gid[:6]}]'
        row={"group":gid,"label":label,"cohort":cohort,"comparison":comparison,"prior_series":series,"budget_series":budget,
             "run":path,"seed":seed,"method":p["method"],"backbone":p["backbone"],
             "label_fraction":p["label_fraction"],"data_seed":p.get("data_seed"),
             "unlabeled_source":p["unlabeled_source"],"prior":prior.get("mode","n/a"),
             "u_size":prior.get("n_selected",p.get("real_unlabeled_size",0)),
             "u_unique":prior.get("unique_samples",p.get("real_unlabeled_size")),
             "duplicate_fraction":prior.get("duplicate_fraction",0 if p["unlabeled_source"]=="real" else np.nan),
             "labeled_train_size":p.get("labeled_train_size"),"test_size":p.get("test_size"),
             "device":p.get("device"),"hardware":p.get("hardware"),"git_commit":p.get("git_commit"),
             "split_mode":p.get("split_mode"),"epochs":len(h),"elapsed_seconds":p.get("elapsed_seconds"),
             "balanced_sampling":p.get("balanced_sampling",False),
             "fingerprinted":bool(p.get("split_hashes") and p.get("labeled_ids_hash")),
             "best_epoch":p.get("best_epoch",max(h,key=lambda e:e.get("val",{}).get("macro_f1",-float("inf")))["epoch"] if not pretrain else min(h,key=lambda e:e["train"]["contrastive_loss"])["epoch"])}
        for key in ("labeled_samples_processed","unlabeled_samples_processed"):
            vals=[e.get("train",{}).get(key) for e in h]
            row[key.replace("processed","seen")]=sum(vals) if all(v is not None for v in vals) else np.nan
        # Pretraining time is accounted for only if explicit provenance is saved.
        row["pretraining_elapsed_seconds"]=p.get("pretraining_elapsed_seconds")
        row["total_elapsed_seconds"]=(p["elapsed_seconds"]+p["pretraining_elapsed_seconds"]
             if p.get("elapsed_seconds") is not None and p.get("pretraining_elapsed_seconds") is not None
             else p.get("elapsed_seconds") if p["method"]!="simclr-finetune" else np.nan)
        if not row["fingerprinted"]:
            warnings.append(f"Legacy run (split/sample identity and full config not verified): {path}")
        protocols.append({"run":path,"group":gid,"protocol":p})
        for e in h:
            histories.append({"group":gid,"label":label,"seed":seed,"epoch":e["epoch"],
                              **{"train."+k:v for k,v in e["train"].items() if isinstance(v,(int,float))},
                              **{"val."+k:v for k,v in e["val"].items() if isinstance(v,(int,float))},
                              **{f"pseudo.{key}.{cls}":values[i] for key,values in e["train"].get("pseudo_diagnostics",{}).items() for i,cls in enumerate(CLASSES)}})
        if m:
            cm=np.asarray(m["confusion_matrix"],dtype=np.int64)
            if cm.shape!=(9,9) or (cm<0).any() or cm.sum()!=p["test_size"]:
                raise ValueError(f"Invalid confusion matrix: {path}")
            rep=m["report"]
            for i,c in enumerate(CLASSES):
                if int(rep[c]["support"])!=cm[i].sum():
                    raise ValueError(f"Support mismatch: {path} {c}")
                classes.append({"group":gid,"label":label,"seed":seed,"class":c,"support":int(cm[i].sum()),
                                "precision":rep[c]["precision"],"recall":rep[c]["recall"],"f1":rep[c]["f1-score"]})
            if gid in matrices and not np.array_equal(matrices[gid][0].sum(axis=1),cm.sum(axis=1)):
                raise ValueError(f"Test support differs across seeds: {path}")
            matrices.setdefault(gid,[]).append(cm)
            row.update({k:m[k] for k in ("macro_f1","balanced_accuracy","accuracy")})
            row.update(macro_precision=rep["macro avg"]["precision"],macro_recall=rep["macro avg"]["recall"],
                       weighted_f1=rep["weighted avg"]["f1-score"],error_rate=1-m["accuracy"])
            for tag,cs in (("defect",CLASSES[1:]),("rare",RARE)):
                row[tag+"_macro_f1"]=np.mean([rep[c]["f1-score"] for c in cs])
                row[tag+"_macro_recall"]=np.mean([rep[c]["recall"] for c in cs])
        rows.append(row)
    if not rows:
        raise ValueError("No usable run artifacts found.")
    frame=pd.DataFrame(rows)
    for k in METRICS+["weighted_f1","error_rate","total_elapsed_seconds"]:
        if k not in frame:
            frame[k]=np.nan
        frame[k]=pd.to_numeric(frame[k],errors="coerce")
    for gid,g in frame.groupby("group"):
        missing=SEEDS-set(g.seed)
        if missing:
            warnings.append(f"{g.label.iloc[0]} missing target seeds {sorted(missing)}; no fabricated results.")
    return frame,pd.DataFrame(classes),pd.DataFrame(histories),matrices,protocols,warnings


def save(fig, out, name):
    fig.savefig(out/(name+".png"),dpi=300,bbox_inches="tight")
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)


def history_figure(h,out,tag,title,pretrain=False):
    keys=["train.contrastive_loss","train.steps"] if pretrain else [
        "train.loss","val.macro_f1","train.pseudo_label_acceptance","val.accuracy","val.balanced_accuracy","train.steps"]
    fig,axes=plt.subplots(1,2,figsize=(11,4)) if pretrain else plt.subplots(2,3,figsize=(14,7))
    for ax,key in zip(np.ravel(axes),keys):
        if key not in h or not h[key].notna().any():
            ax.set_axis_off();continue
        for seed,g in h.groupby("seed"):
            g=g.sort_values("epoch")
            ax.plot(g.epoch,g[key],label=f"seed {seed}",lw=1.6)
            if key=="val.macro_f1":
                b=g.loc[g[key].idxmax()]
                ax.scatter(b.epoch,b[key],s=35,marker="D")
        ax.set(title=key.replace("_"," "),xlabel="Epoch")
        if key=="train.pseudo_label_acceptance" and not pretrain:
            ax.set_ylim(0,1)
    handles,labels=np.ravel(axes)[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper right",ncol=min(3,len(labels)))
    fig.suptitle(title,x=.02,ha="left",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.93))
    save(fig,out,"training_curves_"+tag)


def confusion_figure(cm,out,tag,title,n):
    support=cm.sum(1)
    norm=np.divide(cm,support[:,None],out=np.zeros_like(cm,dtype=float),where=support[:,None]>0)
    fig,ax=plt.subplots(figsize=(8.5,7))
    im=ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
    ax.grid(False)
    ax.set_xticks(range(9),CLASSES,rotation=45,ha="right")
    ax.set_yticks(range(9),[f"{c} (n={int(s/n)})" for c,s in zip(CLASSES,support)])
    ax.set(xlabel="Predicted class",ylabel="True class",title=f"{title}\n{n} seeds pooled; row-normalized; n per seed")
    for i in range(9):
        for j in range(9):
            if norm[i,j]>=.02:
                ax.text(j,i,f"{norm[i,j]:.0%}",ha="center",va="center",color="white" if norm[i,j]>.55 else "#222")
    fig.colorbar(im,ax=ax,fraction=.045,pad=.04)
    save(fig,out,"confusion_matrix_"+tag)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/("confusion_counts_"+tag+".csv"))
    pd.DataFrame(norm,index=CLASSES,columns=CLASSES).to_csv(out/("confusion_normalized_"+tag+".csv"))


def class_figure(c,out,tag,title):
    agg=c.groupby("class").agg(support=("support","first"),f1=("f1","mean"),recall=("recall","mean"),
                                precision=("precision","mean")).sort_values("f1")
    fig,axes=plt.subplots(1,3,figsize=(15,5.7),sharey=True)
    for ax,key in zip(axes,["f1","recall","precision"]):
        lo=c.groupby("class")[key].min().reindex(agg.index)
        hi=c.groupby("class")[key].max().reindex(agg.index)
        y=np.arange(len(agg))
        ax.barh(y,agg[key],xerr=np.maximum(0,[agg[key]-lo,hi-agg[key]]),capsize=3,color="#2878c8")
        ax.set_xlim(0,1.08);ax.set_title(key.upper() if key=="f1" else key.title())
        for i,v in enumerate(agg[key]):
            ax.text(min(v+.018,1.015),i,f"{v:.2f}",va="center",fontsize=9)
    axes[0].set_yticks(range(len(agg)),[f"{c} (n={s})" for c,s in zip(agg.index,agg.support)])
    fig.suptitle(title+"\nSeed means; whiskers = min–max; n per run",x=.02,ha="left")
    fig.tight_layout(rect=(0,0,1,.91))
    save(fig,out,"per_class_f1_recall_precision_"+tag)


def headline(g,c,out,tag):
    labels=g.groupby("group").label.first()
    gids=list(labels.index)
    if not gids:
        return
    fig,axes=plt.subplots(1,3,figsize=(15,max(3.5,.55*len(gids)+1.8)),sharey=True)
    for ax,key in zip(axes,["macro_f1","balanced_accuracy","rare_macro_f1"]):
        for i,gid in enumerate(gids):
            v=g[g.group==gid][key].dropna().to_numpy()
            if not len(v):continue
            ax.barh(i,v.mean(),xerr=v.std(ddof=1) if len(v)>1 else None,capsize=3,alpha=.68)
            ax.scatter(v,np.full(len(v),i),s=14,color="#222",zorder=3)
        ax.set(xlim=(0,1.03),title=key.replace("_"," "))
    axes[0].set_yticks(range(len(gids)),[labels[x]+f" (n={sum(g.group==x)})" for x in gids])
    fig.suptitle("Test results — seed means ± sample SD; dots are individual runs")
    fig.tight_layout()
    save(fig,out,"headline_"+tag)
    for key in ("f1","recall","precision"):
        a=c[c.group.isin(gids)].groupby(["group","class"])[key].mean().unstack()
        if a.empty:continue
        # Sort rare to common by fixed test support; dataset overview records train frequencies separately.
        order=c.groupby("class").support.first().sort_values().index
        a=a.reindex(columns=order).reindex(gids)
        fig,ax=plt.subplots(figsize=(10,max(3,.55*len(gids)+1.5)))
        im=ax.imshow(a,cmap="Blues",vmin=0,vmax=1,aspect="auto")
        ax.grid(False);ax.set_xticks(range(9),a.columns,rotation=45,ha="right")
        ax.set_yticks(range(len(a)),[labels[x] for x in a.index])
        for i in range(len(a)):
            for j in range(9):
                v=a.iloc[i,j]
                if np.isfinite(v):ax.text(j,i,f"{v:.2f}",ha="center",va="center",color="white" if v>.55 else "#222",fontsize=8)
        fig.colorbar(im,ax=ax);ax.set_title("Per-class "+key+" (seed mean)")
        save(fig,out,"class_heatmap_"+key+"_"+tag)


def mean_curve(g,h,out,tag):
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for gid,sub in h[h.group.isin(g.group)].groupby("group"):
        label=g.loc[g.group==gid,"label"].iloc[0]
        for ax,key in zip(axes,["val.macro_f1","train.loss"]):
            if key not in sub:continue
            a=sub.groupby("epoch")[key].agg(["mean","std"]).dropna(subset=["mean"])
            if a.empty:continue
            ax.plot(a.index,a["mean"],label=label)
            if a["std"].notna().any():
                ax.fill_between(a.index.to_numpy(),(a["mean"]-a["std"]).to_numpy(),(a["mean"]+a["std"]).to_numpy(),alpha=.13)
            ax.set(xlabel="Epoch",title=key.replace("_"," "))
    handles,labels=axes[0].get_legend_handles_labels()
    if handles:fig.legend(handles,labels,loc="lower center",fontsize=8,ncol=2)
    fig.tight_layout(rect=(0,.18,1,1))
    save(fig,out,"learning_comparison_"+tag)


def prior_shift(frame,out):
    all_rows=[]
    for series,g in frame[(frame.unlabeled_source=="controlled") & frame.prior.isin(PRIORS)].groupby("prior_series"):
        if g.prior.nunique()<2 or "matched" not in set(g.prior):continue
        pivot=g.pivot(index="seed",columns="prior",values="macro_f1")
        for prior in PRIORS:
            if prior not in pivot:continue
            pairs=pivot[["matched"]].copy()
            pairs["shifted"]=pivot[prior]
            pairs=pairs.dropna()
            for seed,row in pairs.iterrows():
                all_rows.append({"series":series,"method":g.method.iloc[0],"label_fraction":g.label_fraction.iloc[0],
                                 "seed":seed,"prior":prior,"macro_f1":row.shifted,
                                 "retention":row.shifted/row.matched if row.matched>0 else np.nan,
                                 "duplicate_fraction":g.loc[(g.seed==seed)&(g.prior==prior),"duplicate_fraction"].iloc[0]})
    result=pd.DataFrame(all_rows)
    result.to_csv(out/"prior_shift_paired.csv",index=False)
    if result.empty:return
    # Separate data cohorts/label budgets via the series ID; no matching by name alone.
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for series,g in result.groupby("series"):
        label=f"{g.method.iloc[0]} {100*g.label_fraction.iloc[0]:g}% [{series[:6]}]"
        for ax,key in zip(axes,["macro_f1","retention","duplicate_fraction"]):
            a=g.groupby("prior")[key].agg(["mean","std"]).reindex(PRIORS)
            ax.errorbar(range(3),a["mean"],yerr=a["std"].fillna(0),marker="o",capsize=3,label=label)
            ax.set_xticks(range(3),PRIORS);ax.set_title(key.replace("_"," "))
    axes[1].axhline(1,color="gray",ls="--")
    axes[0].legend(fontsize=8);fig.tight_layout()
    save(fig,out,"prior_shift_sensitivity")


def budget_plot(frame,out):
    g=frame[(frame.method.isin(["supervised","fixmatch"])) & (frame.prior.isin(["matched","n/a"])) &
            (~frame.balanced_sampling) & frame.macro_f1.notna()]
    for cohort,c in g.groupby("cohort"):
        if c.label_fraction.nunique()<2:continue
        fig,ax=plt.subplots(figsize=(7,4.5))
        # Don't join controlled and real U into one curve; avoid mixing distinct hardware/config groups.
        for (method,source,device,series),sub in c.groupby(["method","unlabeled_source","device","budget_series"],dropna=False):
            if sub.groupby("label_fraction").group.nunique().max()>1:continue
            a=sub.groupby("label_fraction").macro_f1.agg(["mean","std"])
            ax.errorbar(a.index*100,a["mean"],yerr=a["std"].fillna(0),marker="o",capsize=3,
                        label=f"{method} / {source} / {device} [{series[:6]}]")
        ax.set(xlabel="Labeled training budget (%)",ylabel="Test macro-F1")
        if ax.lines:ax.legend(fontsize=8)
        save(fig,out,"label_budget_"+cohort)


def dataset_overview(data_dir,out):
    root=Path(data_dir)
    y=np.load(root/"labeled_labels.npy")
    x=np.load(root/"labeled_maps.npy",mmap_mode="r")
    split=dict(np.load(root/"splits.npz"))
    counts=pd.DataFrame({"class":CLASSES,**{k:np.bincount(y[v],minlength=9) for k,v in split.items()}})
    counts.to_csv(out/"dataset_class_counts.csv",index=False)
    fig,axes=plt.subplots(1,9,figsize=(14,2.2))
    rng=np.random.default_rng(42)
    for i,ax in enumerate(axes):
        ids=split["train"][y[split["train"]]==i]
        if len(ids):ax.imshow(x[rng.choice(ids)],cmap=ListedColormap(["#182435","#9ecae1","#d94841"]),vmin=0,vmax=2,interpolation="nearest")
        ax.set_title(CLASSES[i],fontsize=9);ax.axis("off")
    fig.suptitle("Representative training wafer maps (fixed random selection)")
    save(fig,out,"dataset_samples")
    fig,ax=plt.subplots(figsize=(9,4.5))
    ax.bar(CLASSES,counts["train"]);ax.set(yscale="log",ylabel="Training wafers (log scale)",title="Training class imbalance")
    ax.tick_params(axis="x",rotation=35)
    save(fig,out,"dataset_imbalance")
    fig,ax=plt.subplots(figsize=(10,3));ax.axis("off")
    text=f"Labeled WM-811K: {len(y):,}\nTrain: {len(split['train']):,} | Validation: {len(split['val']):,} | Test: {len(split['test']):,}\n\n10% budget: labeled subset of train; SSL can use real U or controlled matched U\n100% budget: all labeled train; record the actual SSL unlabeled pool\nValidation selects checkpoint; test evaluated once per run."
    ax.text(.03,.5,text,va="center",fontsize=13,transform=ax.transAxes)
    save(fig,out,"dataset_protocol")


def paired_comparisons(f,out):
    rows=[]
    for comparison,g in f[f.macro_f1.notna()].groupby("comparison"):
        baselines=g[(g.method=="supervised") & (~g.balanced_sampling)]
        for bg,b in baselines.groupby("group"):
            for gid,s in g[g.group!=bg].groupby("group"):
                pair=b.merge(s,on="seed",suffixes=("_baseline","_method"))
                if pair.empty:continue
                for metric in ("macro_f1","balanced_accuracy","rare_macro_f1","rare_macro_recall"):
                    d=(pair[metric+"_method"]-pair[metric+"_baseline"]).dropna()
                    if d.empty:continue
                    n=len(d);sd=d.std(ddof=1)
                    # Paired Student t CI; n=3 is very small and assumptions are strong.
                    from scipy.stats import t
                    half=t.ppf(.975,n-1)*sd/np.sqrt(n) if n>1 else np.nan
                    rows.append({"comparison":comparison,"baseline":bg,"method":gid,"metric":metric,
                                 "n_pairs":n,"mean_delta":d.mean(),"sd_delta":sd,"ci95_low":d.mean()-half,
                                 "ci95_high":d.mean()+half,"seeds":",".join(map(str,pair.seed)),
                                 "fingerprinted":bool(b.fingerprinted.all() and s.fingerprinted.all())})
    pd.DataFrame(rows).to_csv(out/"paired_differences.csv",index=False)


def pseudo_figures(h,out):
    records=[]
    for _,row in h.iterrows():
        for cls in CLASSES:
            vals=[row.get(f"pseudo.{key}.{cls}",np.nan) for key in ("seen","accepted","correct")]
            if not all(pd.notna(v) for v in vals):continue
            seen,accepted,correct=vals
            records.append(dict(group=row.group,seed=row.seed,epoch=row.epoch,**{"class":cls},
                                seen=seen,accepted=accepted,correct=correct,
                                acceptance=accepted/seen if seen else np.nan,
                                accepted_accuracy=correct/accepted if accepted else np.nan))
    if not records:return
    f=pd.DataFrame(records)
    f.to_csv(out/"pseudo_label_diagnostics.csv",index=False)
    for gid,g in f.groupby("group"):
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for cls,c in g.groupby("class"):
            for ax,key in zip(axes,("acceptance","accepted_accuracy")):
                a=c.groupby("epoch")[key].mean()
                ax.plot(a.index,a,label=cls)
                ax.set(xlabel="Epoch",ylim=(0,1.02),title=key.replace("_"," "))
        axes[1].legend(fontsize=7,ncol=2)
        fig.suptitle("Controlled U diagnostics by true class; seed mean; missing denominators omitted")
        fig.tight_layout()
        save(fig,out,"pseudo_label_diagnostics_"+gid)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",default=["runs"],help="Run folders or ZIP archives; avoid overlapping inputs.")
    p.add_argument("--output",type=Path,default=Path("reports/final"))
    p.add_argument("--data-dir",help="Optional prepared data for dataset overview.")
    a=p.parse_args(argv)
    f,c,h,matrices,protocols,warnings=collect(a.runs)
    out=a.output
    if out.exists() and any(out.iterdir()):raise FileExistsError(f"Choose a new report output: {out}")
    out.mkdir(parents=True,exist_ok=True)
    f.to_csv(out/"runs.csv",index=False)
    h.to_csv(out/"history.csv",index=False)
    c.to_csv(out/"per_class_runs.csv",index=False)
    (out/"protocols.json").write_text(json.dumps(protocols,indent=2),encoding="utf8")
    if not c.empty:
        c.groupby(["group","label","class"]).agg(support=("support","first"),n=("seed","nunique"),
            **{k+"_"+s:(k,s) for k in ("f1","recall","precision") for s in ("mean","std","min","max")}).reset_index().to_csv(out/"per_class_summary.csv",index=False)
    summary_metrics=METRICS+["weighted_f1","error_rate","total_elapsed_seconds"]
    summary=f.groupby(["group","label"]).agg(n=("seed","nunique"),
        **{k+"_"+s:(k,s) for k in summary_metrics for s in ("mean","std")}).reset_index()
    summary.to_csv(out/"summary.csv",index=False)
    for gid,g in f.groupby("group"):
        title=g.label.iloc[0]
        pretrain=g.method.iloc[0]=="simclr-pretrain"
        hs=h[h.group==gid]
        if not pretrain and g.unlabeled_source.iloc[0]=="none":hs=hs.drop(columns=["train.pseudo_label_acceptance"],errors="ignore")
        history_figure(hs,out,gid,title,pretrain)
        if gid in matrices:
            confusion_figure(np.sum(matrices[gid],axis=0),out,gid,title,len(matrices[gid]))
            class_figure(c[c.group==gid],out,gid,title)
    valid=f[f.macro_f1.notna()]
    for comparison,g in valid.groupby("comparison"):
        headline(g,c,out,comparison)
        mean_curve(g,h,out,comparison)
    prior_shift(valid,out)
    pseudo_figures(h,out)
    budget_plot(valid,out)
    paired_comparisons(valid,out)
    cost=valid.dropna(subset=["total_elapsed_seconds"])
    if not cost.empty:
        fig,ax=plt.subplots(figsize=(9,5))
        for gid,g in cost.groupby("group"):
            ax.scatter(g.total_elapsed_seconds/60,g.macro_f1,label=g.label.iloc[0])
        ax.set(xlabel="Total elapsed minutes (includes SimCLR pretraining where known)",ylabel="Test macro-F1")
        ax.legend(fontsize=7);save(fig,out,"compute_vs_accuracy")
    if a.data_dir:dataset_overview(a.data_dir,out)
    warnings.extend(["Rare macro metrics use fixed Near-full, Donut, Random; defect macro excludes none.",
        "SD is sample SD, undefined for one seed. Pooled confusion counts are repeated predictions on the same test wafers, not independent wafers.",
        "Compare timing only within comparable hardware/configs; legacy missing timing is not zero.",
        "Prior shift can be confounded by duplicate sampling. Compare paired seeds and inspect duplicate_fraction.",
        "Legacy comparisons are exploratory; identical split sizes alone do not prove identical test sample IDs."])
    (out/"README.txt").write_text("\n".join(warnings)+"\n",encoding="utf8")
    print(f"Wrote {len(f)} runs across {f.group.nunique()} protocol groups to {out}")


if __name__=="__main__":
    main()
