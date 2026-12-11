"""Supplemental same-backbone comparison; never pool it with Model A."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEEDS = {42, 123, 456}
METRICS = ["macro_f1", "balanced_accuracy", "accuracy", "rare_macro_f1"]
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]

def analysis(scan, details, folder, archived, out, loader):
    """Use complete, separate three-seed cohorts. Return (figure, note)."""
    extra = loader(Path(folder) / "supplemental", archived)
    groups = {}
    for item in scan["raw"] + extra["raw"]:
        r = item["row"]
        if not (r["model"] == "A" and r["condition"] == "100%" and r.get("backbone") == "resnet10"):
            continue
        g = groups.setdefault(r["variant"], {})
        seed = int(r["seed"])
        if seed in g:
            prev = g[seed]["row"]
            if any(not np.isclose(float(prev[m]), float(r[m])) for m in METRICS):
                return None, "Conflicting duplicate ResNet-10 control seed; resolve before comparing."
        else:
            g[seed] = item
    controls = [(v, g) for v, g in groups.items() if set(g) == SEEDS]
    dual = [(v, g) for (a,c,v),g in details.items()
            if a == "C" and c == "100%" and {int(r["seed"]) for r in g["rows"]} == SEEDS
            and all(r.get("backbone") == "resnet10" and r.get("unlabeled_source") == "real" for r in g["rows"])]
    if len(controls) != 1 or len(dual) != 1:
        return None, f"Supplemental control: need one unambiguous complete ResNet-10 supervised and Dual-Head real-U cohort; found {len(controls)} and {len(dual)}."
    av, a = controls[0]
    cv, c = dual[0]
    arows = [a[s]["row"] for s in sorted(a)]
    crows = sorted(c["rows"], key=lambda r: int(r["seed"]))
    cohorts = [("Supervised ResNet-10", av, arows, [q for x in a.values() for q in x["per"]]),
               ("Dual-Head ResNet-10", cv, crows, c["per"])]
    # Same seed, intended split seed, device and schedule do not prove identical wafer IDs.
    keys = ("data_seed", "test_size", "epochs", "steps", "device", "labeled_samples_seen")
    matched = all(all(x.get(k) is not None and x.get(k) == y.get(k) for k in keys)
                  for x,y in zip(arows,crows))
    rows, per, summaries = [], [], []
    for name, variant, rs, ps in cohorts:
        rows.extend(dict(model=name, variant=variant, seed=r["seed"],
                         **{k:r.get(k) for k in keys+tuple(METRICS)}) for r in rs)
        per.extend(dict(control_model=name, variant=variant, **q) for q in ps)
        summary = dict(model=name, variant=variant, n=len(rs))
        for metric in METRICS:
            values = np.asarray([r[metric] for r in rs], dtype=float)
            summary[metric+"_mean"] = values.mean()
            summary[metric+"_std"] = values.std(ddof=1)
        summaries.append(summary)
    pd.DataFrame(rows).to_csv(out/"resnet10_control_per_seed.csv", index=False)
    pd.DataFrame(summaries).to_csv(out/"resnet10_control_summary.csv", index=False)
    p = pd.DataFrame(per)
    p.to_csv(out/"resnet10_control_per_class.csv", index=False)
    pd.DataFrame([dict(seed=x["seed"], **{m+"_delta": y[m]-x[m] for m in METRICS})
                  for x,y in zip(arows,crows)]).to_csv(out/"resnet10_control_paired_deltas.csv",index=False)
    fig, axes = plt.subplots(1,2,figsize=(12,4.1))
    colors = ["#355b8c","#b86b22"]
    metrics = ["Macro-F1","Balanced accuracy","Accuracy","Rare-class F1"]
    y = np.arange(len(metrics))
    for i,(name,variant,rs,ps) in enumerate(cohorts):
        vals = np.array([[r[m] for m in METRICS] for r in rs])*100
        yy = y+(i-.5)*.28
        axes[0].barh(yy, vals.mean(0),height=.25,xerr=vals.std(0,ddof=1),capsize=3,color=colors[i],label=name)
        axes[0].scatter(vals.ravel(),np.tile(yy,len(rs)),s=10,c="black",zorder=3)
        group = p[p.control_model==name].groupby("class").f1.agg(["mean","std"]).reindex(CLASSES)
        xx = np.arange(len(CLASSES))+(i-.5)*.32
        axes[1].bar(xx,group["mean"]*100,width=.3,yerr=group["std"]*100,capsize=2,color=colors[i])
    axes[0].set_yticks(y,metrics); axes[0].invert_yaxis();axes[0].set_xlim(0,105);axes[0].set_xlabel("Percent")
    axes[0].legend(fontsize=8,loc="lower right")
    axes[1].set_xticks(range(len(CLASSES)),CLASSES,rotation=35,ha="right")
    axes[1].set_ylabel("Per-class F1 (%)");axes[1].set_ylim(0,110)
    note = ("Recorded seed, split seed, test size, CPU device and step budget agree. " if matched else "Some recorded run metadata differ or are missing. ")
    note += "Legacy artifacts lack split fingerprints; descriptive comparison, not a causal isolation of the dual heads."
    fig.suptitle("Supplemental ResNet-10 comparison | 100% labels | three training seeds", fontsize=12)
    fig.text(.5,.01,"Mean ± sample SD; dots = seeds. "+("Recorded schedules agree; split identity unverified." if matched else "Check protocol differences."),ha="center",fontsize=8)
    fig.tight_layout(rect=[0,.055,1,.93])
    (out/"resnet10_control_note.txt").write_text(note+"\n",encoding="utf8")
    return fig, note
