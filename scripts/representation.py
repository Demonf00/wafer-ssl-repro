"""Compare CNN encoder features using identical held-out wafer IDs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, balanced_accuracy_score, confusion_matrix
from torch.utils.data import DataLoader

from wafer_ssl.constants import CLASSES
from wafer_ssl.data import load_prepared, labeled_budget, WaferDataset
from wafer_ssl.models import encoder


def select(ids,y,cap,seed):
    rng=np.random.default_rng(seed)
    return np.concatenate([rng.choice(ids[y[ids]==i],min(cap,int((y[ids]==i).sum())),replace=False)
                           for i in range(len(CLASSES))])


def features(model,arrays,ids,device,batch):
    ds=WaferDataset(arrays["x_l"],ids,arrays["y_l"],"eval")
    with torch.inference_mode():
        return np.concatenate([model(x.to(device)).cpu().numpy() for x,_ in DataLoader(ds,batch_size=batch)])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--supervised",type=Path,required=True,help="Supervised best.pt")
    p.add_argument("--simclr",type=Path,required=True,help="SimCLR pretraining best.pt, before fine-tuning")
    p.add_argument("--data-dir",default="data/processed")
    p.add_argument("--output",type=Path,default=Path("reports/representation"))
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--cap-per-class",type=int,default=200)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--probe",action="store_true",help="Fit a logistic linear head on the same labeled train subset; report test metrics")
    p.add_argument("--cpu",action="store_true")
    a=p.parse_args(argv)
    arrays=load_prepared(a.data_dir); y=arrays["y_l"]; splits=arrays["splits"]
    if a.cap_per_class<1: p.error("cap must be positive")
    ids=select(splits["test"],y,a.cap_per_class,a.seed)
    if len(ids)<4:raise ValueError("Need at least four test wafers")
    device=torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    if a.output.exists() and any(a.output.iterdir()):raise FileExistsError(a.output)
    a.output.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    metadata={"test_ids":ids.tolist(),"seed":a.seed,"cap_per_class":a.cap_per_class,"device":str(device),
              "note":"Independent t-SNE projections; axes and apparent cluster separation are not quantitative comparisons."}
    supervised_protocol=json.loads((a.supervised.parent/"protocol.json").read_text(encoding="utf8"))
    labeled_ids,_=labeled_budget(splits["train"],y,supervised_protocol["label_fraction"],supervised_protocol["data_seed"])
    metrics={}
    for ax,(name,path,expected_method) in zip(axes,[("Supervised",a.supervised,"supervised"),("SimCLR pretrained",a.simclr,"simclr-pretrain")]):
        protocol=json.loads((path.parent/"protocol.json").read_text(encoding="utf8"))
        if protocol.get("split_hashes"):
            for key in ("train","val","test"):
                digest=hashlib.sha256(np.asarray(splits[key],dtype="<i8").tobytes()).hexdigest()
                if protocol["split_hashes"][key]!=digest:raise ValueError(f"Split mismatch: {path}")
            if protocol.get("label_hash")!=hashlib.sha256(np.asarray(y,dtype="<i8").tobytes()).hexdigest():
                raise ValueError(f"Label mismatch: {path}")
        else:print(f"WARNING: legacy checkpoint split identity not verifiable: {path}")
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if ck.get("method")!=expected_method:raise ValueError(f"Expected {expected_method}: {path}")
        model=encoder(ck["backbone_name"])
        model.load_state_dict(ck["backbone"],strict=True);model.to(device).eval()
        z=features(model,arrays,ids,device,a.batch_size)
        q=PCA(n_components=min(50,len(z)-1,z.shape[1]),random_state=a.seed).fit_transform(z)
        coords=TSNE(n_components=2,perplexity=min(30,(len(z)-1)/3),init="pca",
                    learning_rate="auto",random_state=a.seed).fit_transform(q)
        for i,c in enumerate(CLASSES):
            mask=y[ids]==i
            ax.scatter(coords[mask,0],coords[mask,1],s=9,alpha=.65,label=c)
        ax.set_title(name);ax.set_xticks([]);ax.set_yticks([])
        np.savez_compressed(a.output/(expected_method+"_features.npz"),ids=ids,labels=y[ids],features=z,tsne=coords)
        metadata[name]={"checkpoint":str(path),"checkpoint_epoch":ck.get("epoch"),"backbone":ck["backbone_name"]}
        if a.probe:
            xtrain=features(model,arrays,labeled_ids,device,a.batch_size)
            xtest=features(model,arrays,splits["test"],device,a.batch_size)
            clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=a.seed))
            clf.fit(xtrain,y[labeled_ids]);pred=clf.predict(xtest)
            truth=y[splits["test"]]
            metrics[name]={"report":classification_report(truth,pred,labels=list(range(9)),target_names=list(CLASSES),output_dict=True,zero_division=0),
                           "balanced_accuracy":balanced_accuracy_score(truth,pred),"confusion_matrix":confusion_matrix(truth,pred,labels=list(range(9))).tolist(),
                           "train_size":len(labeled_ids)}
    axes[1].legend(loc="best",fontsize=7,ncol=2)
    fig.suptitle("Class-capped held-out test wafers — same sample IDs, separate t-SNE projections")
    fig.tight_layout()
    for ext in ("png","pdf"):fig.savefig(a.output/("representation_tsne."+ext),dpi=300,bbox_inches="tight")
    plt.close(fig)
    (a.output/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    if metrics:(a.output/"linear_probe_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf8")


if __name__=="__main__":main()
