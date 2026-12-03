"""Report pipeline regression tests; synthetic data only, no network/weights."""
import importlib.util
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import classification_report, confusion_matrix

ROOT=Path(__file__).resolve().parents[1]

def script(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

report=script("report_figures")
runner=script("run_report_experiments")

def fixture_runs(root):
    y=np.repeat(np.arange(9),[40,5,5,5,5,5,5,5,5])
    for seed in [42,123,456]:
        path=root/f"dualhead-seed{seed}"
        path.mkdir(parents=True)
        pred=y.copy()
        pred[-(seed%4+1):]=0
        rep=classification_report(y,pred,labels=list(range(9)),target_names=report.CLASSES,output_dict=True,zero_division=0)
        p=dict(seed=seed,data_seed=42,label_fraction=.1,labeled_train_size=90,train_split_size=900,
               validation_size=len(y),test_size=len(y),method="dualhead",backbone="resnet10",
               unlabeled_source="controlled",split_mode="stratified",preparation_seed=42,prepared_image_size=64,
               controlled_prior=dict(mode="matched",n_selected=64,unique_samples=64,duplicate_fraction=0),
               classes=report.CLASSES,device="cpu")
        h=[dict(epoch=1,train=dict(loss=1.,steps=200,pseudo_label_acceptance=.5),
                val=dict(macro_f1=.6,accuracy=.8,balanced_accuracy=.6))]
        m=dict(report=rep,macro_f1=rep["macro avg"]["f1-score"],accuracy=rep["accuracy"],
               balanced_accuracy=rep["macro avg"]["recall"],confusion_matrix=confusion_matrix(y,pred,labels=list(range(9))).tolist())
        for name,value in [("protocol",p),("history",h),("test_metrics",m)]:
            (path/(name+".json")).write_text(json.dumps(value),encoding="utf8")

def test_full_plan_uses_real_unlabeled_and_three_seeds():
    rows=runner.plan("full")
    assert len(rows)==6
    assert runner.SEEDS==[42,123,456]
    for row in rows:
        if row["method"] in ("fixmatch","dualhead"):
            assert row["source"]=="real" and row["fraction"]==1.
    assert sum(r["method"]=="simclr-pretrain" for r in runner.plan("all"))==1

def test_zip_and_directory_report(tmp_path):
    root=tmp_path/"runs";fixture_runs(root)
    z=tmp_path/"bundle.zip"
    with zipfile.ZipFile(z,"w") as f:
        for p in root.rglob("*.json"):f.write(p,p.relative_to(tmp_path))
    frame,classes,hist,matrices,_,warnings=report.collect([z])
    assert len(frame)==3 and frame.group.nunique()==1
    assert len(classes)==27 and len(hist)==3
    assert len(next(iter(matrices.values())))==3
    assert frame.rare_macro_f1.notna().all()
    assert frame.elapsed_seconds.isna().all()
    with pytest.raises(ValueError,match="Duplicate seed"):
        report.collect([z,root])
    out=tmp_path/"figures"
    report.main(["--runs",str(z),"--output",str(out)])
    summary=pd.read_csv(out/"summary.csv")
    assert summary.n.iloc[0]==3
    assert np.isclose(summary.macro_f1_mean.iloc[0],frame.macro_f1.mean())
    assert np.isclose(summary.macro_f1_std.iloc[0],frame.macro_f1.std(ddof=1))
    for pattern in ["training_curves_*.png","confusion_matrix_*.pdf","per_class_f1_recall_precision_*.png","headline_*.png"]:
        assert list(out.glob(pattern)),pattern

def test_single_seed_std_is_missing(tmp_path):
    root=tmp_path/"runs";fixture_runs(root)
    frame,*_=report.collect([root/"dualhead-seed42"])
    assert len(frame)==1 and np.isnan(frame.macro_f1.std(ddof=1))

def test_prior_series_excludes_only_prior_and_u_identity():
    base=dict(method="fixmatch",label_fraction=.1,data_seed=42,seed=42,
              controlled_prior={"mode":"matched","n_selected":4096},
              run_config={"seed":42,"prior_mode":"matched","epochs":30},
              unlabeled_ids_hash="first")
    shifted={**base,"controlled_prior":{"mode":"uniform","n_selected":4096},
             "run_config":{**base["run_config"],"prior_mode":"uniform"},"unlabeled_ids_hash":"second"}
    a,b=report.protocol_keys(base),report.protocol_keys(shifted)
    assert a[0]!=b[0] and a[3]==b[3]
