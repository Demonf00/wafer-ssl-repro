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


def test_team_report_refresh_mixed_archives(tmp_path, monkeypatch):
    import io
    import sys
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import generate_team_report as team
    root=tmp_path/"runs"
    fixture_runs(root)
    for p in root.rglob("history.json"):
        h=json.loads(p.read_text())
        p.write_text(json.dumps([dict(h[0],epoch=i) for i in range(1,31)]))
    for p in root.rglob("protocol.json"):
        proto=json.loads(p.read_text())
        proto["method"]="supervised"
        proto["backbone"]="resnet18"
        proto["unlabeled_source"]="none"
        proto.pop("controlled_prior")
        p.write_text(json.dumps(proto))
    team_dir=tmp_path/"team_results"
    team_dir.mkdir()
    exported=tmp_path/"exported"
    report.main(["--runs",str(root),"--output",str(exported)])
    with zipfile.ZipFile(team_dir/"model_A.zip","w") as z:
        for p in exported.rglob("*"):
            if p.suffix in (".csv",".json"):z.write(p,p.relative_to(exported))
    c=tmp_path/"c"
    fixture_runs(c)
    for p in c.rglob("history.json"):
        h=json.loads(p.read_text())
        p.write_text(json.dumps([dict(h[0],epoch=i) for i in range(1,31)]))
    def put_zip(name,seeds):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w") as inner:
            for seed in seeds:
                for p in (c/f"dualhead-seed{seed}").glob("*.json"):
                    inner.write(p,p.relative_to(c))
        with zipfile.ZipFile(team_dir/name,"w") as z:z.writestr("nested/results.zip",buf.getvalue())
    put_zip("C_first.zip",[42])
    output=tmp_path/"report"
    args=["--team-results",str(team_dir),"--output",str(output),
          "--data-dir",str(tmp_path/"missing_data"),"--skip-representation"]
    first=team.main(args)
    inv=pd.read_csv(first/"experiment_inventory.csv")
    assert inv[(inv.model=="A")&(inv.condition=="10%")].status.iloc[0]=="Complete"
    assert inv[(inv.model=="C")&(inv.condition=="10% matched")].status.iloc[0]=="Partial"
    assert inv[(inv.model=="C")&(inv.condition=="10% matched")].missing_seeds.iloc[0]=="123,456"
    assert (output/"Team_Report.pdf").read_bytes()[:4]==b"%PDF"
    put_zip("C_remaining.zip",[123,456])
    put_zip("C_duplicate.zip",[42])
    second=team.main(args)
    inv=pd.read_csv(second/"experiment_inventory.csv")
    c_row=inv[(inv.model=="C")&(inv.condition=="10% matched")].iloc[0]
    assert c_row.status=="Complete" and c_row.n==3
    assert first.is_dir() and second!=first
    assert (output/"latest.txt").read_text().strip()==str(second.relative_to(output))
    assert (second/"fig5_ssl_comparison.png").is_file()
    assert (output/"models/model_C/Model_C_Report.pdf").is_file()
    assert not inv.condition.str.contains("uniform|reversed").any()
    assert (output/"archive_audit.csv").is_file()
    assert "Duplicate input ignored" in (second/"warnings.txt").read_text()


def test_fixmatch_drive_export_windows_paths_and_plot_only(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import generate_team_report as team
    import io
    import matplotlib.pyplot as plt
    root=tmp_path/"source"
    fixture_runs(root)
    for p in root.rglob("protocol.json"):
        proto=json.loads(p.read_text())
        proto["method"]="fixmatch"
        proto["backbone"]="resnet18"
        p.write_text(json.dumps(proto))
    for p in root.rglob("history.json"):
        h=json.loads(p.read_text())
        p.write_text(json.dumps([dict(h[0],epoch=i) for i in range(1,31)]))
    folder=tmp_path/"team_results";folder.mkdir()
    png=io.BytesIO()
    fig,ax=plt.subplots()
    ax.plot([0,1],[1,0]);fig.savefig(png,format="png");plt.close(fig)
    with zipfile.ZipFile(folder/"fixmatch_matched-20261208T021928Z-1-001.zip","w") as z:
        z.writestr("fixmatch_matched/confusion_matrix.png",png.getvalue())
    audit=team.load(folder)
    s,_,_,_=team.summarize(audit)
    b=s[(s.model=="B")&(s.budget=="10%")].iloc[0]
    assert b.status=="Plots only" and b.n==0 and pd.isna(b.macro_f1_mean)
    assert audit["archive_audit"][0]["status"]=="Plots only"
    with zipfile.ZipFile(folder/"fixmatch_matched_raw.zip","w") as z:
        for p in root.rglob("*.json"):
            name="fixmatch_matched/fixmatch-10pct/"+p.relative_to(root).as_posix()
            z.write(p,name.replace("/","\\"))
        z.writestr("fixmatch_matched/fixmatch-10pct/bad/protocol.json","invalid json")
    audit=team.load(folder)
    s,details,_,_=team.summarize(audit)
    b=s[(s.model=="B")&(s.condition=="10% matched")].iloc[0]
    assert b.status=="Complete" and b.n==3
    assert len(audit["raw"])==3 and len(audit["supplied"])==1
    assert any("invalid JSON" in e for e in audit["errors"])
    assert any(k[:2]==("B","10% matched") for k in details)
    assert len(team.CONDITIONS)==9


def test_team_report_routes_legacy_matched_and_preserves_real_u(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import generate_team_report as team
    base=dict(method="fixmatch",label_fraction=.10000000000000002,
              unlabeled_source=" Controlled ",controlled_prior={"mode":"Matched"})
    assert team.condition(base)=="10% matched"
    assert team.condition(dict(base,controlled_prior={"prior_mode":"matched"}))=="10% matched"
    assert team.condition(dict(base,controlled_prior={}),"fixmatch_matched/seed42")=="10% matched (declared)"
    assert team.condition(dict(base,unlabeled_source="real"),"fixmatch_matched/seed42")=="10% real U"
    assert team.condition(dict(base,controlled_prior={"mode":"uniform"}),"fixmatch_matched/seed42")=="10% uniform"
    root=tmp_path/"source";fixture_runs(root)
    for p in root.rglob("protocol.json"):
        proto=json.loads(p.read_text())
        proto.update(method="fixmatch",backbone="resnet18",unlabeled_source="real")
        proto.pop("controlled_prior")
        p.write_text(json.dumps(proto))
    for p in root.rglob("history.json"):
        h=json.loads(p.read_text())
        p.write_text(json.dumps([dict(h[0],epoch=i) for i in range(1,31)]))
    folder=tmp_path/"team_results";folder.mkdir()
    with zipfile.ZipFile(folder/"fixmatch_matched.zip","w") as z:
        for p in root.rglob("*.json"):z.write(p,"fixmatch_matched/fixmatch-10pct/"+p.relative_to(root).as_posix())
    audit=team.load(folder)
    s,details,runs,warnings=team.summarize(audit)
    assert len(audit["raw"])==3
    assert s[(s.model=="B")&(s.condition=="10% real U")].iloc[0].status=="Complete"
    assert len(s[(s.model=="B")&(s.budget=="10%")])==1
    assert len(runs)==3 and any(k[:2]==("B","10% real U") for k in details)
    inv=team.missing_inventory(s)
    brow=inv[(inv.model=="B")&(inv.budget=="10%")].iloc[0]
    assert brow.status=="Complete" and brow.u_protocol=="Real U" and brow.missing_seeds==""
    assert not team.report_condition("B","10% reversed")
    assert team.coverage_counts(s)==(1,3)
    assert len(inv)==9
    assert not (inv.status=="Review protocol").any()


def test_final_scope_keeps_r10_control_out_of_primary_baseline(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import generate_team_report as team
    assert not team.report_condition("E","10%")
    assert len(team.CONDITIONS)==9
    source=tmp_path/"runs"
    fixture_runs(source)
    for p in source.rglob("protocol.json"):
        obj=json.loads(p.read_text())
        obj.update(method="supervised",backbone="resnet10",unlabeled_source="none",label_fraction=1.)
        obj.pop("controlled_prior",None)
        p.write_text(json.dumps(obj))
    for p in source.rglob("history.json"):
        h=json.loads(p.read_text())
        p.write_text(json.dumps([dict(h[0],epoch=i) for i in range(1,31)]))
    folder=tmp_path/"team_results"
    folder.mkdir()
    with zipfile.ZipFile(folder/"r10.zip","w") as z:
        for p in source.rglob("*.json"):z.write(p,p.relative_to(source).as_posix())
    scan=team.load(folder)
    assert len(scan["raw"])==3
    summary,details,runs,warnings=team.summarize(scan)
    assert summary[(summary.model=="A")&(summary.budget=="100%")].iloc[0].status=="Missing"
    assert not any(k[0]=="A" for k in details)
    assert any("Supplemental ResNet-10" in w for w in warnings)
