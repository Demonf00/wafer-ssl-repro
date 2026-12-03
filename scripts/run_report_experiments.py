"""Run the report experiment plan without notebooks. Dry-run by default."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 123, 456]


def plan(profile):
    rows = []
    def add(name, method, fraction=.1, source="controlled", prior="matched",
            backbone="resnet18", size=4096, **extra):
        if name not in {r["name"] for r in rows}:
            rows.append(dict(name=name, method=method, fraction=fraction, source=source,
                             prior=prior, backbone=backbone, size=size, **extra))
    def pretrain():
        add("simclr_pretrain", "simclr-pretrain", source="real", size=50000)
    def baseline(fraction, full=False):
        tag = f"{int(fraction*100)}pct"
        source = "real" if full else "controlled"
        add("supervised_"+tag, "supervised", fraction)
        add("fixmatch_"+tag, "fixmatch", fraction, source)
        add("dualhead_"+tag, "dualhead", fraction, source, backbone="resnet10")
        pretrain()
        add("simclr_"+tag, "simclr-finetune", fraction, init="simclr_pretrain")
        add("dinov2_"+tag, "dinov2", fraction, backbone="dinov2_vits14")
    if profile in ("core","all"):
        baseline(.1)
    if profile in ("full","all"):
        baseline(1., True)
    if profile in ("shift","all"):
        for method, backbone in [("fixmatch","resnet18"),("dualhead","resnet10")]:
            add(method+"_10pct", method, backbone=backbone)
            for prior in ("uniform","reversed"):
                add(method+"_"+prior+"_10pct", method, prior=prior, backbone=backbone)
    if profile in ("scarcity","all"):
        for fraction in (.01,.05,.1,.25):
            tag = f"{int(fraction*100)}pct"
            add("supervised_"+tag, "supervised", fraction)
            add("fixmatch_"+tag, "fixmatch", fraction)
    if profile in ("resampling","all"):
        add("supervised_10pct", "supervised")
        add("supervised_balanced_10pct", "supervised", balanced=True)
    return rows


def command(row, seed, a):
    out = a.output_root / (row["name"]+f"-seed{seed}")
    steps = 0 if a.full_pass and row["fraction"] == 1. else a.steps
    batch = a.vit_batch_size if row["method"] == "dinov2" else a.batch_size
    cmd = [sys.executable, str(ROOT/"scripts/train.py"), "--method", row["method"],
           "--data-dir", str(a.data_dir), "--output", str(out),
           "--backbone", row["backbone"], "--label-fraction", str(row["fraction"]),
           "--unlabeled-source", row["source"], "--prior-mode", row["prior"],
           "--u-size", str(a.simclr_u_size if row["method"] == "simclr-pretrain" else a.u_size),
           "--epochs", str(a.epochs), "--steps-per-epoch", str(steps),
           "--batch-size", str(batch), "--unlabeled-batch-size", str(a.u_batch_size),
           "--workers", str(a.workers), "--seed", str(seed), "--data-seed", str(a.data_seed)]
    if row.get("init"):
        cmd += ["--init-backbone", str(a.output_root/(row["init"]+f"-seed{seed}")/"best.pt")]
    if row.get("balanced"):
        cmd += ["--balanced-sampling"]
    if row["method"] in ("fixmatch","dualhead") and row["source"] == "controlled":
        cmd += ["--pseudo-diagnostics"]
    if a.cpu:
        cmd += ["--cpu"]
    else:
        cmd += ["--amp"]
    return cmd, out


def completed(out, cmd, epochs, method):
    if not out.exists() or not any(out.iterdir()):
        return False
    if not (out/"best.pt").exists() or not (out/"protocol.json").exists():
        raise RuntimeError(f"Incomplete run: {out}; move it aside before retrying.")
    p = json.loads((out/"protocol.json").read_text(encoding="utf8"))
    h = json.loads((out/"history.json").read_text(encoding="utf8"))
    record = out/"command.json"
    if (not p.get("completed") or len(h) != epochs or
        (method != "simclr-pretrain" and not (out/"test_metrics.json").exists()) or
        not record.exists() or json.loads(record.read_text(encoding="utf8")) != cmd[2:]):
        raise RuntimeError(f"Existing incomplete or different run: {out}; use another output root.")
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=["core","full","shift","scarcity","resampling","all"], default="core")
    p.add_argument("--data-dir", type=Path, default=ROOT/"data/processed")
    p.add_argument("--output-root", type=Path, default=ROOT/"runs/report")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--data-seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--full-pass", action="store_true", help="All labeled batches per epoch at 100% (much more compute).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--vit-batch-size", type=int, default=16)
    p.add_argument("--u-batch-size", type=int, default=64)
    p.add_argument("--u-size", type=int, default=4096)
    p.add_argument("--simclr-u-size", type=int, default=50000)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--only", nargs="+", help="Select experiment names; pretraining is automatically included if needed.")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    a.data_dir, a.output_root = a.data_dir.resolve(), a.output_root.resolve()
    if a.epochs < 1 or a.steps < 0 or min(a.batch_size,a.vit_batch_size,a.u_batch_size) < 2 or a.u_size < a.u_batch_size or a.simclr_u_size < a.u_batch_size:
        p.error("Invalid epoch, step, batch or pool size.")
    if len(set(a.seeds)) != len(a.seeds):
        p.error("Duplicate seeds.")
    rows = plan(a.profile)
    if a.only:
        wanted = set(a.only)
        if wanted - {r["name"] for r in rows}:
            p.error("Unknown experiment: "+str(wanted-{r["name"] for r in rows}))
        wanted.update(r["init"] for r in rows if r["name"] in wanted and r.get("init"))
        rows = [r for r in rows if r["name"] in wanted]
    print(f"{len(rows)*len(a.seeds)} training stages; {'EXECUTE' if a.execute else 'DRY RUN'}", flush=True)
    for row in rows:
        for seed in a.seeds:
            cmd,out = command(row,seed,a)
            print(subprocess.list2cmdline(cmd),flush=True)
            if not a.execute:
                continue
            if completed(out,cmd,a.epochs,row["method"]):
                print("SKIP verified completed:",out,flush=True)
                continue
            subprocess.run(cmd,cwd=ROOT,check=True)
            (out/"command.json").write_text(json.dumps(cmd[2:],indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
