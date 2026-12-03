"""Preview or run reproducible CS7643 experiment matrices.

By default this script only prints commands. Add --execute to train.
Every experiment/seed writes a unique output directory and refuses to overwrite
a completed run. SimCLR fine-tuning needs --pretrained-backbone or a matching
matrix pretraining checkpoint.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def read_matrix(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_command(row, seed, args):
    name = row["experiment"]
    method = row["method"]
    out = (Path(args.output_root) / f"{name}-seed{seed}").resolve()
    data = Path(args.data_dir).resolve()
    cmd = [
        sys.executable, str(ROOT / "scripts" / "train.py"),
        "--method", method, "--data-dir", str(data),
        "--output", str(out), "--backbone", row["backbone"],
        "--label-fraction", str(row["label_fraction"]),
        "--unlabeled-source", row["u_source"], "--prior-mode", row["prior"],
        "--u-size", str(args.u_size), "--seed", str(seed),
        "--data-seed", str(args.data_seed),
        "--epochs", str(args.epochs), "--steps-per-epoch", str(args.steps_per_epoch),
        "--batch-size", str(args.batch_size),
        "--unlabeled-batch-size", str(args.unlabeled_batch_size),
        "--lr", str(args.lr), "--workers", str(args.workers),
    ]
    if args.amp:
        cmd.append("--amp")
    if method == "dinov2" and args.vit_finetune:
        cmd.append("--vit-finetune")
    if args.cpu:
        cmd.append("--cpu")
    if method == "simclr-finetune":
        checkpoint = Path(args.pretrained_backbone) if args.pretrained_backbone else (
            Path(args.output_root) / f"simclr_pretrain-seed{seed}" / "best.pt"
        )
        if args.execute and not checkpoint.exists():
            raise FileNotFoundError(
                f"Missing SimCLR checkpoint: {checkpoint}; run pretraining first, "
                "or pass --pretrained-backbone."
            )
        cmd.extend(["--init-backbone", str(checkpoint.resolve())])
    return cmd, out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix", default=str(ROOT / "configs" / "experiment_matrix.csv"))
    p.add_argument("--data-dir", default=str(ROOT / "data" / "processed"))
    p.add_argument("--output-root", default=str(ROOT / "runs" / "grid"))
    p.add_argument("--only", default="", help="Comma-separated experiment IDs from CSV; empty = all")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--unlabeled-batch-size", type=int, default=64)
    p.add_argument("--u-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--data-seed", type=int, default=42,
                   help="Hold labeled/unlabeled selection fixed when varying --seeds")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--pretrained-backbone", default="")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--vit-finetune", action="store_true",
                   help="DINOv2 only: unfreeze ViT; use a small batch and low LR")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--execute", action="store_true",
                   help="Opt in to GPU training; otherwise only print commands")
    args = p.parse_args(argv)
    if args.epochs < 1 or args.steps_per_epoch < 0:
        p.error("epochs must be >=1 and steps-per-epoch must be >=0")
    if args.u_size < 1:
        p.error("matrix controlled-prior experiments require a positive --u-size")
    chosen = set(filter(None, (s.strip() for s in args.only.split(","))))
    rows = read_matrix(args.matrix)
    if chosen:
        unknown = chosen - {r["experiment"] for r in rows}
        if unknown:
            p.error(f"Unknown experiments: {sorted(unknown)}")
        rows = [row for row in rows if row["experiment"] in chosen]
    if not rows:
        p.error("No experiments selected")
    print("Mode:", "EXECUTE" if args.execute else "DRY RUN (no training)")
    for row in rows:
        for seed in args.seeds:
            cmd, out = build_command(row, seed, args)
            if (out / "best.pt").exists() and (out / ("history.json" if row["method"] == "simclr-pretrain" else "test_metrics.json")).exists():
                import json
                history = json.loads((out / "history.json").read_text(encoding="utf8"))
                if len(history) != args.epochs:
                    raise ValueError(f"Existing run has a different/incomplete epoch count: {out}")
                print("SKIP already completed:", out)
                continue
            if out.exists() and any(out.iterdir()):
                raise FileExistsError(f"Nonempty incomplete run directory; inspect first: {out}")
            print("\n", subprocess.list2cmdline(cmd))
            if args.execute:
                subprocess.run(cmd, cwd=ROOT, check=True)
    print("\nDone. Use notebooks/02_compare_runs.ipynb or main.ipynb for plotting.")


if __name__ == "__main__":
    main()
