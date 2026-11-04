"""Fetch official WM-811K public Kaggle dataset (requires Kaggle credentials)."""
import argparse
from pathlib import Path
import shutil
import subprocess

DATASET='qingyi/wm811k-wafer-map'
URL='https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='data/raw')
    a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'LSWMD.pkl').exists():
        print('Dataset already present:',out/'LSWMD.pkl');return
    if not shutil.which('kaggle'):
        raise SystemExit(f'Install kaggle (`pip install kaggle`) and configure an API token, or download manually: {URL}')
    cmd=['kaggle','datasets','download','-d',DATASET,'-p',str(out),'--unzip']
    print('Downloading from',URL)
    subprocess.run(cmd,check=True)
    if not (out/'LSWMD.pkl').exists():
        raise SystemExit(f'Expected {out}/LSWMD.pkl; inspect downloaded contents')
    print('Saved',out/'LSWMD.pkl')

if __name__=='__main__': main()
