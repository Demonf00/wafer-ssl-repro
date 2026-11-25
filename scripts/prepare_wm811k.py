"""Convert Kaggle LSWMD.pkl into mmap-friendly arrays (0/1/2 categories).

Usage: python scripts/prepare_wm811k.py --input data/raw/LSWMD.pkl
Memory: reading the original 2.1GB pickle can require >8 GB host RAM.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from tqdm.auto import tqdm
from wafer_ssl.constants import CLASS_TO_INDEX, CLASSES


def scalar_label(value):
    if isinstance(value, (np.ndarray, list, tuple)):
        if len(value) == 0:
            return None
        return scalar_label(value[0])
    if value is None:
        return None
    s = str(value).strip()
    if s in ('', '[]', 'nan', 'None', 'null'):
        return None
    if s.lower() == 'none':
        return 'none'
    return s if s in CLASS_TO_INDEX else None


def resize_discrete(x, n):
    img = Image.fromarray(np.asarray(x, dtype=np.uint8), 'L')
    return np.asarray(img.resize((n,n),resample=Image.Resampling.NEAREST),dtype=np.uint8)


def split_data(y, lots, seed, mode):
    all_ids=np.arange(len(y))
    if mode == 'stratified':
        tr, te = train_test_split(all_ids, test_size=.15, random_state=seed, stratify=y)
        tr, va = train_test_split(tr, test_size=.15/.85, random_state=seed, stratify=y[tr])
    else:
        gs=GroupShuffleSplit(n_splits=1,test_size=.15,random_state=seed)
        tr,te=next(gs.split(all_ids,y,groups=lots))
        gs2=GroupShuffleSplit(n_splits=1,test_size=.15/.85,random_state=seed+1)
        it,iv=next(gs2.split(tr,y[tr],groups=lots[tr]))
        va=tr[iv];tr=tr[it]
        for name, ids in [('train',tr),('val',va),('test',te)]:
            if len(np.unique(y[ids]))<len(CLASSES):
                print(f'WARNING: lot-split {name} lacks some classes; inspect split metadata')
    return np.asarray(tr),np.asarray(va),np.asarray(te)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='data/raw/LSWMD.pkl')
    p.add_argument('--out',default='data/processed')
    p.add_argument('--image-size',type=int,default=64)
    p.add_argument('--max-unlabeled',type=int,default=0,help='0 = all raw unlabeled samples')
    p.add_argument('--split',choices=['stratified','lot'],default='stratified')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    source = Path(a.input)
    if not source.is_file():
        raise SystemExit(
            f'Missing WM-811K source file: {source.resolve()}\n'
            'Run `python scripts/download_dataset.py` first (after installing '
            'Kaggle support and configuring your credentials), or put LSWMD.pkl '
            'manually in data/raw/. Do not continue until the file exists.'
        )
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    print('Loading large pickle. This may require >8 GB host RAM...')
    try: df=pd.read_pickle(source)
    except Exception as ex:
        raise RuntimeError(
            f'Could not read the existing pickle file {source.resolve()}; '
            f'Installed pandas: {pd.__version__}. '
            'WM-811K uses legacy pandas pickle paths; install pandas>=2.2.3,<3 '
            '(try pandas==2.2.3) in the active environment. '
            'See docs/DATASET.md for commands and other possible causes. '
            f'Original error: {ex}'
        ) from ex
    required={'waferMap','failureType','lotName'}
    if not required.issubset(df.columns):
        raise ValueError(f'Expected columns: {required}; got {list(df.columns)}')
    labels=np.asarray([scalar_label(v) for v in tqdm(df['failureType'],desc='Read labels')],dtype=object)
    mask_l=np.isin(labels,list(CLASSES))
    ids_l=np.flatnonzero(mask_l)
    ids_u=np.flatnonzero(~mask_l)
    if a.max_unlabeled and len(ids_u)>a.max_unlabeled:
        rng=np.random.default_rng(a.seed)
        ids_u=np.sort(rng.choice(ids_u,a.max_unlabeled,replace=False))
    for subset,ids in [('labeled',ids_l),('unlabeled',ids_u)]:
        x=np.lib.format.open_memmap(out/f'{subset}_maps.npy',mode='w+',dtype=np.uint8,
                                    shape=(len(ids),a.image_size,a.image_size))
        lots=[]
        for i,src_id in enumerate(tqdm(ids,desc=f'Encode {subset}')):
            row=df.iloc[int(src_id)]
            x[i]=resize_discrete(row['waferMap'],a.image_size)
            lots.append(str(row['lotName']))
        x.flush(); del x
        np.save(out/f'{subset}_lots.npy',np.asarray(lots,dtype='U100'))
        np.save(out/f'{subset}_source_ids.npy',ids)
        if subset=='labeled':
            y=np.asarray([CLASS_TO_INDEX[labels[i]] for i in ids],dtype=np.int64)
            np.save(out/'labeled_labels.npy',y)
            groups=np.asarray(lots)
    tr,va,te=split_data(y,groups,a.seed,a.split)
    np.savez(out/'splits.npz',train=tr,val=va,test=te)
    metadata={'source':'WM-811K LSWMD.pkl','input_path':str(a.input),
              'image_size':a.image_size,'split':a.split,'seed':a.seed,
              'n_labeled':int(len(ids_l)),'n_unlabeled':int(len(ids_u)),
              'classes':list(CLASSES),'class_counts':np.bincount(y,minlength=9).tolist(),
              'split_sizes':{k:int(len(v)) for k,v in [('train',tr),('val',va),('test',te)]},
              'license':'Verify dataset metadata at Kaggle before redistribution'}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    print(json.dumps(metadata,indent=2))

if __name__=='__main__':
    main()
