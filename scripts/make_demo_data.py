"""Synthetic wafer-like maps for smoke tests only; NOT scientific data."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from wafer_ssl.constants import CLASSES


def synth(cls,n,rng):
    yy,xx=np.mgrid[:n,:n]
    rr=((xx-(n-1)/2)**2+(yy-(n-1)/2)**2)**.5
    out=np.where(rr<n*.46,1,0).astype('uint8')
    if cls==1: out[(rr<n*.17)&(out>0)]=2
    if cls==2: out[(rr>n*.2)&(rr<n*.29)]=2
    if cls==3: out[(xx>n*.7)&(yy>n*.4)&(out>0)]=2
    if cls==4: out[(rr>n*.37)&(out>0)]=2
    if cls==5: out[((xx-n*.3)**2+(yy-n*.55)**2<(n*.12)**2)&(out>0)]=2
    if cls==6: out[(rr<n*.44)&(out>0)]=2
    if cls==7: out[(rng.random((n,n))<.1)&(out>0)]=2
    if cls==8: out[(abs(yy-xx)<2)&(out>0)]=2
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='data/demo')
    p.add_argument('--per-class',type=int,default=24)
    p.add_argument('--unlabeled',type=int,default=120)
    p.add_argument('--size',type=int,default=64)
    a=p.parse_args();rng=np.random.default_rng(42)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    classes=len(CLASSES)
    labels=np.repeat(np.arange(classes),a.per_class)
    images=np.stack([synth(int(c),a.size,rng) for c in labels])
    perm=rng.permutation(len(labels));labels=labels[perm];images=images[perm]
    unlabeled=np.stack([synth(int(c),a.size,rng) for c in rng.integers(classes,size=a.unlabeled)])
    np.save(out/'labeled_maps.npy',images)
    np.save(out/'labeled_labels.npy',labels)
    np.save(out/'labeled_lots.npy',np.asarray([f'toylot{i//8}' for i in range(len(labels))]))
    np.save(out/'unlabeled_maps.npy',unlabeled)
    np.save(out/'unlabeled_lots.npy',np.asarray([f'toyunlabeledlot{i//8}' for i in range(len(unlabeled))]))
    tr,te=train_test_split(np.arange(len(labels)),test_size=.15,stratify=labels,random_state=42)
    tr,va=train_test_split(tr,test_size=.15/.85,stratify=labels[tr],random_state=42)
    np.savez(out/'splits.npz',train=tr,val=va,test=te)
    print('Generated SYNTHETIC smoke-test data at',out)

if __name__=='__main__': main()
