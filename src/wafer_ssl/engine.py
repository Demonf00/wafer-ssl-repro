"""Training loops for supervised, FixMatch-style SSL, dual-head prototype, SimCLR.

Research caveats: Dual-head is not a verified 1:1 reproduction of Manivannan's
Dual-Head CNN; FixMatch is a transparent, compact implementation with a
wafer-specific augmentation policy and may differ from original benchmarks.
"""
from contextlib import nullcontext
from itertools import cycle
from pathlib import Path
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score, confusion_matrix
from torch.utils.data import DataLoader, WeightedRandomSampler
import hashlib
import platform
import subprocess
import time
from .data import load_prepared, labeled_budget, make_controlled_unlabeled, WaferDataset, write_protocol
from .models import Supervised, DualHead, SimCLR
from .transformer import DINOv2Small
from .constants import CLASSES, N_CLASSES


def setup_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def evaluation(model, loader, device):
    model.eval(); ys=[]; pred=[]
    with torch.inference_mode():
        for x,y in loader:
            p=model(x.to(device)).argmax(dim=1).cpu().numpy()
            ys.extend(y.numpy()); pred.extend(p)
    if not ys:
        raise ValueError('Empty evaluation dataset')
    report=classification_report(ys,pred,labels=list(range(N_CLASSES)),target_names=CLASSES,
                                  output_dict=True,zero_division=0)
    return {'accuracy':float(accuracy_score(ys,pred)),
            'macro_f1':float(f1_score(ys,pred,labels=list(range(N_CLASSES)),average='macro',zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(ys,pred)),
            'report':report,'confusion_matrix':confusion_matrix(ys,pred,labels=list(range(N_CLASSES))).tolist()}


def nt_xent(z1,z2,temp=.2):
    """Symmetric NT-Xent contrastive loss; batch size must be >=2."""
    if z1.shape[0]<2: raise ValueError('SimCLR batch size must be >= 2')
    z=F.normalize(torch.cat([z1,z2],dim=0),dim=1)
    sim=z@z.T/temp
    n=z1.shape[0]
    diag=torch.eye(2*n,device=z.device,dtype=torch.bool)
    sim=sim.masked_fill(diag,torch.finfo(sim.dtype).min)
    target=(torch.arange(2*n,device=z.device)+n)%(2*n)
    return F.cross_entropy(sim,target)


def make_loaders(args, arrays):
    y=arrays['y_l'];splits=arrays['splits']
    data_seed=getattr(args,'data_seed',42)
    L,unused=labeled_budget(splits['train'],y,args.label_fraction,data_seed)
    ds_l=WaferDataset(arrays['x_l'],L,y,'labeled')
    ds_val=WaferDataset(arrays['x_l'],splits['val'],y,'eval')
    ds_test=WaferDataset(arrays['x_l'],splits['test'],y,'eval')
    def loader(ds,batch,shuffle=False,drop_last=False):
        return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=args.workers,
                          pin_memory=torch.cuda.is_available(),drop_last=drop_last)
    balanced = getattr(args, 'balanced_sampling', False)
    if balanced:
        counts = np.bincount(y[L], minlength=N_CLASSES)
        weights = 1.0 / np.maximum(counts[y[L]], 1)
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(L), replacement=True)
        train_loader = DataLoader(ds_l, batch_size=args.batch_size, sampler=sampler,
                                  num_workers=args.workers, pin_memory=torch.cuda.is_available())
    else:
        train_loader = loader(ds_l,args.batch_size,True)
    loaders={'train':train_loader,
             'val':loader(ds_val,args.batch_size),
             'test':loader(ds_test,args.batch_size)}
    # Wafer-level stratified splits are not lot-disjoint. Only apply lot
    # exclusion for a dataset intentionally prepared with --split lot.
    metadata_path=Path(args.data_dir)/'metadata.json'
    metadata=json.loads(metadata_path.read_text(encoding='utf8')) if metadata_path.exists() else {}
    split_mode=metadata.get('split','stratified')
    protocol={'seed':args.seed,'data_seed':data_seed,'label_fraction':args.label_fraction,'labeled_train_size':len(L),
              'train_split_size':len(splits['train']),'validation_size':len(splits['val']),
              'test_size':len(splits['test']),'method':args.method,'backbone':args.backbone,
              'unlabeled_source':('none' if args.method in ('supervised','simclr-finetune','dinov2') else args.unlabeled_source),'split_mode':split_mode,
              'prepared_image_size':metadata.get('image_size'),
              'preparation_seed':metadata.get('seed')}
    def digest(values):
        return hashlib.sha256(np.asarray(values, dtype='<i8').tobytes()).hexdigest()
    protocol.update({'split_hashes': {key: digest(splits[key]) for key in ('train','val','test')},
                     'label_hash': digest(y), 'labeled_ids_hash': digest(L),
                     'train_class_counts': np.bincount(y[splits['train']], minlength=N_CLASSES).tolist(),
                     'labeled_class_counts': np.bincount(y[L], minlength=N_CLASSES).tolist(),
                     'balanced_sampling': balanced})
    if args.method not in ('supervised','simclr-finetune','dinov2'):
        if args.unlabeled_source=='controlled':
            U,info=make_controlled_unlabeled(unused,y,L,args.prior_mode,args.u_size,data_seed)
            u_maps=arrays['x_l']
            protocol['controlled_prior']=info
            if info.get('duplicate_fraction', 0) > 0.05:
                print(
                    f"WARNING: controlled unlabeled prior '{args.prior_mode}' "
                    f"reuses {info['duplicate_fraction']:.1%} of selected samples. "
                    "Treat class-prior conclusions as confounded by oversampling; "
                    "see protocol.json.",
                    flush=True,
                )
        else:
            u_maps=arrays['x_u'];U=np.arange(len(u_maps))
            # Excluding evaluation lots is necessary for an explicit
            # lot-disjoint protocol, but would eliminate most real U samples
            # under a random wafer-level stratified split.
            before_filter=len(U)
            if split_mode=='lot':
                valtest=np.concatenate([splits['val'],splits['test']])
                held_out_lots=set(arrays['lot_l'][valtest].tolist())
                U=U[~np.isin(arrays['lot_u'],list(held_out_lots))]
            elif split_mode!='stratified':
                raise ValueError(f'Unrecognized dataset split mode: {split_mode}')
            eligible=len(U)
            if args.u_size and len(U)>args.u_size:
                U=np.random.default_rng(data_seed).choice(U,args.u_size,replace=False)
            protocol['real_unlabeled_size']=len(U)
            protocol['real_unlabeled_eligible']=eligible
            protocol['real_unlabeled_excluded_lot_overlap']=before_filter-eligible
        if len(U)<2: raise ValueError('Need at least 2 unlabeled samples')
        protocol['unlabeled_ids_hash'] = digest(U)
        kind='simclr' if args.method=='simclr-pretrain' else 'unlabeled'
        diagnostic = bool(getattr(args,'pseudo_diagnostics',False) and args.unlabeled_source=='controlled' and kind=='unlabeled')
        if diagnostic:
            kind='unlabeled_diagnostic'
        ds_u=WaferDataset(u_maps,U,y if diagnostic else None,kind)
        protocol['pseudo_diagnostics'] = diagnostic
        loaders['unlabeled']=loader(ds_u,args.unlabeled_batch_size,True,drop_last=True)
        if not len(loaders['unlabeled']):
            raise ValueError('Unlabeled pool smaller than unlabeled batch size; decrease --unlabeled-batch-size')
    return loaders, protocol, L


def train_one_epoch(model, optimizer, labeled_loader, unlabeled_loader, args,device,scaler,class_weights):
    model.train(); loss_total=0.; seen=0;accepted=0.; steps=0; u_seen=0
    diag_seen=np.zeros(N_CLASSES,dtype=np.int64); diag_accepted=diag_seen.copy(); diag_correct=diag_seen.copy()
    li=iter(labeled_loader);ui=iter(unlabeled_loader) if unlabeled_loader else None
    total_steps=args.steps_per_epoch if args.steps_per_epoch>0 else len(labeled_loader)
    for _ in range(total_steps):
        try: x,y=next(li)
        except StopIteration:
            li=iter(labeled_loader);x,y=next(li)
        x=x.to(device); y=y.to(device)
        batch_u=None
        if ui is not None:
            try: batch_u=next(ui)
            except StopIteration:
                ui=iter(unlabeled_loader);batch_u=next(ui)
        optimizer.zero_grad(set_to_none=True)
        amp=torch.autocast(device_type='cuda',dtype=torch.float16) if args.amp and device.type=='cuda' else nullcontext()
        with amp:
            if args.method=='dualhead':
                h1,h2=model.forward_heads(x)
                supervised_loss=F.cross_entropy(h1,y)+F.cross_entropy(h2,y,weight=class_weights)
            else:
                supervised_loss=F.cross_entropy(model(x),y)
            loss=supervised_loss
            if batch_u is not None:
                weak,strong=(v.to(device) for v in batch_u[:2])
                u_seen += len(weak)
                with torch.no_grad():
                    if args.method=='dualhead':
                        a,b=model.forward_heads(weak)
                        pa,pb=a.softmax(1),b.softmax(1)
                        confidence,targets=((pa+pb)/2).max(dim=1)
                        agreement=pa.argmax(1)==pb.argmax(1)
                        selected=(confidence>=args.threshold)&agreement
                    else:
                        confidence,targets=model(weak).softmax(1).max(dim=1)
                        selected=confidence>=args.threshold
                if args.method=='dualhead':
                    s1,s2=model.forward_heads(strong)
                    per=(F.cross_entropy(s1,targets,reduction='none')+
                         F.cross_entropy(s2,targets,reduction='none'))/2
                else:
                    per=F.cross_entropy(model(strong),targets,reduction='none')
                unsup=(per*selected.float()).mean()
                loss=loss+args.lambda_u*unsup
                accepted+=float(selected.float().mean().item())
                # Hidden U truth is used ONLY after selection/loss computation for offline diagnostics.
                if len(batch_u)==3:
                    truth=batch_u[2].cpu().numpy(); mask=selected.detach().cpu().numpy()
                    correct=(targets.detach().cpu().numpy()==truth)&mask
                    diag_seen += np.bincount(truth,minlength=N_CLASSES)
                    diag_accepted += np.bincount(truth[mask],minlength=N_CLASSES)
                    diag_correct += np.bincount(truth[correct],minlength=N_CLASSES)
        scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
        loss_total+=float(loss.detach());seen+=len(x);steps+=1
    result={'loss':loss_total/max(steps,1),'pseudo_label_acceptance':accepted/max(steps,1),
            'steps':steps,'labeled_samples_processed':seen,'unlabeled_samples_processed':u_seen}
    if diag_seen.sum():
        result['pseudo_diagnostics']={'seen':diag_seen.tolist(),'accepted':diag_accepted.tolist(),'correct':diag_correct.tolist()}
    return result


def simclr_epoch(model, optimizer,loader,args,device,scaler):
    model.train();it=iter(loader);losses=[]; seen=0
    total_steps=args.steps_per_epoch if args.steps_per_epoch>0 else len(loader)
    for _ in range(total_steps):
        try: x1,x2=next(it)
        except StopIteration:
            it=iter(loader);x1,x2=next(it)
        x1=x1.to(device);x2=x2.to(device); seen += len(x1)
        optimizer.zero_grad(set_to_none=True)
        amp=torch.autocast(device_type='cuda',dtype=torch.float16) if args.amp and device.type=='cuda' else nullcontext()
        with amp:
            loss=nt_xent(model(x1),model(x2),args.temperature)
        scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
        losses.append(float(loss.detach()))
    return {'contrastive_loss':float(np.mean(losses)),'steps':len(losses),'unlabeled_samples_processed':seen}


def run(args):
    started = time.perf_counter()
    setup_seed(args.seed)
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            f'Experiment output {out} already contains files; choose a new --output. '
            'Runs are intentionally never overwritten or implicitly resumed.'
        )
    out.mkdir(parents=True,exist_ok=True)
    arrays=load_prepared(args.data_dir)
    loaders,protocol,labeled_ids=make_loaders(args,arrays)
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    protocol.update({'device':str(device),'classes':list(CLASSES),
                     'disclaimer':'The dualhead option is a prototype, not a paper-faithful reproduction.'})
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(['git','status','--porcelain','--untracked-files=no'], text=True).strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    protocol.update({'run_config': dict(vars(args)), 'git_commit': commit, 'git_dirty': dirty,
                     'torch_version': str(torch.__version__), 'python_version': platform.python_version(),
                     'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else (platform.processor() or platform.machine()),
                     'amp_enabled': bool(args.amp and device.type == 'cuda')})
    if args.method=='dualhead': model=DualHead(args.backbone)
    elif args.method=='simclr-pretrain':model=SimCLR(args.backbone)
    elif args.method=='dinov2': model=DINOv2Small(finetune=getattr(args,'vit_finetune',False))
    else: model=Supervised(args.backbone)
    if args.method=='dinov2':
        protocol.update({'backbone':'dinov2_vits14','external_pretraining':True,
                         'transformer_mode':'finetune' if getattr(args,'vit_finetune',False) else 'linear-probe',
                         'transformer_checkpoint':'timm/vit_small_patch14_dinov2.lvd142m',
                         'transformer_input_size':224,
                         'transformer_note':'Uses external SSL pretraining; never uses WM-811K unlabeled data.'})
    if args.init_backbone:
        checkpoint=torch.load(args.init_backbone,map_location='cpu',weights_only=True)
        model.backbone.load_state_dict(checkpoint['backbone'],strict=True)
        protocol['init_checkpoint_epoch'] = checkpoint.get('epoch')
        protocol['init_checkpoint_sha256'] = hashlib.sha256(Path(args.init_backbone).read_bytes()).hexdigest()
        pretrain_protocol = Path(args.init_backbone).parent / 'protocol.json'
        if pretrain_protocol.exists():
            pre = json.loads(pretrain_protocol.read_text(encoding='utf8'))
            if pre.get('method') == 'simclr-pretrain' and pre.get('completed'):
                protocol['pretraining_elapsed_seconds'] = pre.get('elapsed_seconds')
                protocol['pretraining_protocol'] = pre
    model.to(device)
    # Do not leave a nonempty, un-rerunnable directory when a first-time
    # pretrained weight download or model initialization fails.
    write_protocol(out,protocol)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=args.weight_decay)
    scaler=torch.amp.GradScaler('cuda',enabled=(args.amp and device.type=='cuda'))
    labels=arrays['y_l'][labeled_ids]
    counts=np.bincount(labels,minlength=N_CLASSES).astype(float)
    weights=1.0/np.sqrt(np.maximum(counts,1.0))
    weights=np.minimum(weights/weights.mean(),10.0)
    class_weights=torch.as_tensor(weights,device=device,dtype=torch.float32)
    best=float('-inf'); history=[]
    for epoch in range(args.epochs):
        epoch_start = time.perf_counter()
        if args.method=='simclr-pretrain':
            tr=simclr_epoch(model,optimizer,loaders['unlabeled'],args,device,scaler)
            score=-tr['contrastive_loss']
            val={'contrastive_loss':tr['contrastive_loss']}
        else:
            tr=train_one_epoch(model,optimizer,loaders['train'],loaders.get('unlabeled'),args,
                               device,scaler,class_weights)
            val=evaluation(model,loaders['val'],device)
            score=val['macro_f1']
        tr['epoch_seconds'] = time.perf_counter() - epoch_start
        history.append({'epoch':epoch+1,'train':tr,'val':{
            k:v for k,v in val.items() if k not in ('report','confusion_matrix')}})
        # Persist each completed epoch so interrupted GPU runs retain useful
        # diagnostics; this is NOT resume support.
        (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        print(f'epoch {epoch+1}/{args.epochs}: loss={list(tr.values())[0]:.4f}, score={score:.4f}',flush=True)
        if score>best:
            best=score
            torch.save({'model':model.state_dict(),'backbone':model.backbone.state_dict(),
                        'method':args.method,'backbone_name':protocol['backbone'],
                        'epoch':epoch+1,'classes':list(CLASSES)},out/'best.pt')
    (out/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['model']);model.to(device)
    if args.method!='simclr-pretrain':
        test=evaluation(model,loaders['test'],device)
        (out/'test_metrics.json').write_text(json.dumps(test,indent=2),encoding='utf8')
        print(f'BEST val macro-F1={best:.4f}; test macro-F1={test["macro_f1"]:.4f}; '
              f'test accuracy={test["accuracy"]:.4f}')
    else: print('Saved self-supervised encoder to',out/'best.pt')
    protocol.update({'elapsed_seconds': time.perf_counter()-started, 'best_epoch': saved['epoch'],
                     'epochs_completed': len(history), 'completed': True})
    write_protocol(out, protocol)
