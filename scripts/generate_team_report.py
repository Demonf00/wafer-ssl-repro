import io, json, zipfile, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from report_figures import protocol_keys, dataset_overview, stable_id

CLASSES=['none','Center','Donut','Edge-Loc','Edge-Ring','Loc','Near-full','Random','Scratch']
RARE=['Near-full','Donut','Random']
METHODS={'supervised':'A','fixmatch':'B','dualhead':'C','simclr-finetune':'D','simclr-pretrain':'D','dinov2':'E'}
METRICS=['macro_f1','balanced_accuracy','accuracy','macro_precision','macro_recall','defect_macro_f1','rare_macro_f1','rare_macro_recall','labeled_samples_seen','elapsed_seconds','total_elapsed_seconds']
TARGET={42,123,456}
CONDITIONS=[('A','10%'),('A','100%'),('B','10%'),('B','100%'),('C','10%'),('C','100%'),('D','10%'),('D','100%'),('D','pretrain')]
NAMES={'A':'Supervised','B':'FixMatch','C':'Dual-Head','D':'SimCLR'}

def condition(p, path=''):
    """Route by numerical budget and actual U protocol; archive names are weak evidence."""
    if p['method']=='simclr-pretrain': return 'pretrain'
    f=f"{100*float(p['label_fraction']):.8g}%"
    cfg=p.get('run_config') or {}
    if p.get('balanced_sampling') or cfg.get('balanced_sampling'): return f+' balanced'
    if p['method'] not in ('fixmatch','dualhead') or f!='10%':return f
    cp=p.get('controlled_prior') or {}
    source=str(p.get('unlabeled_source') or cfg.get('unlabeled_source') or '').strip().lower()
    # An explicit real pool cannot be called matched merely because the path says so.
    if source in ('real','natural','real_unlabeled','real-unlabeled'):return f+' real U'
    prior=str(cp.get('mode') or cp.get('prior_mode') or p.get('prior_mode') or cfg.get('prior_mode') or '').strip().lower().replace('-','_').replace(' ','_')
    if prior in ('matched','match','matched_prior','prior_matched'):return f+' matched'
    if prior in ('uniform','reversed','reverse'):return f+' '+('reversed' if prior=='reverse' else prior)
    # Legacy metadata sometimes omits prior mode; record the explicit archive declaration.
    if not prior or prior in ('unknown','none','n/a'):
        if re.search(r'(?<![a-z])matched(?![a-z])',path.lower()) and source in ('','controlled','controlled_u','controlled-unlabeled','controlled_unlabeled'):
            return f+' matched (declared)'
    return f+' prior unknown'

SSL_10_CONDITIONS=('10% matched','10% real U','10% prior unknown','10% matched (declared)')

def slot(a,c):
    return '10%' if a in 'BC' and c in SSL_10_CONDITIONS else c

def report_condition(a,c):
    return (a,slot(a,c)) in CONDITIONS and not (a in 'BC' and c=='10%')

def u_protocol(a,c):
    if a in 'BC':
        return {'10% matched':'Matched controlled U','10% real U':'Real U',
                '10% prior unknown':'Unknown prior','10% matched (declared)':'Matched (declared)',
                '100%':'Real U (check protocol)'}.get(c,'Not received')
    if a=='D' and c=='pretrain':return 'Real U'
    if a=='D':return 'SimCLR pretrained'
    if a=='E':return 'External pretrained'
    return 'None'

# Google Drive exports, Windows archives and nested ZIPs use different path separators.
class Archive:
    def __init__(self,z):
        self.z=z
        self.members={}
        for name in z.namelist():
            key=name.replace('\\','/').lstrip('./')
            if key in self.members and self.members[key]!=name:
                raise ValueError(f'Ambiguous archive member: {key}')
            self.members[key]=name
    def namelist(self):return list(self.members)
    def read(self,name):return self.z.read(self.members[name])
    def open(self,name):return self.z.open(self.members[name])

def supplied_plot_identity(source, name):
    # Only infer labels for *illustrations*, never numerical data or seed coverage.
    path=(source+'/'+name).lower().replace('\\','/')
    patterns=[('A',r'model[_ -]?a\b|supervised|resnet[-_]?18'),('B',r'fixmatch|model[_ -]?b\b'),
              ('C',r'dual[-_ ]?head|model[_ -]?c\b'),('D',r'simclr|model[_ -]?d\b'),('E',r'dinov2|model[_ -]?e\b')]
    # A resnet18 backbone can occur in other families: prefer explicit methods.
    matches=[a for a,pat in patterns[1:] if re.search(pat,path)]
    if not matches and re.search(patterns[0][1],path):matches=['A']
    if len(matches)!=1:return None
    a=matches[0]
    if re.search(r'uniform|reversed',path):return None
    if re.search(r'100(?:pct|%|[-_ ]percent)',path):c='100%'
    elif re.search(r'10(?:pct|%|[-_ ]percent)|matched',path):c='10% matched' if a in 'BC' else '10%'
    elif a=='D' and 'pretrain' in path:c='pretrain'
    else:c='unconfirmed'
    return a,c

def add_supplied_plots(z,source,names,out):
    kinds={'confusion_matrix','confusion_matrices','per_class_metrics','training_loss',
           'validation_accuracy','validation_performance','pseudo_label_acceptance',
           'original_vs_predicted_wafer_maps'}
    for name in names:
        p=Path(name)
        if p.suffix.lower()!='.png':continue
        stem=re.sub(r'^\d+[_-]','',p.stem.lower())
        if stem not in kinds and not re.search(r'per_class|confusion|training_loss|validation|pseudo_label|original_vs_predicted',stem):continue
        identity=supplied_plot_identity(source,name)
        if not identity:continue
        a,c=identity
        out['supplied'].append(dict(model=a,condition=c,kind=stem,source=source+'!'+name,data=z.read(name)))

def scan(z, source, out):
    z=Archive(z)
    names=[n for n in z.namelist() if not n.startswith('__MACOSX/') and not Path(n).name.startswith('._')]
    ns=set(names)
    before=(len(out['raw']),len(out['exports']),len(out['supplied']))
    add_supplied_plots(z,source,names,out)
    for n in names:
        if n.lower().endswith('.zip'):
            try:
                with zipfile.ZipFile(io.BytesIO(z.read(n))) as inner: scan(inner,source+'!'+n,out)
            except Exception as e: out['errors'].append(f'{source}!{n}: {e}')
    # Direct JSON artifacts have precedence over CSV exports from the same archive.
    roots=[n for n in names if Path(n).name=='protocol.json']
    for n in roots:
        root=str(Path(n).parent).replace('\\','/')
        def read(s):
            k=root+'/'+s if root!='.' else s
            return json.loads(z.read(k)) if k in ns else None
        try:
            p=read('protocol.json');h=read('history.json');m=read('test_metrics.json')
        except Exception as e:
            out['errors'].append(f'{source}!{root}: invalid JSON: {e}')
            continue
        try:
            if not p or not h or p.get('method') not in METHODS or p.get('completed') is False or (p.get('run_config') and not p.get('completed')):
                out['errors'].append(f'{source}!{root}: missing protocol/history, unsupported method or incomplete run')
                continue
            if p['method']!='simclr-pretrain' and not m:
                out['errors'].append(f'{source}!{root}: missing test_metrics.json')
                continue
            expected=(p.get('run_config') or {}).get('epochs',p.get('epochs',30))
            if len(h)!=int(expected) or [x.get('epoch') for x in h]!=list(range(1,len(h)+1)):
                out['errors'].append(f'{source}!{root}: incomplete or nonconsecutive history: {len(h)}/{expected} epochs')
                continue
            if p.get('classes')!=CLASSES:
                out['errors'].append(f'{source}!{root}: unexpected class order')
                continue
            a=METHODS[p['method']];c=condition(p,source+'/'+root);seed=int(p['seed']);cfg=p.get('run_config') or {}; cp=p.get('controlled_prior') or {}
            key=(a,c,seed)
            row=dict(model=a,condition=c,seed=seed,source=source,artifact='raw JSON',device=p.get('device'),fingerprinted=bool(p.get('split_hashes') and p.get('labeled_ids_hash')),epochs=len(h),steps=cfg.get('steps_per_epoch',h[-1].get('train',{}).get('steps')),u_size=cp.get('n_selected',p.get('real_unlabeled_size')),checkpoint=(root+'/best.pt' if root!='.' else 'best.pt') in ns,elapsed_seconds=p.get('elapsed_seconds'),total_elapsed_seconds=(p['elapsed_seconds']+p['pretraining_elapsed_seconds'] if p.get('elapsed_seconds') is not None and p.get('pretraining_elapsed_seconds') is not None else p.get('elapsed_seconds') if p['method']!='simclr-finetune' else None),duplicate_fraction=cp.get('duplicate_fraction'),test_size=p.get('test_size'),split_hashes=p.get('split_hashes'),label_hash=p.get('label_hash'),labeled_ids_hash=p.get('labeled_ids_hash'),git_commit=p.get('git_commit'),labeled_samples_seen=sum(x['train']['labeled_samples_processed'] for x in h) if all('labeled_samples_processed' in x['train'] for x in h) else None)
            # Keep protocol groups separate rather than merging differing schedules / pools.
            comparable={k:v for k,v in cfg.items() if k not in ('seed','output','data_dir','init_backbone','workers')}
            row['variant']=protocol_keys(p)[0] if cfg else stable_id([protocol_keys(p)[0],len(h),float(row['steps']) if row['steps'] is not None else None])
            row['data_seed']=p.get('data_seed')
            row['backbone']=p.get('backbone')
            row['unlabeled_source']=p.get('unlabeled_source')
            row['prior_mode']=(cp.get('mode') or cp.get('prior_mode') or p.get('prior_mode') or cfg.get('prior_mode'))
            row['label_fraction']=p.get('label_fraction')
            row['run_path']=root
            if m and (np.asarray(m['confusion_matrix']).shape != (9,9) or np.asarray(m['confusion_matrix']).sum()!=p.get('test_size')):
                out['errors'].append(f'{source}!{root}: invalid confusion matrix / test size')
                continue
            if m:
                rep=m['report'];row.update({k:m[k] for k in ['macro_f1','accuracy','balanced_accuracy']});row.update(macro_precision=rep['macro avg']['precision'],macro_recall=rep['macro avg']['recall'],defect_macro_f1=np.mean([rep[k]['f1-score'] for k in CLASSES[1:]]),rare_macro_f1=np.mean([rep[k]['f1-score'] for k in RARE]),rare_macro_recall=np.mean([rep[k]['recall'] for k in RARE]));
                per=[dict(model=a,condition=c,seed=seed,**{'class':k},f1=rep[k]['f1-score'],recall=rep[k]['recall'],precision=rep[k]['precision'],support=rep[k]['support']) for k in CLASSES]
                cm=m['confusion_matrix']
            else: per=[];cm=None
            hist=[dict(model=a,condition=c,seed=seed,epoch=x['epoch'],**{'train.'+k:v for k,v in x['train'].items() if isinstance(v,(int,float))},**{'val.'+k:v for k,v in x.get('val',{}).items() if isinstance(v,(int,float))},**{f'pseudo.{k}.{cls}':values[i] for k,values in x['train'].get('pseudo_diagnostics',{}).items() for i,cls in enumerate(CLASSES)}) for x in h]
            out['raw'].append(dict(row=row,per=per,hist=hist,cm=cm))
            if row['checkpoint'] and seed==42 and (a,c) in [('A','10%'),('D','pretrain')]:
                out['checkpoint_refs'].append((a,source,root,row['variant']))
        except Exception as e:
            out['errors'].append(f'{source}!{root}: skipped run: {e}')
    # Exported reports also contain actual per-seed metrics and history.
    for n in names:
        if Path(n).name!='runs.csv':continue
        root=str(Path(n).parent).replace('\\','/')
        def get(s):return (root+'/' if root!='.' else '')+s
        def csv(s):return pd.read_csv(io.BytesIO(z.read(get(s)))) if get(s) in ns else pd.DataFrame()
        r=csv('runs.csv'); per=csv('per_class_runs.csv'); hist=csv('history.csv'); counts=csv('dataset_class_counts.csv')
        if not counts.empty:
            candidate=counts.to_dict('records')
            if out['dataset'] and candidate!=out['dataset']:out['errors'].append(f'{source}: conflicting exported dataset counts; first audit retained')
            elif not out['dataset']:out['dataset']=candidate
        prot={}
        if get('protocols.json') in ns:
            for x in json.loads(z.read(get('protocols.json'))):prot[(x['group'],x['protocol']['seed'])]=x['protocol']
        for gid,g in r.groupby('group'):
            p0=prot.get((gid,g.iloc[0].seed),{})
            method=g.iloc[0].method
            if method not in METHODS:continue
            a=METHODS[method];c=condition(p0 or {'method':method,'label_fraction':g.iloc[0].label_fraction,'unlabeled_source':g.iloc[0].unlabeled_source,'controlled_prior':{'mode':g.iloc[0].prior}},source+'/'+root)
            rows=[]
            for _,rr in g.iterrows():
                p=prot.get((gid,rr.seed),{});row=rr.to_dict()
                if int(row.get('epochs',0))!=int((p.get('run_config') or {}).get('epochs',p.get('epochs',30))):
                    out['errors'].append(f'{source}: excluded non-standard epoch count for {gid} seed {rr.seed}')
                    continue
                row.update(model=a,condition=c,backbone=p.get('backbone',row.get('backbone')),source=source,artifact='exported per-seed CSV',checkpoint=False,variant=(protocol_keys(p)[0] if p.get('run_config') else stable_id([protocol_keys(p)[0],int(row['epochs']),(p.get('run_config') or {}).get('steps_per_epoch', next((float(v) for v in hist.loc[(hist.group==gid)&(hist.seed==rr.seed),'train.steps'].dropna().tolist() if pd.notna(v)),None) if not hist.empty and 'train.steps' in hist else None)])) if p else 'export-'+str(gid),steps=(p.get('run_config') or {}).get('steps_per_epoch'),split_hashes=p.get('split_hashes'),label_hash=p.get('label_hash'),labeled_ids_hash=p.get('labeled_ids_hash'));rows.append(row)
            if not rows:continue
            if len(rows)!=len(g) or len({row['variant'] for row in rows})!=1:
                out['errors'].append(f'{source}: inconsistent exported cohort {gid}; excluded rather than mixing pooled matrices')
                continue
            pc=per[per.group==gid].copy() if not per.empty else pd.DataFrame();hh=hist[hist.group==gid].copy() if not hist.empty else pd.DataFrame()
            for f in (pc,hh):f['model']=a;f['condition']=c
            cm=csv('confusion_counts_'+str(gid)+'.csv'); mat=cm.iloc[:,1:].values.tolist() if not cm.empty else None
            out['exports'].append(dict(rows=rows,per=pc.to_dict('records'),hist=hh.to_dict('records'),cm=mat))
    for n in names:
        if Path(n).name=='original_vs_predicted_wafer_maps.png' and 'fixmatch' in n.lower():
            out['qualitative']=z.read(n)
            out['qualitative_source']=source+'!'+n

    after=(len(out['raw']),len(out['exports']),len(out['supplied']))
    out['archive_audit'].append(dict(archive=source,protocol_files=len(roots),
        raw_runs=after[0]-before[0],export_groups=after[1]-before[1],supplied_plots=after[2]-before[2],
        status='Parsed' if after[:2]!=before[:2] else 'Plots only' if after[2]!=before[2] else 'No usable results'))

def load(folder, archived=None):
    out={'raw':[],'exports':[],'dataset':[],'qualitative':None,'qualitative_source':'','checkpoint_refs':[],'errors':[],'supplied':[],'archive_audit':[]}
    paths=sorted(Path(folder).glob('*.zip'))
    if archived is not None:
        paths += [p for p in sorted(Path(archived).glob('*.zip')) if p.name not in {q.name for q in paths}]
    for p in paths:
        try:
            with zipfile.ZipFile(p) as z:scan(z,p.name,out)
        except Exception as e:
            out['errors'].append(f'{p.name}: {e}')
            out['archive_audit'].append(dict(archive=p.name,status='Read error',protocol_files=None,raw_runs=None,export_groups=None,supplied_plots=None))
    return out

# Supplied aggregate summary; replace with original Model D artifacts when found.
D_SUMMARY={
'10%':{'macro_f1':(.7785339950861365,.012485019690908658),'balanced_accuracy':(.7595651507633875,.024796827022326023),'accuracy':(.9636382325354301,.0013332325439207606),'macro_precision':(.8240348447261269,.03805313771101845),'macro_recall':(.7595651507633875,.024796827022326023),'defect_macro_f1':(.7526644718132806,.014007936895448317),'rare_macro_f1':(.7873849899779302,.01999447860149888),'rare_macro_recall':(.7937268889076119,.04351041203440587),'labeled_samples_seen':(192000,0),'elapsed_seconds':(356.2132864,4.2998591),'total_elapsed_seconds':(766.3359487,15.276862)},
'100%':{'macro_f1':(.8883556254932395,.005974344617809823),'balanced_accuracy':(.8768627305322386,.0056172253130752),'accuracy':(.9793393208187179,.0006118994667689471),'macro_precision':(.9034224809951934,.008545447949799523),'macro_recall':(.8768627305322386,.0056172253130752),'defect_macro_f1':(.8755127704164796,.00670164515104823),'rare_macro_f1':(.8867439070724513,.013965783011972243),'rare_macro_recall':(.8866655432920494,.014211251695702731),'labeled_samples_seen':(3631920,0),'elapsed_seconds':(2574.048876,46.406961),'total_elapsed_seconds':(2984.171539,62.007827)},
'pretrain':{'elapsed_seconds':(410.1226623,15.8687499),'total_elapsed_seconds':(410.1226623,15.8687499)}}

# Chat logs are kept separate from artifact-backed three-seed results.
LOGS=pd.DataFrame([
['A','10%',42,.7999,.7795,.9619,'Earlier log; overlaps A seed 42, not counted again'],
['B','10% matched',42,.8098,.7999,.9647,'One seed log; raw JSON missing'],
['D','10%',None,.7784,.7757,.9648,'Earlier log; exact seed not stated, not pooled'],
['E','unconfirmed',None,.5648,.5670,.9316,'One run log; label budget and seed unconfirmed']],columns=['model','condition','seed','best_val_f1','test_f1','test_accuracy','note'])
B_CURVE=[.4031,.5351,.5318,.6350,.4983,.5551,.5474,.6336,.6769,.6712,.6432,.6484,.6582,.6096,.7624,.7263,.7246,.7221,.7620,.7635,.7529,.7275,.7422,.6539,.7964,.7426,.8098,.6936,.7245,.8003]
E_CURVE=[.1715,.1696,.2375,.2697,.2455,.3451,.3202,.4062,.3253,.3694,.4618,.4371,.4241,.4091,.4898,.4737,.4878,.4594,.4268,.5121,.4924,.5265,.5025,.5134,.5216,.5244,.5648,.5302,.5203,.5427]

def summarize(out):
    groups={}; warnings=[]
    # Prefer raw artifacts over exports of the same condition, but never merge variants.
    for x in out['raw']:
        r=x['row'];
        if r['model']=='A' and r.get('backbone')=='resnet10':
            warnings.append(f"Supplemental ResNet-10 control excluded from ResNet-18 main cohort: {r['source']} seed {r['seed']}")
            continue
        if not report_condition(r['model'],r['condition']):
            warnings.append(f"Out of scope: {r['source']}!{r.get('run_path','')} seed {r['seed']} classified as {r['model']} {r['condition']}")
            continue
        k=(r['model'],r['condition'],r['variant']);g=groups.setdefault(k,dict(rows=[],per=[],hist=[],cms=[]))
        if r['seed'] in [q['seed'] for q in g['rows']]:
            warnings.append(f"Duplicate input ignored: {r['model']} {r['condition']} seed {r['seed']}");continue
        g['rows'].append(r);g['per']+=x['per'];g['hist']+=x['hist'];
        if x['cm'] is not None:g['cms'].append(x['cm'])
    for x in out['exports']:
        if not x['rows']:continue
        r=x['rows'][0];k=(r['model'],r['condition'],r['variant']);
        if r['model']=='A' and r.get('backbone')=='resnet10':
            warnings.append(f'Supplemental ResNet-10 export excluded from ResNet-18 main cohort: {r["source"]}')
            continue
        if not report_condition(*k[:2]):
            warnings.append(f'Out of scope exported group: {r["source"]} {k[:2]}')
            continue
        if k in groups:
            old={int(q['seed']) for q in groups[k]['rows']}
            new={int(q['seed']) for q in x['rows']}
            if new.issuperset(old) and new!=old:
                warnings.append(f'{k[:2]}: complete exported cohort replaces overlapping partial raw cohort; no double counting')
            else:
                warnings.append(f'{k[:2]}: overlapping raw/export variant; kept prior cohort, no double counting')
                continue
        if len({int(q['seed']) for q in x['rows']})!=len(x['rows']):
            warnings.append(f'{k[:2]}: duplicate seeds within exported cohort; excluded')
            continue
        groups[k]=dict(rows=x['rows'],per=x['per'],hist=x['hist'],cms=[x['cm']] if x['cm'] is not None else [])
    records=[];details={};runs=[]
    for (a,c,v),g in groups.items():
        f=pd.DataFrame(g['rows']);s=set(f.seed.astype(int)); rec=dict(model=a,condition=c,n=len(s),seeds=','.join(map(str,sorted(s))),status='Complete' if s==TARGET else 'Partial',evidence=f.artifact.iloc[0],source=f.source.iloc[0],device=str(f.device.iloc[0]),variant=v,checkpoint='seed 42 present' if any(r.get('checkpoint') and r['seed']==42 for r in g['rows']) else 'Not received')
        for m in METRICS:
            vals=pd.to_numeric(f[m],errors='coerce').dropna() if m in f else pd.Series(dtype=float);rec[m+'_mean']=vals.mean();rec[m+'_std']=vals.std(ddof=1)
        records.append(rec);details[(a,c,v)]=g;runs.extend(g['rows'])
    for c,metrics in D_SUMMARY.items():
        if any(r['model']=='D' and r['condition']==c for r in records):continue
        rec=dict(model='D',condition=c,n=3,seeds='not independently checked',status='Summary only',evidence='user-supplied summary.csv text',source='conversation',device='cuda',variant='summary snapshot',checkpoint='Not verified from archive')
        for m,(mean,sd) in metrics.items():rec[m+'_mean']=mean;rec[m+'_std']=sd
        records.append(rec)
    for a,c in CONDITIONS:
        if not any(r['model']==a and slot(a,r['condition'])==c for r in records):
            supplied=[q for q in out['supplied'] if q['model']==a and slot(a,q['condition'])==c]
            log_only=(a,c)==('B','10%')
            records.append(dict(model=a,condition=c,n=0,seeds='',status='Plots only' if supplied else 'Log only' if log_only else 'Missing',
                evidence='supplied PNGs; seed coverage unverified' if supplied else 'seed 42 console log' if log_only else 'Not received',
                source='; '.join(sorted({q['source'].split('!')[0] for q in supplied})),device='',variant='missing',checkpoint='Not received'))
    df=pd.DataFrame(records)
    for m in METRICS:
        for suffix in ('_mean','_std'):
            if m+suffix not in df:df[m+suffix]=np.nan
    df['budget']=[slot(a,c) for a,c in zip(df.model,df.condition)];df['u_protocol']=[u_protocol(a,c) if v!='missing' else 'Not verified' for a,c,v in zip(df.model,df.condition,df.variant)];df['order']=[CONDITIONS.index((a,c)) if (a,c) in CONDITIONS else 99 for a,c in zip(df.model,df.budget)];df=df.sort_values(['order','variant']).reset_index(drop=True);df['display']=df.model+' '+df.condition
    return df,details,pd.DataFrame(runs),warnings


from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
import matplotlib as mpl
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'axes.titleweight':'bold'})
COLORS={'A':'#355b8c','B':'#008e8b','C':'#b86b22','D':'#7449a5','E':'#627180'}

def missing_figure(title,message):
    fig,ax=plt.subplots(figsize=(9,2.0));ax.axis('off');ax.text(.02,.82,title,fontsize=14,weight='bold',transform=ax.transAxes);ax.text(.02,.48,message,fontsize=11,wrap=True,transform=ax.transAxes,color='#566376');fig.tight_layout();return fig

def dataset_plot(out):
    if not out['dataset']:return missing_figure('Fig. 1 — Dataset and protocol overview','MISSING: dataset class counts and prepared split metadata.')
    d=pd.DataFrame(out['dataset']).set_index('class').reindex(CLASSES)
    fig,ax=plt.subplots(figsize=(9,3.5));d[['train','val','test']].plot.bar(ax=ax,color=['#355b8c','#8bb9bc','#d4a765'],width=.75);ax.set_yscale('log');ax.set_ylabel('Wafer count (log scale)');ax.set_xlabel('');ax.tick_params(axis='x',rotation=25);ax.set_title('Dataset class imbalance and shared split');fig.tight_layout();return fig

def main_plot(df):
    base=df[df.budget.isin(['10%','100%'])];fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True)
    for ax,m,title in zip(axes,['macro_f1','balanced_accuracy','rare_macro_f1'],['Macro-F1','Balanced accuracy','Rare-class macro-F1']):
        for i,a in enumerate(NAMES):
            for j,b in enumerate(['10%','100%']):
                g=base[(base.model==a)&(base.budget==b)&base[m+'_mean'].notna()];y=i+(j-.5)*.29
                if len(g)==1:
                    r=g.iloc[0];v=r[m+'_mean'];sd=r.get(m+'_std')
                    ax.barh(y,v,height=.24,color=COLORS[a],alpha=.45 if j==0 else .95,xerr=sd if pd.notna(sd) else None,capsize=2)
                    ax.text(min(v+.025,.99),y,f'{v:.3f} (n={int(r.n)})',va='center',fontsize=8)
                else:ax.text(.02,y,'Missing' if len(g)==0 else 'Variants (see Fig. 7)',va='center',fontsize=8,color='#777')
        ax.set_xlim(0,1.28);ax.set_title(title);ax.set_xlabel('Score');ax.grid(axis='x',alpha=.18)
    axes[0].set_yticks(range(len(NAMES)),[f'{a} {NAMES[a]}' for a in NAMES]);axes[0].invert_yaxis()
    fig.suptitle('Fig. 2 | Provisional model comparison — mean ± sample SD')
    fig.text(.5,.015,'Light = 10%; dark = 100%. U protocols differ (see coverage and Fig. 5); comparisons are descriptive.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.93]);return fig

def perclass_plot(details,df):
    items=[]
    for (a,c,v),g in details.items():
        if not g['per'] or c=='pretrain':continue
        f=pd.DataFrame(g['per']);items.append((f'{a} {c} [{v[:6]}]',f.groupby('class')[['f1','recall']].mean().reindex(CLASSES)))
    if not items:return missing_figure('Fig. 3 — Per-class results','MISSING: per-class metrics.')
    fig,axes=plt.subplots(2,1,figsize=(10,max(4.2,len(items)*.8+1.8)));labels=[x[0] for x in items]
    for ax,m in zip(axes,['f1','recall']):
        vals=np.array([x[1][m] for x in items]);im=ax.imshow(vals,vmin=0,vmax=1,cmap='Blues',aspect='auto');ax.set_xticks(range(9),CLASSES,rotation=20,ha='right');ax.set_yticks(range(len(items)),labels);ax.set_title(m.upper());
        for i in range(len(items)):
            for j in range(9):ax.text(j,i,f'{vals[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if vals[i,j]>.58 else '#142338')
    fig.suptitle('Fig. 3 | Per-class seed means — available groups only');fig.tight_layout();return fig

def confusion_plot(details):
    items=[(f'{a} {c} [{v[:6]}]',np.sum(g['cms'],axis=0)) for (a,c,v),g in details.items() if g['cms']]
    if not items:return missing_figure('Fig. 4 — Confusion matrices','MISSING: confusion counts.')
    n=len(items);cols=2;rows=(n+1)//2;fig,axes=plt.subplots(rows,cols,figsize=(10,3.45*rows),squeeze=False)
    for ax,(title,cm) in zip(axes.flat,items):
        norm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1);ax.imshow(norm,vmin=0,vmax=1,cmap='Blues');ax.set_xticks(range(9),CLASSES,rotation=50,ha='right',fontsize=7);ax.set_yticks(range(9),CLASSES,fontsize=7);ax.set_title(title,fontsize=10)
        for i in range(9):
            for j in range(9):
                if norm[i,j]>=.05:ax.text(j,i,f'{norm[i,j]:.0%}',ha='center',va='center',fontsize=7,color='white' if norm[i,j]>.55 else '#142338')
    for ax in list(axes.flat)[n:]:ax.axis('off')
    fig.suptitle('Fig. 4 | Pooled test predictions, row-normalized');fig.tight_layout();return fig

def learning_plot(details, include_logs=True):
    fig,axes=plt.subplots(1,2,figsize=(10,4));
    for (a,c,v),g in details.items():
        if not g['hist'] or c=='pretrain':continue
        f=pd.DataFrame(g['hist']);label=a+' '+c+' ['+v[:6]+']'
        for ax,m in zip(axes,['val.macro_f1','train.loss']):
            if m not in f:continue
            agg=f.groupby('epoch')[m].agg(['mean','std']);xx=agg.index.to_numpy(float);mu=agg['mean'].to_numpy(float);sd=agg['std'].to_numpy(float);style='--' if '100%' in c else '-';ax.plot(xx,mu,style,label=label,color=COLORS[a]);ax.fill_between(xx,mu-sd,mu+sd,color=COLORS[a],alpha=.10)
    if include_logs and not any(a=='B' and slot(a,c)=='10%' for a,c,v in details):axes[0].plot(range(1,31),B_CURVE,':',color=COLORS['B'],label='B 10% seed 42 log')
    axes[0].set_title('Validation macro-F1');axes[1].set_title('Training loss (objectives differ)')
    for ax in axes:ax.set_xlabel('Epoch');ax.grid(alpha=.18);ax.legend(fontsize=7,loc='best')
    fig.suptitle('Fig. 6 | Learning curves — mean ± SD where available');fig.tight_layout();return fig

def cost_plot(df):
    fig,ax=plt.subplots(figsize=(8,3.5))
    for _,r in df.iterrows():
        if pd.notna(r.get('total_elapsed_seconds_mean')) and pd.notna(r.get('macro_f1_mean')):
            ax.scatter(r.total_elapsed_seconds_mean/60,r.macro_f1_mean,color=COLORS[r.model],s=50);ax.annotate(r.display+' ('+r.device+')',(r.total_elapsed_seconds_mean/60,r.macro_f1_mean),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Mean elapsed minutes per seed (incl. pretrain when recorded)');ax.set_ylabel('Test macro-F1');ax.set_title('Fig. 8 | Recorded compute vs. performance (descriptive only)');ax.set_xlim(left=0);ax.grid(alpha=.2);fig.tight_layout();return fig

def acceptance_plot(details):
    fig,ax=plt.subplots(figsize=(8,3.2));n=0
    for (a,c,v),g in details.items():
        f=pd.DataFrame(g['hist']);m='train.pseudo_label_acceptance'
        if a not in 'BC' or m not in f or not f[m].notna().any():continue
        t=f.groupby('epoch')[m].agg(['mean','std']);x=t.index.to_numpy(float);mu=t['mean'].to_numpy(float);sd=t['std'].to_numpy(float);ax.plot(x,mu,label=a+' '+c,color=COLORS[a]);ax.fill_between(x,mu-sd,mu+sd,alpha=.12,color=COLORS[a]);n+=1
    if not n:plt.close(fig);return missing_figure('Fig. 9 — Pseudo-label diagnostics','MISSING: acceptance histories and class-level pseudo-label diagnostics.')
    ax.set_ylim(0,1.03);ax.set_xlabel('Epoch');ax.set_ylabel('Acceptance rate');ax.set_title('Fig. 9 | Aggregate pseudo-label acceptance (partial)');ax.legend();ax.grid(alpha=.18);fig.tight_layout();return fig

def budget_plot(df):
    fig,ax=plt.subplots(figsize=(8,3.2))
    for a in NAMES:
        for b in ['10%','100%']:
            g=df[(df.model==a)&(df.budget==b)&df.macro_f1_mean.notna()]
            for _,r in g.iterrows():ax.errorbar(int(b[:-1]),r.macro_f1_mean,yerr=r.macro_f1_std if pd.notna(r.macro_f1_std) else None,fmt='o',color=COLORS[a],capsize=3,label=a+' '+r.condition+' ['+str(r.variant)[:6]+']')
    ax.set_xscale('log');ax.set_xticks([10,100],['10%','100%']);ax.set_ylabel('Macro-F1');ax.set_xlabel('Labeled training budget');ax.set_title('Fig. 7 | Available label-budget conditions (descriptive)')
    if ax.get_legend_handles_labels()[0]:ax.legend(ncol=2,fontsize=8)
    ax.grid(alpha=.18);fig.tight_layout();return fig

def ssl_plot(df):
    fig,axes=plt.subplots(1,2,figsize=(9,3.7))
    for ax,metric in zip(axes,['macro_f1','rare_macro_f1']):
        for i,a in enumerate('ABC'):
            g=df[(df.model==a)&(df.budget=='10%')&df[metric+'_mean'].notna()]
            if g.empty:ax.text(i,.06,'Missing',ha='center',fontsize=9)
            for j,(_,r) in enumerate(g.iterrows()):
                offset=(j-(len(g)-1)/2)*.12
                ax.errorbar(i+offset,r[metric+'_mean'],yerr=r[metric+'_std'] if pd.notna(r[metric+'_std']) else None,fmt='o',color=COLORS[a],capsize=4)
        ax.set_xticks(range(3),[NAMES[a]+'\n'+(' / '.join(sorted(set(df[(df.model==a)&(df.budget=='10%')&df[metric+'_mean'].notna()].u_protocol))) or 'Not received') for a in 'ABC']);ax.set_ylim(0,1.04)
        ax.set_ylabel(metric.replace('_',' '));ax.grid(alpha=.2)
    fig.suptitle('Fig. 5 | 10% labeled: supervised baseline vs. SSL (different U protocols; descriptive)')
    fig.tight_layout();return fig

# ---------------------------------------------------------------------------
# Refreshable team report: no training, no manual figure editing.
# ---------------------------------------------------------------------------
import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import textwrap
from datetime import datetime
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parents[1]
OWNERS={'A':'Bao','B':'Susan','C':'Gao','D':'Fred','E':'Owner TBD'}

def coverage_counts(summary):
    complete=summary_only=0
    for a,c in CONDITIONS:
        same=summary[(summary.model==a)&(summary.budget==c)]
        has_data=bool((same.status=='Complete').any())
        complete+=has_data
        summary_only+=not has_data and bool((same.status=='Summary only').any())
    return int(complete),int(summary_only)

def missing_inventory(summary):
    rows=[]
    for a,c in CONDITIONS:
        matches=summary[(summary.model==a)&(summary.budget==c)]
        # A complete variant satisfies the slot. Other variants remain in the
        # summary and figures, but do not create new required missing seeds.
        complete=matches[matches.status=='Complete']
        for _,x in matches.iterrows():
            seeds=set(int(s) for s in str(x.seeds).split(',') if s.isdigit())
            missing=sorted(TARGET-seeds)
            status=x.status
            needed='None for target seed coverage'
            if not complete.empty and status!='Complete':
                missing=[];status='Optional variant';needed='None for target seed coverage'
            elif missing:
                needed='Provide original protocol/history/test metrics for seeds '+', '.join(map(str,missing))
                if status=='Summary only':needed='Provide original three-seed artifacts to verify reported summary'
            if a=='A' and c=='10%' and x.checkpoint!='seed 42 present':
                needed+='; seed-42 best.pt + protocol for Fig. 10'
            if a=='D' and c=='pretrain' and x.checkpoint!='seed 42 present':
                needed+='; seed-42 pretraining best.pt + protocol for Fig. 10'
            if x.evidence=='exported per-seed CSV':needed+='; raw folders preferred for reproducibility'
            if a=='E' and status=='Missing':needed+='; identify seed and labeled budget of earlier log'
            rows.append(dict(owner=OWNERS[a],model=a,condition=x.condition,budget=c,u_protocol=x.u_protocol,variant=str(x.variant)[:16],
                             status=status,n=int(x.n),received_seeds=str(x.seeds),missing_seeds=','.join(map(str,missing)),
                             evidence=x.evidence,source=x.source,needed=needed))
    return pd.DataFrame(rows)

def figure_page(pdf, out, name, fig):
    fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
    pdf.savefig(fig,bbox_inches='tight')
    plt.close(fig)

def text_page(title, lines):
    fig=plt.figure(figsize=(8.3,11.7),facecolor='white')
    fig.text(.07,.95,title,fontsize=17,weight='bold',color='#193450',va='top')
    y=.895
    for line in lines:
        for part in textwrap.wrap(str(line),width=92,break_long_words=True,break_on_hyphens=False) or ['']:
            fig.text(.07,y,part,fontsize=10,va='top',color='#243547')
            y-=.019
        y-=.011
    fig.text(.07,.035,'CS7643 / WM-811K — generated evidence snapshot, not final conclusions',fontsize=8,color='#657585')
    return fig

def table_page(title, table, note=''):
    fig,ax=plt.subplots(figsize=(11.7,max(4,1.7+.34*len(table))))
    ax.axis('off')
    fig.suptitle(title,fontsize=15,weight='bold',y=.97)
    t=ax.table(cellText=table.fillna('—').astype(str).values,colLabels=list(table.columns),
               cellLoc='left',colLoc='left',loc='center')
    t.auto_set_font_size(False);t.set_fontsize(9);t.scale(1,1.5)
    t.auto_set_column_width(col=list(range(len(table.columns))))
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor('#e1e6eb')
        if i==0:cell.set_facecolor('#254764');cell.get_text().set_color('white');cell.get_text().set_weight('bold')
        elif i%2==0:cell.set_facecolor('#f0f4f7')
    if note:fig.text(.04,.045,note,fontsize=9,wrap=True,color='#526375')
    fig.tight_layout(rect=[0,.07,1,.93]);return fig

def metric_text(x,y):
    if pd.isna(x):return 'Missing'
    return f'{100*x:.2f} ± {100*y:.2f}' if pd.notna(y) else f'{100*x:.2f} (SD n/a)'

def image_page(title,path,note):
    img=plt.imread(path)
    fig,ax=plt.subplots(figsize=(8.3,11.7))
    ax.imshow(img);ax.axis('off')
    fig.suptitle(title,fontsize=14,weight='bold')
    fig.text(.06,.04,note,fontsize=9,wrap=True)
    fig.tight_layout(rect=[0,.07,1,.93]);return fig

def extract_checkpoint(folder,ref,dest):
    # Read exact archive members into fixed temporary filenames; never extractall.
    _,source,root,_=ref
    parts=source.split('!')
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(Path(folder)/parts[0]) as first:
        from contextlib import ExitStack
        with ExitStack() as stack:
            z=Archive(first)
            for member in parts[1:]:
                z=Archive(stack.enter_context(zipfile.ZipFile(io.BytesIO(z.read(member)))))
            for name in ('protocol.json','best.pt'):
                member=(root+'/' if root!='.' else '')+name
                with z.open(member) as f,(dest/name).open('wb') as g:shutil.copyfileobj(f,g)
    return dest/'best.pt'

def representation(folder,data_dir,out,scan_result,skip=False):
    if skip:return None,'Not generated: --skip-representation was selected.'
    refs=scan_result['checkpoint_refs']
    groups={a:[x for x in refs if x[0]==a] for a in ('A','D')}
    if not all(groups.values()):
        missing=[a for a in groups if not groups[a]]
        return None,'Missing seed-42 checkpoint + adjacent protocol: '+', '.join(missing)+'.'
    if any(len({x[3] for x in groups[a]})!=1 for a in groups):
        return None,'Multiple checkpoint protocol variants: select a single A 10% and D pretrain cohort before representation.'
    if not (data_dir/'labeled_maps.npy').is_file():
        return None,'Missing prepared dataset for checkpoint inference.'
    try:
        with tempfile.TemporaryDirectory() as tmp:
            a=extract_checkpoint(folder,groups['A'][0],Path(tmp)/'A')
            d=extract_checkpoint(folder,groups['D'][0],Path(tmp)/'D')
            p=subprocess.run([sys.executable,str(ROOT/'scripts/representation.py'),'--supervised',str(a),
                '--simclr',str(d),'--data-dir',str(data_dir),'--output',str(out/'representation'),'--probe'],
                cwd=ROOT,capture_output=True,text=True,check=True)
            (out/'representation_log.txt').write_text(p.stdout+'\n'+p.stderr,encoding='utf8')
        return out/'representation'/'representation_tsne.png','Same held-out IDs; separate exploratory t-SNE projections. Linear probe metrics saved alongside the figure.'
    except Exception as e:
        message=getattr(e,'stderr',None) or str(e)
        (out/'representation_error.txt').write_text(message,encoding='utf8')
        return None,'Representation could not be generated. See representation_error.txt for the exact error.'

def class_diagnostics(details,out):
    rows=[]
    for (a,c,v),g in details.items():
        for h in g['hist']:
            for cls in CLASSES:
                seen=h.get(f'pseudo.seen.{cls}');accepted=h.get(f'pseudo.accepted.{cls}');correct=h.get(f'pseudo.correct.{cls}')
                if any(pd.isna(x) for x in (seen,accepted,correct)):continue
                rows.append(dict(model=a,condition=c,variant=v,seed=h['seed'],epoch=h['epoch'],class_name=cls,
                                 seen=seen,accepted=accepted,correct=correct,acceptance=accepted/seen if seen else np.nan,
                                 accepted_accuracy=correct/accepted if accepted else np.nan))
    if not rows:return []
    f=pd.DataFrame(rows);f.to_csv(out/'pseudo_label_diagnostics.csv',index=False)
    figs=[]
    for (a,c,v),g in f.groupby(['model','condition','variant']):
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for cls,part in g.groupby('class_name'):
            for ax,metric in zip(axes,['acceptance','accepted_accuracy']):
                s=part.groupby('epoch')[metric].mean()
                ax.plot(s.index,s,label=cls);ax.set_ylim(0,1.03);ax.set_title(metric.replace('_',' '));ax.set_xlabel('Epoch')
        axes[1].legend(fontsize=7,ncol=2)
        fig.suptitle(f'Fig. 9 | {a} {c} [{v[:6]}] — controlled-U class-level diagnostics')
        fig.tight_layout()
        figs.append((f'fig9_class_{a}_{v[:10]}',fig))
    return figs


def model_metrics_plot(rows,a):
    metrics=['macro_f1','accuracy','balanced_accuracy','macro_precision','macro_recall','rare_macro_f1']
    data=rows[rows.macro_f1_mean.notna()]
    if data.empty:return missing_figure(f'Model {a} | Test metrics','Missing numerical results. Supplied plots, if any, appear separately.')
    fig,ax=plt.subplots(figsize=(10,max(3.4,1.0+len(metrics)*.52)))
    y=np.arange(len(metrics));width=.72/max(1,len(data))
    for i,(_,r) in enumerate(data.iterrows()):
        values=[r[m+'_mean'] for m in metrics]
        errors=[r[m+'_std'] if pd.notna(r[m+'_std']) else 0 for m in metrics]
        ax.barh(y+(i-(len(data)-1)/2)*width,values,height=width*.92,xerr=errors,
                capsize=2,label=f'{r.condition} [{str(r.variant)[:6]}], n={r.n} ({r.status})',alpha=.82)
    ax.set_yticks(y,[m.replace('_',' ') for m in metrics]);ax.invert_yaxis()
    ax.set_xlim(0,1.08);ax.set_xlabel('Score');ax.grid(axis='x',alpha=.2);ax.legend(fontsize=8)
    ax.set_title(f'Model {a} — {NAMES[a]} | Test means ± sample SD (where available)')
    fig.tight_layout();return fig

def individual_curves(g,a,c,v):
    frame=pd.DataFrame(g['hist'])
    keys=['train.contrastive_loss'] if c=='pretrain' else ['train.loss','val.macro_f1','val.accuracy','val.balanced_accuracy','train.pseudo_label_acceptance']
    keys=[k for k in keys if k in frame and frame[k].notna().any()]
    if not keys:return missing_figure(f'Model {a} | {c} [{v[:6]}]','Missing learning history.')
    cols=min(3,len(keys));rows=(len(keys)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(4.3*cols,3.2*rows),squeeze=False)
    for ax,key in zip(axes.flat,keys):
        for seed,part in frame.groupby('seed'):
            part=part.sort_values('epoch')
            ax.plot(part.epoch,part[key],label=f'Seed {seed}',alpha=.65,lw=1)
        agg=frame.groupby('epoch')[key].agg(['mean','std'])
        x=agg.index.to_numpy(float);mu=agg['mean'].to_numpy(float);sd=agg['std'].to_numpy(float)
        ax.plot(x,mu,color='black',lw=1.8,label='Mean')
        ax.fill_between(x,mu-sd,mu+sd,color='gray',alpha=.15)
        ax.set_title(key.replace('_',' '));ax.set_xlabel('Epoch');ax.grid(alpha=.2)
        if key!='train.loss' and key!='train.contrastive_loss':ax.set_ylim(0,1.04)
    for ax in list(axes.flat)[len(keys):]:ax.axis('off')
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f'Model {a} — {NAMES[a]} | {c} [{v[:6]}] | Per-seed curves and mean ± SD')
    fig.tight_layout();return fig

def individual_classes(g,a,c,v):
    if not g['per']:return missing_figure(f'Model {a} | {c} [{v[:6]}]','Missing per-class metrics.')
    f=pd.DataFrame(g['per'])
    fig,axes=plt.subplots(1,3,figsize=(13,5),sharey=True)
    y=np.arange(9)
    for ax,m in zip(axes,['precision','recall','f1']):
        agg=f.groupby('class')[m].agg(['mean','std']).reindex(CLASSES)
        ax.barh(y,agg['mean'],xerr=agg['std'].fillna(0),color=COLORS[a],capsize=3,alpha=.82)
        for _,part in f.groupby('seed'):
            ax.scatter(part.set_index('class')[m].reindex(CLASSES),y,s=12,color='#263440',zorder=3)
        ax.set_xlim(0,1.05);ax.set_title(m.upper());ax.grid(axis='x',alpha=.18)
    axes[0].set_yticks(y,CLASSES);axes[0].invert_yaxis()
    fig.suptitle(f'Model {a} — {NAMES[a]} | {c} [{v[:6]}] | Per-class means ± SD (n≥2); dots = seeds')
    fig.tight_layout();return fig

def model_confusion(g,a,c,v):
    if not g['cms']:return missing_figure(f'Model {a} | {c} [{v[:6]}]','Missing confusion counts.')
    cm=np.sum(g['cms'],axis=0)
    fig,ax=plt.subplots(figsize=(7,6))
    norm=cm/np.maximum(cm.sum(axis=1,keepdims=True),1)
    im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
    ax.set_xticks(range(9),CLASSES,rotation=45,ha='right');ax.set_yticks(range(9),CLASSES)
    ax.set_xlabel('Predicted class');ax.set_ylabel('True class')
    for i in range(9):
        for j in range(9):
            if norm[i,j]>=.01:ax.text(j,i,f'{norm[i,j]:.0%}',ha='center',va='center',fontsize=9,color='white' if norm[i,j]>.55 else '#142338')
    fig.colorbar(im,ax=ax,fraction=.045,pad=.04)
    ax.set_title(f'Model {a} — {NAMES[a]} | {c} [{v[:6]}]\nPooled test predictions, row-normalized')
    fig.tight_layout();return fig

def supplied_plot_pages(items,folder,a):
    # Preserve the actual images; no values or seed counts are inferred from pixels.
    seen=set();pages=[]
    for item in items:
        digest=hashlib.sha256(item['data']).hexdigest()
        if digest in seen:continue
        seen.add(digest)
        path=folder/f'supplied_{a}_{digest[:12]}.png'
        path.write_bytes(item['data'])
        try:img=plt.imread(path)
        except Exception:continue
        pages.append((item,img))
    for start in range(0,len(pages),4):
        batch=pages[start:start+4];n=len(batch)
        fig,axes=plt.subplots((n+1)//2,2,figsize=(12,5*((n+1)//2)),squeeze=False)
        for ax,(item,img) in zip(axes.flat,batch):
            ax.imshow(img);ax.axis('off')
            ax.set_title(item['condition']+' | '+item['kind'].replace('_',' '),fontsize=9)
        for ax in list(axes.flat)[n:]:ax.axis('off')
        fig.suptitle(f'Model {a} — supplied teammate plots (seed coverage not inferred)')
        fig.tight_layout()
        yield f'supplied_page_{start//4+1:02}',fig

def write_model_reports(master,out,summary,details,scan_result):
    for a in NAMES:
        directory=out/'models'/f'model_{a}';directory.mkdir(parents=True,exist_ok=True)
        rows=summary[summary.model==a].copy()
        rows.to_csv(directory/'summary.csv',index=False)
        model_details={key:g for key,g in details.items() if key[0]==a}
        raw_plots=[x for x in scan_result['supplied'] if x['model']==a]
        # Scope provenance to this model. Original plot filenames are not numerical evidence.
        pd.DataFrame([{k:v for k,v in x.items() if k!='data'} for x in raw_plots],
                     columns=['model','condition','kind','source']).to_csv(directory/'supplied_plot_sources.csv',index=False)
        with PdfPages(directory/f'Model_{a}_Report.pdf') as pdf:
            def emit(name,fig):
                master.savefig(fig,bbox_inches='tight')
                figure_page(pdf,directory,name,fig)
            cover=rows[['budget','u_protocol','status','n','seeds','variant']].copy()
            cover['variant']=cover.variant.str[:10]
            emit('coverage',table_page(f'Model {a} — {NAMES[a]} | Experiment coverage',cover,
                                        'Seed counts come from artifacts or explicitly labeled historical summaries, not supplied PNGs.'))
            emit('test_metrics',model_metrics_plot(rows,a))
            for (model,c,v),g in model_details.items():
                tag=re.sub(r'[^a-zA-Z0-9]+','_',c)+'_'+v[:10]
                emit('learning_'+tag,individual_curves(g,a,c,v))
                if c!='pretrain':
                    emit('per_class_'+tag,individual_classes(g,a,c,v))
                    emit('confusion_'+tag,model_confusion(g,a,c,v))
            if not model_details and not raw_plots:
                emit('missing_figures',missing_figure(f'Model {a} — {NAMES[a]}','Missing original histories, per-class metrics and confusion counts.'))
            for name,fig in supplied_plot_pages(raw_plots,directory,a):
                emit(name,fig)


def main(argv=None):
    p=argparse.ArgumentParser(description='Build a refreshable PDF and figures from team archives; never trains.')
    p.add_argument('--team-results',type=Path,default=ROOT/'team_results')
    p.add_argument('--data-dir',type=Path,default=ROOT/'data/processed')
    p.add_argument('--output',type=Path,default=ROOT/'reports/team_report')
    p.add_argument('--audit-only',action='store_true',help='Read ZIPs and print coverage without generating figures')
    p.add_argument('--skip-representation',action='store_true',help='Skip optional checkpoint inference / linear probe')
    args=p.parse_args(argv)
    folder=args.team_results.resolve()
    if not folder.is_dir():p.error(f'Create {folder} and place teammate ZIPs there.')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out=output/'snapshots'/stamp;out.mkdir(parents=True)
    scan_result=load(folder, ROOT/'paper/data/evidence/core')
    routing=pd.DataFrame([{k:x['row'].get(k) for k in ('source','run_path','model','condition','seed','label_fraction','unlabeled_source','prior_mode','variant')} for x in scan_result['raw']],columns=['source','run_path','model','condition','seed','label_fraction','unlabeled_source','prior_mode','variant'])
    routing['backbone']=[x['row'].get('backbone') for x in scan_result['raw']]
    routing['included']= [report_condition(a,c) and not (a=='A' and b=='resnet10') for a,c,b in zip(routing.model,routing.condition,routing.backbone)]
    routing.to_csv(out/'run_routing.csv',index=False)
    pd.DataFrame(scan_result['archive_audit'],columns=['archive','status','protocol_files','raw_runs','export_groups','supplied_plots']).to_csv(out/'archive_audit.csv',index=False)
    for item in scan_result['archive_audit']:
        print(f"{item['archive']}: {item['status']}; raw runs={item['raw_runs']}, export groups={item['export_groups']}, plots={item['supplied_plots']}")
    summary,details,runs,warnings=summarize(scan_result)
    inventory=missing_inventory(summary)
    if args.audit_only:
        complete,summary_only=coverage_counts(summary)
        print(f'Complete experiment groups: {complete}/{len(CONDITIONS)}; summary only: {summary_only}')
        print('\nParsed SSL run routing:')
        print(routing[routing.model.isin(['B','C'])][['source','seed','label_fraction','unlabeled_source','prior_mode','condition','included']].to_string(index=False))
        print(inventory[['model','budget','u_protocol','status','received_seeds','missing_seeds']].to_string(index=False))
        for message in scan_result['errors']+warnings:print('WARNING:',message)
        return out
    inventory.to_csv(out/'experiment_inventory.csv',index=False)
    summary.to_csv(out/'summary.csv',index=False)
    runs.to_csv(out/'per_seed_runs.csv',index=False)
    LOGS.to_csv(out/'historical_console_logs.csv',index=False)
    per=[];history=[]
    for (a,c,v),g in details.items():
        per.extend(dict(x,variant=v) for x in g['per'])
        history.extend(dict(x,variant=v) for x in g['hist'])
    pd.DataFrame(per).to_csv(out/'per_class_runs.csv',index=False)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    if (args.data_dir/'labeled_maps.npy').is_file():
        try:
            dataset_overview(args.data_dir,out)
            scan_result['dataset']=pd.read_csv(out/'dataset_class_counts.csv').to_dict('records')
        except Exception as e: warnings.append(f'Prepared dataset overview failed: {e}')
    if scan_result['dataset']:
        pd.DataFrame(scan_result['dataset']).to_csv(out/'dataset_class_counts.csv',index=False)
    rep,rep_note=representation(folder,args.data_dir.resolve(),out,scan_result,args.skip_representation)
    warning_lines=scan_result['errors']+warnings
    for (a,c,v),g in details.items():
        if not all(q.get('fingerprinted') is True or str(q.get('fingerprinted')).lower()=='true' for q in g['rows']):
            warning_lines.append(f'{a} {c} [{v[:10]}]: legacy/unknown dataset identity; do not treat as a verified matched comparison.')
    if len(summary[(summary.model=='D')&(summary.condition=='100%')])>0:
        for _,x in summary[(summary.model=='D')&(summary.condition=='100%')].iterrows():
            exposure=x.get('labeled_samples_seen_mean')
            if pd.notna(exposure):warning_lines.append(f'D 100% [{str(x.variant)[:10]}]: {exposure:,.0f} labeled sample exposures per seed; compare against fixed-step schedule before making claims.')
    warning_lines.extend(['The same test set is reused across training seeds; seed SD is not a confidence interval.',
        'Distinct protocol variants are not pooled. Hardware, unlabeled-source and training schedule differences confound descriptive comparisons.',
        'Real U and matched controlled U are accepted for 10% SSL. Their protocol differences are reported, not treated as missing data. 100% SSL generally uses real U. DINOv2 is outside the final report scope; Dual-Head is a prototype.',
        'Summary-only D values and historical console logs are not original per-seed artifacts; raw archives supersede the D snapshot.',
        'Supplied plot images are included as illustrations only. A plots-only ZIP cannot establish seeds, mean/SD or numerical comparisons.'])
    (out/'warnings.txt').write_text('\n'.join(warning_lines)+'\n',encoding='utf8')
    # Report progress derives from current input rather than a hard-coded snapshot.
    complete,summary_only=coverage_counts(summary)
    pdf_path=out/'Team_Report.pdf'
    with PdfPages(pdf_path) as pdf:
        fig=text_page('WM-811K | Team experiment report',[
            'Generated: '+datetime.now().isoformat(timespec='seconds'),
            'Research question: Does unlabeled wafer data improve rare-defect classification at a fixed labeled budget under the observed training protocols?',
            f'Complete experiment groups: {complete}/{len(CONDITIONS)}. Each model/budget slot requires three seeds in one artifact-backed group; {summary_only} additional slots have summary-only evidence.',
            'Real U and matched controlled U are accepted and labeled separately. Protocol differences limit attribution of performance differences.',
            'Target seeds: 42, 123, 456. Missing means not received or not verifiable, not necessarily not trained.',
            'Input archives: '+(', '.join(q['archive'] for q in scan_result['archive_audit'] if '!' not in q['archive']) or 'None'),
            'Read the experiment inventory for exact missing seeds and owner actions. No blank metric is imputed.',
            'This is a preliminary descriptive report. Verify shared split hashes, label budgets, compute schedules and U pool sizes before making comparative or causal claims.',
            'Fig. 10: '+rep_note,
            'Full provenance, warning messages, CSVs and individual PNG/PDF figures are in the same snapshot folder.'])
        pdf.savefig(fig);plt.close(fig)
        display_table=inventory[['owner','model','budget','u_protocol','status','received_seeds','missing_seeds']].rename(columns={'received_seeds':'Received','missing_seeds':'Missing'})
        for start in range(0,len(display_table),18):
            fig=table_page('Experiment coverage — missing seeds by model',display_table.iloc[start:start+18], 'Complete means target seed coverage, not proof all protocols are comparable.')
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        mt=summary[['model','condition','n','status']].copy()
        mt['variant']=summary.variant.str[:10]
        for metric in ('macro_f1','balanced_accuracy','accuracy','rare_macro_f1','macro_precision','macro_recall'):
            mt[metric]=[metric_text(x,y) for x,y in zip(summary[metric+'_mean'],summary[metric+'_std'])]
        mt.to_csv(out/'metric_table.csv',index=False)
        for start in range(0,len(mt),15):
            fig=table_page('Test performance — percentages, mean ± sample SD',mt.iloc[start:start+15],'Pretrain has no classifier metrics. Partial or summary-only evidence is labeled.')
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        if (out/'dataset_samples.png').is_file():
            figure_page(pdf,out,'fig1_dataset',image_page('Fig. 1 | Shared dataset and protocol',out/'dataset_samples.png','Representative training maps; split counts and controlled/real U protocol are on the next page.'))
        figure_page(pdf,out,'fig1_counts',dataset_plot(scan_result))
        if (out/'dataset_protocol.png').is_file():
            fig=image_page('Fig. 1 | Data split and training protocol',out/'dataset_protocol.png','Validation selects checkpoints; the held-out test set is not used for model selection.')
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
        for name,make in [
            ('fig2_comparison',lambda:main_plot(summary)),('fig3_perclass',lambda:perclass_plot(details,summary)),
            ('fig4_confusion',lambda:confusion_plot(details)),('fig5_ssl_comparison',lambda:ssl_plot(summary)),
            ('fig6_learning',lambda:learning_plot(details)),('fig7_budget',lambda:budget_plot(summary)),
            ('fig8_compute',lambda:cost_plot(summary)),('fig9_acceptance',lambda:acceptance_plot(details))]:
            figure_page(pdf,out,name,make())
        for name,fig in class_diagnostics(details,out):figure_page(pdf,out,name,fig)
        fig=image_page('Fig. 10 | Representation analysis',rep,rep_note) if rep and rep.is_file() else missing_figure('Fig. 10 — Representation analysis',rep_note)
        figure_page(pdf,out,'fig10_representation',fig)
        if scan_result['qualitative']:
            q=out/'qualitative_source.png';q.write_bytes(scan_result['qualitative'])
            fig=image_page('Appendix | Supplied FixMatch wafer predictions',q,'Qualitative seed-42 example from teammate archive; not an aggregate metric. Source: '+scan_result['qualitative_source'])
        else:fig=missing_figure('Appendix — qualitative wafer examples','Missing: supplied prediction figure. Use fixed held-out IDs and seed 42.')
        figure_page(pdf,out,'appendix_wafer_predictions',fig)
        from resnet10_control import analysis as analyze_control
        control_fig, control_note = analyze_control(scan_result, details, folder, ROOT/'paper/data/evidence/supplemental', out, load)
        if control_fig is not None:
            figure_page(pdf,out,'resnet10_control',control_fig)
            pdf.savefig(text_page('Supplemental control — interpretation',[control_note]));plt.close('all')
        write_model_reports(pdf,out,summary,details,scan_result)
        # Dynamic owner handoff, never stale prose copied from the old PDF.
        handoff=[f"{q.owner} / {q.model} {q.condition} [{q.variant}]: {q.needed}" for q in inventory.itertuples() if q.needed!='None for target seed coverage']
        if not handoff:handoff=['All planned seed groups are present. Verify warnings and remaining figure-specific artifacts.']
        for start in range(0,len(handoff),10):
            fig=text_page('Team handoff — remaining evidence',handoff[start:start+10]);pdf.savefig(fig);plt.close(fig)
        for start in range(0,len(warning_lines),8):
            fig=text_page('Protocol and provenance warnings',warning_lines[start:start+8]);pdf.savefig(fig);plt.close(fig)
    # Preserve every snapshot; atomically publish the new PDF only after success.
    tmp=output/'Team_Report.tmp.pdf';shutil.copy2(pdf_path,tmp);tmp.replace(output/'Team_Report.pdf')
    # Replace only the generated stable model folder, keeping the historical snapshots.
    if (out/'models').exists():
        staging=output/'models_refresh_tmp'
        if staging.exists():shutil.rmtree(staging)
        shutil.copytree(out/'models',staging)
        if (output/'models').exists():shutil.rmtree(output/'models')
        staging.replace(output/'models')
    shutil.copy2(out/'archive_audit.csv',output/'archive_audit.csv')
    shutil.copy2(out/'run_routing.csv',output/'run_routing.csv')
    shutil.copy2(out/'warnings.txt',output/'warnings.txt')
    shutil.copy2(out/'experiment_inventory.csv',output/'experiment_inventory.csv')
    (output/'latest.txt').write_text(str(out.relative_to(output))+'\n',encoding='utf8')
    print(f'Wrote report: {output/"Team_Report.pdf"}')
    print(f'Full snapshot: {out}')
    print(f'Complete experiment groups: {complete}/{len(CONDITIONS)}; summary only: {summary_only}')
    return out

if __name__=='__main__':
    main()
