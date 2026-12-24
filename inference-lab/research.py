"""Experimental protocol for comparing models trained on different simulations.

`fit` trains models and never reads a test split. `analyse` calibrates and evaluates
them. Both depend only on their arguments, so an exported study can be repeated.
Research use only. Nothing here is a clinical validation. See docs/BIL-004.md.
"""
import io,os
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata,spearmanr
import datasets
from engines import postprocess
from spectral import features,network,optics,xgb

protocol=dict(
    version=1,
    split=dict(seed='BIL-004',shares=[.6,.1,.15,.15]),
    members=5,
    tree=dict(max_depth=3,eta=.03,subsample=.8,rounds=2000,patience=50),
    mlp=dict(learning_rate=.004,batch=256,steps=3000,check=100),
    interval=.9,
    detector=dict(neighbours=10,quantile=.95),
    bootstrap=dict(resamples=1000,confidence=.95,seed=4),
    noise=[0,.001,.003,.01,.03,.1],
    # Analytic simulator only. Trained ranges are recorded with the results
    sweeps=dict(depth=[.1,.2,.35,.6,.9,1.3,1.6,2,2.5],power=[-1,-.7,-.45,-.2,.05,.3,.6],absorption=[.5,.7,.85,1,1.15,1.3,1.5,2]))
families=('tree','mlp')
maximum=20000

def prepare(x):
    """Features of spectra that noise or gains may have pushed above 1. Features ignore a common factor."""
    return features(x/np.maximum(x.max(1,keepdims=True),1))

# Models

def fit_tree(f,y,a,b,seed,p):
    params=dict(max_depth=p['max_depth'],eta=p['eta'],subsample=p['subsample'],nthread=1,seed=seed,objective='reg:squarederror',eval_metric='mae')
    m=xgb.train(params,xgb.DMatrix(f,label=y),p['rounds'],evals=[(xgb.DMatrix(a,label=b),'validation')],early_stopping_rounds=p['patience'],verbose_eval=False)
    return bytes(m[:m.best_iteration+1].save_raw('ubj'))

def fit_mlp(f,y,a,b,seed,p):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    # Fitted on the training split alone. Simulated bands can differ by less than 1%
    mean,scale=f.mean(0),np.maximum(f.std(0),1e-6)
    t,v=(torch.from_numpy(((z-mean)/scale).astype('f')) for z in (f,a))
    u,w=(torch.from_numpy(z.astype('f')[:,None]) for z in (y,b))
    m=network()
    opt=torch.optim.Adam(m.parameters(),lr=p['learning_rate'])
    best=float('inf')
    for step in range(1,p['steps']+1):
        i=torch.randint(len(t),(p['batch'],))
        loss=(m(t[i])-u[i]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%p['check']==0:
            with torch.no_grad():
                score=(m(v)-w).abs().mean().item()
            if score<best:
                best=score
                out=io.BytesIO()
                torch.save(dict(state=m.state_dict(),mean=torch.from_numpy(mean),scale=torch.from_numpy(scale)),out)
    return out.getvalue()

def load(family,data):
    """Rebuild one member from its stored bytes, as a function from features to raw predictions."""
    if family=='tree':
        m=xgb.Booster(params={'nthread':1})
        m.load_model(bytearray(data))
        return lambda f:m.inplace_predict(f).reshape(-1,1)
    saved=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
    m=network()
    m.load_state_dict(saved['state'])
    m.eval()
    def run(f):
        with torch.inference_mode():
            return m((torch.from_numpy(f)-saved['mean'])/saved['scale']).numpy()
    return run

def predict(members,f):
    """Mean and standard deviation of the predictions of an ensemble, each limited to [0,1]."""
    p=np.hstack([postprocess(run(f),len(f)) for run in members]).astype('f8')
    return p.mean(1),p.std(1)

# Leakage

def check(train,external,p):
    """Split every training source. Raise if a sample could be on both sides of the evaluation."""
    if not train:
        raise ValueError('Choose at least one training source')
    if len({d.name for d in [*train,*external]})!=len(train)+len(external):
        raise ValueError('Each dataset can be used only once')
    for d in [*train,*external]:
        if len(d.x)>maximum:
            raise ValueError(f'{d.name} has more than {maximum} spectra')
    for d in train:
        if not d.labeled:
            raise ValueError(f'{d.name} has no saturation labels, so it cannot train a model')
    identity=datasets.link([*train,*external])
    known=np.unique(np.concatenate(identity[:len(train)]))
    for d,i in zip(external,identity[len(train):]):
        shared=int(np.isin(i,known).sum())
        if shared:
            raise ValueError(f'Data leakage: {shared} of {len(i)} spectra in {d.name} come from samples that are also in a training source')
    found={}
    for d,i in zip(train,identity):
        part=datasets.split(i,p['split']['seed'],p['split']['shares'])
        counts=np.bincount(part,minlength=4)
        if counts.min()<30:
            raise ValueError(f'{d.name} is too small. Its smallest part has {counts.min()} spectra, and 30 are needed')
        found[d.name]=dict(part=part,identity=i)
    return found

def assigned(train,external,p,splits):
    """The frozen splits, or new ones. Frozen ones have to match the data and the protocol."""
    found=check(train,external,p)
    if splits is None:
        return found
    if splits.keys()!=found.keys() or any(not np.array_equal(splits[n][k],found[n][k]) for n in found for k in ('part','identity')):
        raise ValueError('The frozen splits do not belong to these data and this protocol')
    return splits

def fit(train,external,p=protocol,splits=None):
    """Train every family on every source. Returns {(source, family): [member contents]}."""
    splits=assigned(train,external,p,splits)
    made={}
    for d in train:
        part=splits[d.name]['part']
        # Only these two parts are visible here
        f,a=(prepare(d.x[part==k]) for k in (0,1))
        y,b=(d.y[part==k] for k in (0,1))
        for family,method in zip(families,(fit_tree,fit_mlp)):
            made[d.name,family]=[method(f,y,a,b,seed,p[family]) for seed in range(p['members'])]
    return made

# Evaluation

class Detector:
    """Distance to the training spectra, with a threshold from spectra that were not trained on."""
    def __init__(self,training,calibration,p=protocol['detector']):
        self.scale=np.maximum(training.std(0),1e-6)
        self.neighbours=p['neighbours']
        self.tree=cKDTree(training/self.scale)
        self.threshold=float(np.quantile(self.score(calibration),p['quantile'],method='higher'))
    def score(self,f):
        # Threads do not change the distances. This search takes most of the time of an image analysis
        return self.tree.query(f/self.scale,k=self.neighbours,workers=min(4,os.cpu_count() or 1))[0].mean(1)
    def outside(self,f):
        return self.score(f)>self.threshold

def quantile(scores,coverage):
    """Finite-sample split conformal quantile."""
    n=len(scores)
    return float(np.sort(scores)[min(int(np.ceil((n+1)*coverage)),n)-1])

class Model:
    """An ensemble with everything that is learned after training, from the calibration split."""
    def __init__(self,contents,family,calibration,y,p):
        self.members=[load(family,c) for c in contents]
        centre,spread=predict(self.members,calibration)
        self.floor=float(max(spread.mean(),1e-6))
        self.constant=quantile(abs(centre-y),p['interval'])
        self.scaled=quantile(abs(centre-y)/(spread+self.floor),p['interval'])

def resample(values,identity,p):
    """Percentile intervals for the mean of each column of values, resampling whole samples."""
    _,back=np.unique(identity,return_inverse=True)
    sizes=np.bincount(back.ravel())
    sums=np.column_stack([np.bincount(back.ravel(),v) for v in values.T])
    draw=np.random.default_rng(p['seed'])
    means=[]
    for _ in range(p['resamples']):
        w=draw.multinomial(len(sizes),np.full(len(sizes),1/len(sizes)))
        means.append(w@sums/(w@sizes))
    tail=(1-p['confidence'])/2
    return np.quantile(means,[tail,1-tail],axis=0).T.tolist()

def errors(centre,spread,y,model):
    """The measures that every comparison reports."""
    r=centre-y
    half=model.scaled*(spread+model.floor)
    return dict(n=len(y),mae=float(abs(r).mean()),rmse=float(np.sqrt((r**2).mean())),bias=float(r.mean()),coverage=float((abs(r)<=model.constant).mean()),coverage_scaled=float((abs(r)<=half).mean()))

def evaluate(model,detector,x,y,identity,constant,p):
    """Full description of a model on one set of spectra. Without labels, only what they allow."""
    f=prepare(x)
    centre,spread=predict(model.members,f)
    outside=detector.outside(f)
    half=model.scaled*(spread+model.floor)
    result=dict(n=len(x),outside=float(outside.mean()),spread=float(spread.mean()),width=2*model.constant,width_scaled=float(2*half.mean()))
    if y is None:
        return result
    r=centre-y
    gain=abs(constant-y)-abs(r)
    mae_ci,bias_ci,gain_ci=resample(np.column_stack([abs(r),r,gain]),identity,p['bootstrap'])
    variance=float(((y-y.mean())**2).mean())
    order=np.argsort(spread,kind='stable')[:max(1,len(r)//2)]
    result.update(errors(centre,spread,y,model),mae_ci=mae_ci,bias_ci=bias_ci,
        baseline_mae=float(abs(constant-y).mean()),gain=float(gain.mean()),gain_ci=gain_ci,
        r2=float(1-(r**2).mean()/variance) if variance>0 else None,
        residual_sd=float(r.std()),residual_quantiles=dict(zip(('p05','p25','p50','p75','p95'),np.quantile(r,[.05,.25,.5,.75,.95]).tolist())),
        largest=float(abs(r).max()),histogram=np.histogram(r,np.linspace(-1,1,41))[0].tolist(),
        # Whether disagreement between members points at larger errors
        spread_rank=rank(spread,abs(r))[0],mae_low_spread=float(abs(r)[order].mean()),
        mae_inside=float(abs(r)[~outside].mean()) if (~outside).any() else None,mae_outside=float(abs(r)[outside].mean()) if outside.any() else None)
    return result

def rank(a,b):
    """Spearman correlation and its p-value, or None where one side is constant."""
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:
        return None,None
    found=spearmanr(a,b)
    return float(found.statistic),float(found.pvalue)

def separation(inside,outside):
    """Probability that a spectrum of the second set scores higher than one of the first (AUROC)."""
    ranks=rankdata(np.concatenate([inside,outside]))
    n,m=len(inside),len(outside)
    return float((ranks[n:].sum()-m*(m+1)/2)/(n*m))

def strata(d,rows,r):
    """Error by quartile of each recorded parameter, and of the label itself."""
    found=[]
    for name,values in {'sto2':d.y,**d.parameters}.items():
        v=values[rows]
        edges=np.quantile(v,[0,.25,.5,.75,1])
        if len(np.unique(edges))<5:
            continue
        q=np.searchsorted(edges[1:-1],v,side='right')
        rho,p=rank(v,abs(r))
        found.append(dict(parameter=name,edges=edges.tolist(),n=np.bincount(q,minlength=4).tolist(),mae=[float(abs(r[q==i]).mean()) for i in range(4)],bias=[float(r[q==i].mean()) for i in range(4)],rank=rho,p=p))
    return found

def noisy(x,level,seed):
    """Independent multiplicative Gaussian noise on every band."""
    return np.maximum(x*(1+level*np.random.default_rng(seed).normal(size=x.shape)),x*1e-3)

def analyse(models,train,external,p=protocol,splits=None):
    """Calibrate and evaluate trained models. Returns results that contain only plain numbers and names."""
    splits=assigned(train,external,p,splits)
    out=dict(sources=[],evaluations=[],detection=[],noise=[],sweeps=[],strata=[])
    for d in train:
        part,identity=splits[d.name]['part'],splits[d.name]['identity']
        rows=[part==k for k in range(4)]
        f=[prepare(d.x[r]) for r in rows]
        detector=Detector(f[0],f[2],p['detector'])
        constant=float(np.median(d.y[rows[0]]))
        own=detector.score(f[3])
        out['sources'].append(dict(name=d.name,spectra=len(d.x),samples=len(np.unique(identity)),parts=dict(zip(datasets.parts,(int(r.sum()) for r in rows))),constant=constant,threshold=detector.threshold))
        targets=[]
        for t in train:
            r=splits[t.name]['part']==3
            targets.append(dict(target=t.name,part='test',matched=False,x=t.x[r],y=t.y[r],identity=splits[t.name]['identity'][r]))
            if t is not d:
                # Unlabeled training spectra of both sides only
                match=d.x[rows[0]].mean(0)/t.x[splits[t.name]['part']==0].mean(0)
                targets.append({**targets[-1],'matched':True,'x':t.x[r]*match})
        for t in external:
            targets.append(dict(target=t.name,part='external',matched=False,x=t.x,y=t.y if t.labeled else None,identity=t.group))
        for t in targets:
            score=detector.score(prepare(t['x']))
            out['detection'].append(dict(source=d.name,target=t['target'],part=t['part'],matched=t['matched'],outside=float((score>detector.threshold).mean()),auroc=None if t['target']==d.name else separation(own,score)))
        for family in families:
            model=Model(models[d.name,family],family,f[2],d.y[rows[2]],p)
            tag=dict(source=d.name,family=family)
            for t in targets:
                out['evaluations'].append({**tag,**{k:t[k] for k in ('target','part','matched')},**evaluate(model,detector,t['x'],t['y'],t['identity'],constant,p)})
            x,y=d.x[rows[3]],d.y[rows[3]]
            def measure(z):
                g=prepare(z)
                return dict(**errors(*predict(model.members,g),y,model),outside=float(detector.outside(g).mean()))
            seed=datasets.group(d.name)
            out['noise'].append(dict(**tag,levels=list(p['noise']),results=[measure(noisy(x,level,[seed,i])) for i,level in enumerate(p['noise'])]))
            centre,_=predict(model.members,f[3])
            out['strata']+=[{**tag,**s} for s in strata(d,rows[3],centre-y)]
            if d.name==datasets.generated:
                fixed={k:d.parameters[k][rows[3],None] for k in ('depth','amplitude','power')}
                grain=np.random.default_rng(seed).normal(0,.003,x.shape)
                for name,values in p['sweeps'].items():
                    trained=[1,1] if name=='absorption' else [float(d.parameters[name].min()),float(d.parameters[name].max())]
                    swept=[measure(np.clip(optics(y[:,None],**{**fixed,name:v})+grain,.001,1)) for v in values]
                    out['sweeps'].append(dict(**tag,parameter=name,trained=trained,values=list(values),results=swept))
    out['findings']=findings(out,p)
    return out

labels={'tree':'XGBoost','mlp':'MLP'}

def findings(out,p):
    """Conclusions by fixed rules. Each one names its numbers and says whether they support it."""
    found=[]
    def add(topic,supported,text):
        found.append(dict(topic=topic,supported=bool(supported),text=text))
    rows=[e for e in out['evaluations'] if 'mae' in e]
    own={(e['source'],e['family']):e for e in rows if e['source']==e['target']}
    parts={s['name']:s['parts'] for s in out['sources']}
    interval=lambda v:f'{v[0]:.4f} to {v[1]:.4f}'
    for (s,family),e in own.items():
        who=f'{labels[family]} trained on {s}'
        add('Accuracy',e['gain_ci'][0]>0,f"{who} beats a constant on its own test split. MAE {e['mae']:.4f} against {e['baseline_mae']:.4f}, improvement {interval(e['gain_ci'])}, n={e['n']}")
        # Both the test and the calibration split are finite
        level=p['interval']
        margin=1.96*np.sqrt(level*(1-level)*(1/e['n']+1/parts[s]['calibration']))
        add('Uncertainty',abs(e['coverage']-level)<=margin,f"Intervals of {who} cover {level:.0%} ± {margin:.1%} of its own test split. Observed {e['coverage']:.1%} at width {e['width']:.3f}")
        add('Uncertainty',e['spread_rank'] is not None and e['spread_rank']>.2,f"Disagreement between the members of {who} indicates larger errors. Rank correlation {e['spread_rank'] or 0:.3f}, threshold 0.2")
        for t in rows:
            if (t['source'],t['family'])==(s,family) and t is not e:
                where=t['target']+(' with matched band means' if t['matched'] else '')
                add('Transfer',t['gain_ci'][0]>0,f"{who} beats the same constant on {where}. MAE {t['mae']:.4f} against {t['baseline_mae']:.4f}, improvement {interval(t['gain_ci'])}, coverage {t['coverage']:.1%}, outside training range {t['outside']:.1%}")
        if e['gain_ci'][0]<=0:
            # Stability means nothing for a model that has learned nothing
            continue
        noise=next(n for n in out['noise'] if (n['source'],n['family'])==(s,family))
        base=noise['results'][0]['mae']
        held=[l for l,r in zip(noise['levels'],noise['results']) if all(q['mae']<=1.1*base for q in noise['results'][:noise['levels'].index(l)+1])]
        add('Noise',max(held)>=.01,f"{who} keeps its MAE within 10% under 1% band noise. The largest tested level that it tolerates is {max(held):.1%}")
        mine=[t for t in out['strata'] if (t['source'],t['family'])==(s,family) and t['p'] is not None]
        for t in mine:
            if t['p']<.05/len(mine):
                add('Parameters',True,f"The error of {who} changes with {t['parameter']}. MAE by quartile {', '.join(f'{v:.3f}' for v in t['mae'])}, bias {', '.join(f'{v:+.3f}' for v in t['bias'])}")
        for w in out['sweeps']:
            if (w['source'],w['family'])==(s,family):
                inside=[r['mae'] for v,r in zip(w['values'],w['results']) if w['trained'][0]-1e-3<=v<=w['trained'][1]+1e-3]
                beyond=[(r['mae'],v,r) for v,r in zip(w['values'],w['results']) if not w['trained'][0]-1e-3<=v<=w['trained'][1]+1e-3]
                if inside and beyond:
                    worst=max(beyond,key=lambda b:b[0])
                    add('Optics',worst[0]>1.1*max(inside),f"{who} degrades beyond the trained range of {w['parameter']}. Largest MAE {max(inside):.4f} within and {worst[0]:.4f} beyond, at {worst[1]:g}, where {worst[2]['outside']:.1%} are flagged")
    for t in out['detection']:
        if t['auroc'] is not None and not t['matched']:
            add('Distribution',t['auroc']>=.8,f"The detector of {t['source']} separates {t['target']} from its own test split. AUROC {t['auroc']:.3f}, flagged {t['outside']:.1%}")
    return found

def retrained(a,b):
    """Compare the results of two trainings on the same data. Returns (summary, problems).

    Processors with other instruction sets round differently, so training again gives
    slightly different networks. That hardly matters near the training data. Far from
    them it is amplified, so there the limit is wider and the conclusions must agree.
    """
    limits={'within':.01,'beyond':.03}
    worst=dict.fromkeys(limits,0.)
    problems=[]
    for x,y in zip(a['evaluations'],b['evaluations'],strict=True):
        if 'mae' not in x:
            continue
        place='beyond' if x['outside']>.5 else 'within'
        change=abs(x['mae']-y['mae'])
        worst[place]=max(worst[place],change)
        if change>limits[place]:
            problems.append(f"{x['family']} trained on {x['source']}, evaluated on {x['target']}: MAE {x['mae']:.4f} and {y['mae']:.4f}")
    for x,y in zip(a['findings'],b['findings']):
        if x['topic'] in ('Accuracy','Transfer') and (x['topic'],x['supported'])!=(y['topic'],y['supported']):
            problems.append('Another conclusion: '+x['text'])
    return f"Largest MAE difference {worst['within']:.2g} within the training range (limit {limits['within']}) and {worst['beyond']:.2g} where most spectra are outside it (limit {limits['beyond']})",problems

def differences(a,b,tolerance,at=''):
    """List the places where two results differ, ignoring the text derived from them.

    A tiny numeric difference can move one spectrum across a limit, so shares and
    counts of spectra are allowed to differ by a few.
    """
    if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
        return [d for k in a if k!='findings' for d in differences(a[k],b[k],{'coverage':.03,'coverage_scaled':.03,'outside':.03,'histogram':3}.get(k,tolerance),f'{at}/{k}')]
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)) and len(a)==len(b):
        return [d for i,(v,w) in enumerate(zip(a,b)) for d in differences(v,w,tolerance,f'{at}/{i}')]
    if type(a) in (int,float) and type(b) in (int,float):
        return [] if abs(a-b)<=tolerance else [f'{at}: {a} and {b}']
    return [] if a==b else [f'{at}: {a} and {b}']
