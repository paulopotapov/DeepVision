"""Synthetic reflectance, shared preprocessing and independent baselines."""
import io
import numpy as np
import torch
from torch import nn
import xgboost as xgb

# Seed and size of each synthetic set
sets={'training':(42,32768),'calibration':(42,2048),'validation':(43,4096),'test':(44,4096)}

def optics(y,depth,amplitude,power,absorption=1):
    """Noise-free reflectance. Every argument is a scalar or a column with one row per spectrum."""
    # Illustrative relative absorber coefficients, not measured extinction tables
    mu=y*np.array([.12,.18,.42])+(1-y)*np.array([1.2,.43,.28])
    scatter=amplitude*(np.array([660,730,850])/730)**power
    return scatter*np.exp(-depth*(absorption*mu))

def draw(seed,n):
    """Random samples of the analytic simulator: spectra, and the optical parameters behind them."""
    r=np.random.default_rng(seed)
    # The order of the draws is part of the identity of every synthetic dataset
    p=dict(y=r.uniform(.2,1,(n,1)),depth=r.uniform(.35,1.3,(n,1)),amplitude=r.uniform(.5,.95,(n,1)),power=r.uniform(-.45,.05,(n,1)))
    return np.clip(optics(**p)+r.normal(0,.003,(n,3)),.001,1),p

def simulate(seed,n):
    x,p=draw(seed,n)
    return x.astype('f'),p['y'].astype('f')

def features(x):
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() or x.min()<0 or x.max()>1 or (x.sum(1)<1e-6).any():
        raise ValueError('Expected nonblack reflectance triples in [0,1]')
    a=-np.log(x/x.sum(1,keepdims=True)+1e-8)
    return ((a/np.linalg.norm(a,axis=1,keepdims=True)-.57)*10).astype('f')

def network():
    return nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1),nn.Sigmoid())

def reference(checkpoint):
    m=network()
    m.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    return m.eval()

def scene():
    y,x=np.mgrid[-1:1:128j,-1:1:192j]
    s=.48+.31*np.sin(x*3+y*2)*np.cos(y*3)-.22*np.exp(-40*((x-.25)**2+y*y))
    s=s.clip(.2,1)[...,None]
    mu=s*[.12,.18,.42]+(1-s)*[1.2,.43,.28]
    return (.8*np.exp(-(.8+.25*np.sin(6*x)[...,None])*mu)).astype('f')

def train(x,y,a,b):
    """Fit both models on (x, y). Select the MLP epoch by MAE on (a, b).

    Returns their serialized contents and a description of the method.
    """
    torch.manual_seed(42)
    torch.set_num_threads(1)
    t,u=map(torch.from_numpy,(features(x),y))
    v=torch.from_numpy(features(a))
    m=network()
    opt=torch.optim.Adam(m.parameters(),lr=.004)
    best=float('inf')
    for epoch in range(45):
        for i in torch.randperm(len(t)).split(512):
            loss=(m(t[i])-u[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            score=(m(v)-torch.from_numpy(b)).abs().mean().item()
            if score<best:
                best,chosen=score,epoch
                checkpoint=io.BytesIO()
                torch.save(m.state_dict(),checkpoint)
    params=dict(max_depth=5,eta=.09,nthread=1,seed=42,objective='reg:squarederror')
    tree=xgb.train(params,xgb.DMatrix(t.numpy(),label=y.ravel()),120)
    return dict(
        torch=(checkpoint.getvalue(),dict(method='Adam on squared error',seed=42,learning_rate=.004,batch=512,epochs=45,chosen_epoch=chosen)),
        tree=(bytes(tree.save_raw('ubj')),dict(method='XGBoost',rounds=120,**params)))

if __name__=='__main__':
    # Registers two candidates. Neither becomes active until it is promoted.
    from server import experiment
    r=experiment('training',['torch','tree'],0)
    if r['status']!='passed':
        raise SystemExit(r['error'])
    for v,item in zip(r['provenance']['outputs'],r['provenance']['evaluations']):
        print(v['model'],'v'+str(v['version']),'validation MAE',item['metrics']['mae'])
