"""Synthetic reflectance, shared preprocessing and independent baselines."""
import numpy as np
import torch
from torch import nn
import xgboost as xgb

def simulate(seed,n):
    r=np.random.default_rng(seed)
    y=r.uniform(.2,1,(n,1))
    depth=r.uniform(.35,1.3,(n,1))
    # Illustrative relative absorber coefficients, not measured extinction tables
    mu=y*np.array([.12,.18,.42])+(1-y)*np.array([1.2,.43,.28])
    scatter=r.uniform(.5,.95,(n,1))*(np.array([660,730,850])/730)**r.uniform(-.45,.05,(n,1))
    return np.clip(scatter*np.exp(-depth*mu)+r.normal(0,.003,(n,3)),.001,1).astype('f'),y.astype('f')

def features(x):
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() or x.min()<0 or x.max()>1 or (x.sum(1)<1e-6).any():
        raise ValueError('Expected nonblack reflectance triples in [0,1]')
    a=-np.log(x/x.sum(1,keepdims=True)+1e-8)
    return ((a/np.linalg.norm(a,axis=1,keepdims=True)-.57)*10).astype('f')

def network():
    return nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1),nn.Sigmoid())

def reference():
    m=network()
    m.load_state_dict(torch.load('models/base.pt',map_location='cpu',weights_only=True))
    return m.eval()

def scene():
    y,x=np.mgrid[-1:1:128j,-1:1:192j]
    s=.48+.31*np.sin(x*3+y*2)*np.cos(y*3)-.22*np.exp(-40*((x-.25)**2+y*y))
    s=s.clip(.2,1)[...,None]
    mu=s*[.12,.18,.42]+(1-s)*[1.2,.43,.28]
    return (.8*np.exp(-(.8+.25*np.sin(6*x)[...,None])*mu)).astype('f')

if __name__=='__main__':
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x,y=simulate(42,32768)
    a,b=simulate(43,4096)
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
                best=score
                torch.save(m.state_dict(),'models/base.pt')
    print('validation MAE',best)
    xgb.train(dict(max_depth=5,eta=.09,nthread=1,seed=42,objective="reg:squarederror"),xgb.DMatrix(t.numpy(),label=y.ravel()),120).save_model('models/tree.ubj')
