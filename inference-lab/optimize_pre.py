import numpy as np,time,json
from spectral import features,simulate

def fast(x):
    if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() or x.min()<0 or x.max()>1:
        raise ValueError('Invalid reflectance')
    total=x[:,0]+x[:,1]+x[:,2]
    if total.min()<1e-6:
        raise ValueError('Black spectrum')
    a=-np.log(x/total[:,None]+1e-8)
    return ((a/np.sqrt(np.einsum('ij,ij->i',a,a))[:,None]-.57)*10).astype('f')

if __name__=='__main__':
    x=simulate(44,4096)[0]
    results={'max_delta':float(abs(features(x)-fast(x)).max())}
    for fn in (features,fast):
        times=[]
        for i in range(210):
            t=time.perf_counter_ns()
            fn(x)
            times.append(time.perf_counter_ns()-t)
        results[fn.__name__]=times[10:]
        print(fn.__name__,np.median(times[10:]),results['max_delta'])
    open('docs/preprocessing.json','w').write(json.dumps(results))
