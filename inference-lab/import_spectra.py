"""Convert local BioVision simulation vectors to headerless three-band CSV."""
import sys
import numpy as np
from spectral import features

def reduce_bands(row):
    if row.shape==(3,):
        return row
    if row.shape!=(63,) or not np.isfinite(row).all() or row.min()<0:
        raise ValueError('Expected a finite nonnegative 63-vector')
    centers=np.array([660,730,850])
    grid=(centers[:,None]+np.arange(-20,21,2)).ravel()
    w=np.exp(-.5*((grid[:,None]-centers)/10)**2)
    return row@(w/w.sum(axis=0))

if __name__=='__main__':
    rows=np.stack([reduce_bands(np.load(path,allow_pickle=False)) for path in sys.argv[1:]]).astype('f')
    features(rows)
    np.savetxt(sys.stdout,rows,delimiter=',')
