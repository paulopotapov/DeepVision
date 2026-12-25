"""Simulated tissue phantoms with a known oxygen map for the portfolio demo.

No photograph is used. Each phantom starts from maps of the optical parameters.
`spectral.optics` turns them into the three bands that the models read, and
`photo` draws the same maps as a tissue-like picture for display only.
"""
import re
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter as blur, distance_transform_edt, zoom

W,H=480,384     # model input
S=2             # the picture has twice the resolution
SCENES={
    'phantom_014':dict(seed=14,title='Venous network',rois=[(188,206),(336,322)],roots=[((-.03,.93),-.62,17),((.42,1.04),-1.1,8),((1.04,.12),2.75,9),((-.03,.42),.35,8)],tissue=.72,vein=.34,lesion=None),
    'phantom_021':dict(seed=23,title='Low-oxygen region',rois=[(272,170),(96,296)],roots=[((-.03,.2),.35,13),((1.03,.9),-2.6,14),((.62,-.04),1.75,9)],tissue=.76,vein=.42,lesion=(.63,.47,.17)),
    'phantom_032':dict(seed=35,title='Arterial supply',rois=[(270,196),(62,290)],roots=[((.5,1.04),-1.5,16),((-.03,.62),-.2,9),((1.03,.55),3.3,10)],tissue=.6,vein=.93,lesion=None),
}

def source(name):
    """One function of spectral.py, without importing PyTorch and XGBoost."""
    text=(Path(__file__).parent.parent/'spectral.py').read_text()
    space={'np':np}
    exec(re.search(rf'^def {name}\(.*?(?=^\S)',text,re.S|re.M).group(),space)
    return space[name]

def field(r,scale,shape):
    f=blur(r.normal(size=shape),scale,mode='reflect')
    return (f-f.mean())/f.std()

def vessels(r,roots,w,h):
    """Radius map of branching vessels, in pixels of a w x h canvas."""
    out=np.zeros((h,w))
    yy,xx=np.mgrid[:h,:w]
    def disc(x,y,rad):
        a,b,c,d=int(max(x-rad-2,0)),int(min(x+rad+3,w)),int(max(y-rad-2,0)),int(min(y+rad+3,h))
        if a>=b or c>=d:
            return
        q=1-((xx[c:d,a:b]-x)**2+(yy[c:d,a:b]-y)**2)/rad**2
        np.maximum(out[c:d,a:b],rad*np.sqrt(q.clip(0)),out=out[c:d,a:b])
    def grow(x,y,angle,rad,level):
        home,turn=angle,0
        length=(48+19*rad)*r.uniform(.8,1.25)
        side=r.choice([-1,1])
        since=0
        for i in range(int(length)):
            turn=.93*turn+r.normal(0,.0085)
            angle+=turn+.035*(home-angle)
            x+=1.4*np.cos(angle);y+=1.4*np.sin(angle)
            rad*=1-.0007-.0005*level
            since+=1
            disc(x,y,rad)
            if not(-60<x<w+60 and -60<y<h+60):
                return
            if rad>1.7 and since>24+3.6*rad and r.random()<.04:
                grow(x,y,angle+side*r.uniform(.7,1.2),rad*r.uniform(.42,.68),level+1)
                side,since=-side,0
                rad*=.965
        if rad>1.15 and level<7:
            grow(x,y,angle+r.uniform(.25,.5),rad*.76,level+1)
            grow(x,y,angle-r.uniform(.3,.6),rad*.64,level+1)
    for (x,y),angle,rad in roots:
        grow(x*w,y*h,angle,rad*w/960,0)
    return out

def make(name):
    """Bands as 8-bit RGB (660, 730, 850 nm), true fraction in 0-255 and the display picture."""
    c=SCENES[name]
    r=np.random.default_rng(c['seed'])
    w,h=W*S,H*S
    v=vessels(r,c['roots'],w,h)
    yy,xx=np.mgrid[0:1:h*1j,0:1:w*1j]
    cover=blur(np.clip(v/3.2,0,1),1.6)
    tissue=c['tissue']+.05*field(r,90,(h,w))+.022*field(r,22,(h,w))+.012*field(r,5,(h,w))
    lesion=0
    if c['lesion']:
        a,b,s=c['lesion']
        d=np.hypot((xx-a)*w/h,yy-b)+.022*field(r,40,(h,w))
        lesion=1/(1+np.exp((d-s)/.022))
        tissue=tissue*(1-lesion)+.36*lesion
    vein=c['vein']+.03*field(r,60,(h,w))
    y=(tissue*(1-cover)+vein*cover).clip(.21,.99)
    depth=(.58+.05*field(r,70,(h,w))+.5*cover+.12*np.asarray(lesion)).clip(.36,1.28)
    amplitude=(.78+.035*field(r,120,(h,w))+.012*field(r,3,(h,w))-.05*cover).clip(.52,.93)
    power=(-.2+.05*field(r,100,(h,w))).clip(-.44,.04)
    small=[blur(m,.8)[::S,::S,None] for m in (y,depth,amplitude,power)]
    bands=source('optics')(*small)+r.normal(0,.003,(H,W,3))
    bands=np.rint(bands.clip(.004,1)*255).astype('uint8')
    truth=np.rint(small[0][...,0]*255).astype('uint8')
    return bands,truth,photo(r,v,cover,np.asarray(lesion),tissue,c)

def photo(r,v,cover,lesion,tissue,c):
    h,w=v.shape
    n=lambda s:field(r,s,(h,w))
    lin=lambda *rgb:(np.array(rgb)/255)**2.2
    mottled=(.5+.22*n(60)+.14*n(16)+.07*n(5)).clip(0,1)[...,None]
    skin=lin(222,166,138)*(1-mottled)+lin(196,122,100)*mottled
    skin=skin*np.exp(-(np.asarray(lesion)*.75)[...,None]*np.array([.75,1.35,.85]))
    # Fine capillaries: ridges of a noise field
    fine=np.exp(-(n(7)/.1)**2)*(.5+.5*np.tanh(n(30)))
    red=np.array([.55,2.7,2.5]) if c['vein']<.6 else np.array([.28,2.9,2.9])
    halo=blur(v,9)/6
    absorb=(.16*fine+.16*halo+.95*cover*(.55+.45*np.clip(v/9,0,1)))[...,None]
    color=skin*np.exp(-absorb*red)
    color=np.stack([blur(color[...,i],s) for i,s in enumerate((1.5,.8,.7))],-1)
    # Wet surface: relief, soft shading and highlights
    relief=blur(v,3)*.55+1.9*n(45)+.5*n(11)+.17*n(3)+.07*n(1.3)
    gy,gx=np.gradient(relief)
    norm=np.sqrt(gx*gx+gy*gy+1)
    light=np.array([.38,-.5,.78]);light/=np.linalg.norm(light)
    shade=(-gx*light[0]-gy*light[1]+light[2])/norm
    color*=(.42+.78*shade.clip(0))[...,None]
    half=light+[0,0,1];half/=np.linalg.norm(half)
    yy,xx=np.mgrid[-1:1:h*1j,-1:1:w*1j]
    gloss=((-gx*half[0]-gy*half[1]+half[2])/norm).clip(0)
    wet=np.exp(-((xx-.95)**2/.10+(yy+.1)**2/.7))+np.exp(-((xx+.1)**2/.9+(yy+1.02)**2/.035))+.10
    grain=(n(1.1)>.9)*1.
    spec=wet*(.5*gloss**60+2.6*blur(gloss**160*grain,.7))
    color+=.55*spec[...,None]*np.array([1,.97,.94])
    color*=(1-.20*(xx**2+yy**2)/2)[...,None]
    color=blur(color,(.5,.5,0))+r.normal(0,.0035,(h,w,1))
    return np.rint(255*color.clip(0,1)**(1/2.2)).astype('uint8')
