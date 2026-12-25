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
    """The same vessels and lesion as a wet tissue surface under a surgical light. Display only."""
    Z=1.5                                   # the picture is finer than the maps
    up=lambda m:zoom(m,Z,order=1)
    v=up(blur(v,.6))*Z
    h,w=v.shape
    lesion=up(lesion) if lesion.ndim else np.zeros((h,w))
    n=lambda s:field(r,s*Z,(h,w))
    lin=lambda *rgb:(np.array(rgb)/255)**2.2
    mix=lambda a,b,t:a*(1-t[...,None])+b*t[...,None]
    step=lambda x:1/(1+np.exp(-x))
    # Tissue: pale and yellow where it is thick, pink where small vessels fill it
    blush=(.45+.2*n(55)+.13*n(18)+.09*n(6)+.05*n(2.2)).clip(0,1)
    color=mix(lin(234,184,162),lin(208,120,106),blush)
    color=mix(color,lin(238,204,166),(.28*step(3*n(38)-2.6)))
    color=mix(color,lin(120,62,74),.78*lesion)
    # Blood absorbs green and blue. Thick vessels are dark, thin ones are bright red
    dark=np.array([.62,1.75,1.55]) if c['vein']<.6 else np.array([.34,1.9,1.75])
    sink=step(2.2*n(48)-.9)                 # parts of the vessels run under the surface
    thick=v/7
    path=thick*(1-sink)+blur(thick,3.2*Z)*sink*.8
    web=np.zeros((h,w))
    for s,a,k in ((9,.085,.10),(5,.10,.09),(3,.12,.09)):       # small vessels between the drawn ones
        web+=k*blur(np.exp(-(n(s)/a)**2),.5*Z)*step(3*n(26)-.4)
    web*=np.exp(-2.5*thick)
    halo=blur(thick,9*Z)*.35+blur(thick,3*Z)*.12
    absorb=1.55*(1-np.exp(-1.25*path))*1.35+web+halo
    color=color*np.exp(-absorb[...,None]*dark)
    # A thin wall scatters some light back along the vessel edge
    wall=np.exp(-((v-1.6*Z)/(1.1*Z))**2)*(thick.max()>0)*(1-sink)*(blur(v,3*Z)>1.4*Z)
    color+=(.05*wall)[...,None]*lin(255,190,170)
    # Light spreads inside tissue, red the farthest
    color=np.stack([.62*blur(color[...,i],.7)+.38*blur(color[...,i],s*Z) for i,s in enumerate((5,2.4,1.8))],-1)
    # Surface: folds, raised vessels and a moist film
    height=(blur(v,1.6*Z)*.62*(1-.6*sink)+9*n(95)+2.4*n(30)+.42*n(9)+.13*n(3.5)+.05*n(1.4))
    gy,gx=np.gradient(height)
    normal=np.stack([-gx,-gy,np.full_like(gx,1.)],-1)
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    unit=lambda *a:np.array(a)/np.linalg.norm(a)
    key,fill=unit(-.45,-.62,.72),unit(.75,.35,.8)
    diffuse=.80*(normal@key).clip(0)+.26*(normal@fill).clip(0)+.16
    hollow=np.exp(-.035*(blur(height,22*Z)-height).clip(0))
    color*=(diffuse*hollow)[...,None]
    film=(.55+.45*np.tanh(n(20)))*(.7+.3*np.tanh(2*n(4)))
    gloss=0
    for light,power,gain in ((key,220,.95),(key,30,.10),(unit(-.1,-.75,.75),420,.8),(fill,160,.22)):
        gloss=gloss+gain*(normal@unit(*(light+[0,0,1]))).clip(0)**power
    gloss=gloss*film.clip(0)
    gloss=.75*gloss+.25*blur(gloss,2.2*Z)+.10*blur(gloss,9*Z)
    color+=gloss[...,None]*np.array([1,.985,.96])
    # Camera: falloff, shallow focus, sensor noise and a soft shoulder
    yy,xx=np.mgrid[-1:1:h*1j,-1:1:w*1j]
    d=np.hypot(xx-.05,(yy+.05)*.9)
    color*=(1.12-.42*d**2.2)[...,None].clip(.3)
    far=((d-.75)/.6).clip(0,1)[...,None]
    color=color*(1-far)+blur(color,(1.7*Z,1.7*Z,0))*far
    color+=r.normal(0,1,(h,w,3))*(.0035+.010*np.sqrt(color.clip(0)))*.55
    color=blur(color.clip(0),(.45,.45,0))*1.22
    color=np.where(color>.72,.72+.28*(1-np.exp(-(color-.72)/.28)),color)
    return np.rint(255*color.clip(0,1)**(1/2.2)).astype('uint8')
