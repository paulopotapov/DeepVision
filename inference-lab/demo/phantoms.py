"""Phantoms with a known oxygen map, laid out on a photograph of real blood vessels.

The photograph is an ordinary colour picture (see `photos/README.md`), so it has no 660, 730
and 850 nm bands and no measured oxygen. Its vessels give the layout: where the blood is. The oxygen values are chosen here, and `spectral.optics` turns both into the
three bands that the models read. The models never see the photograph.
"""
import re
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation,distance_transform_edt,gaussian_filter as blur,grey_closing,label

W,H=480,384     # model input
S=2             # the maps are drawn at twice that resolution
PHOTO=Path(__file__).parent/'photos/retina.jpg'
# box: part of the photograph, in its pixels. rois: top left corners, in model pixels
SCENES={
    'phantom_014':dict(seed=14,title='Vascular network',box=(168,268,1244,1129),rois=[(135,280),(250,130)],lesion=None),
    'phantom_021':dict(seed=23,title='Low-oxygen region',box=(390,150,990,630),rois=[(292,258),(68,251)],lesion=(.60,.72,.2)),
    'phantom_032':dict(seed=35,title='Artery and vein',box=(420,835,1010,1307),rois=[(123,197),(382,188)],lesion=None),
}
# The large vessels, in pixels of the photograph. Veins are the darker and wider ones.
VEINS=[
    [(195,560),(300,410),(450,320),(530,322),(640,340),(800,420),(940,435),(1090,385),(1250,300)],
    [(530,310),(528,225),(620,155),(700,60)],[(1090,385),(1160,395),(1205,460),(1180,570),(1270,710)],
    [(808,425),(828,520)],[(910,437),(920,510)],
    [(175,750),(230,880),(290,1060),(460,1205),(700,1230),(1010,1228),(1240,1135)],
    [(795,1215),(850,1110),(910,1000),(912,940),(950,870)],[(465,1212),(500,1300)],
    [(255,935),(350,1005),(550,1022),(670,990)],
]
ARTERIES=[
    [(230,570),(310,400),(400,310),(450,230),(600,155),(780,153),(940,185),(1130,155)],
    [(935,195),(918,240),(940,340)],
    [(290,580),(420,510),(500,500),(620,430),(710,500),(770,515),(860,585),(955,640)],
    [(230,880),(320,895),(430,965),(560,965),(700,920),(840,868),(1050,870),(1270,935)],
    [(185,860),(270,1010),(440,1130),(600,1215),(700,1290),(840,1280)],
]

def source(name):
    """One function of spectral.py, without importing PyTorch and XGBoost."""
    text=(Path(__file__).parent.parent/'spectral.py').read_text()
    space={'np':np}
    exec(re.search(rf'^def {name}\(.*?(?=^\S)',text,re.S|re.M).group(),space)
    return space[name]

def field(r,scale,shape):
    f=blur(r.normal(size=shape),scale,mode='reflect')
    return (f-f.mean())/f.std()

def trace(lines,dark,mask):
    """Pixels of the named vessels: each straight step is moved to the darkest point close to it."""
    on=np.zeros(mask.shape,bool)
    for line in lines:
        for (a,b),(c,d) in zip(line,line[1:]):
            for t in np.linspace(0,1,150):
                x,y=int(a+(c-a)*t)-9,int(b+(d-b)*t)-9
                near=dark[y:y+19,x:x+19]
                j,i=np.unravel_index(near.argmax(),near.shape)
                on[y+j,x+i]=True
    return on&mask

def vessels():
    """Blood in the photograph from 0 to about 1, and +1 for arteries or -1 for veins."""
    rgb=np.asarray(Image.open(PHOTO).convert('RGB'),float)/255
    green=np.log(blur(rgb[...,1],1.0).clip(.05))
    round_=np.hypot(*np.mgrid[-15:16,-15:16])<=15
    dark=blur(grey_closing(green,footprint=round_)-green,.7)   # dark and narrow: vessels, not the macula
    dark[560:770,262:345]*=.15                                 # pigment at the edge of the optic disc
    dark[675:732,675:735]=0                                    # reflex in the centre of the macula
    mask=dark>.075
    parts,_=label(mask)
    mask&=np.bincount(parts.ravel())[parts]>90                 # drop specks
    artery,vein=trace(ARTERIES,dark,mask),trace(VEINS,dark,mask)
    kind=np.where(artery,1,np.where(vein,-1,0))
    cross=np.ones((3,3))
    for _ in range(700):                                       # each vessel passes its kind on to its branches
        a=binary_dilation(kind>0,cross)&mask&(kind==0)
        v=binary_dilation(kind<0,cross)&mask&(kind==0)
        if not (a|v).any():
            break
        kind[a]=1;kind[v]=-1
    _,(j,i)=distance_transform_edt(kind==0,return_indices=True)
    return ((dark-.05).clip(0)*blur(mask*1.,.7)/.28),mask,kind[j,i]

def cut(m,box,w,h):
    a,b,c,d=box
    return np.asarray(Image.fromarray(m[b:d,a:c].astype('f')).resize((w,h),Image.BICUBIC),float)

_layout=None
def make(name):
    """Bands as 8-bit RGB (660, 730, 850 nm), true fraction in 0-255 and the photograph."""
    global _layout
    _layout=_layout or vessels()
    c=SCENES[name]
    r=np.random.default_rng(c['seed'])
    w,h=W*S,H*S
    blood,mask,kind=_layout
    thick=cut(blood,c['box'],w,h).clip(0)
    cover=1-np.exp(-3.2*thick)
    side=cut(blur(kind*mask*1.,3)/blur(mask*1.,3).clip(1e-3),c['box'],w,h).clip(-1,1)
    # Oxygen leaves the arteries and falls towards the veins
    reach=(c['box'][2]-c['box'][0])/22
    near=blur(blood*(kind>0),reach)-blur(blood*(kind<0),reach)
    tissue=.61+.17*np.tanh(8*cut(near,c['box'],w,h))+.05*field(r,80,(h,w))+.02*field(r,20,(h,w))+.01*field(r,5,(h,w))
    lesion=np.zeros((h,w))
    if c['lesion']:
        a,b,s=c['lesion']
        yy,xx=np.mgrid[0:1:h*1j,0:1:w*1j]
        lesion=1/(1+np.exp((np.hypot((xx-a)*w/h,yy-b)+.022*field(r,40,(h,w))-s)/.03))
        tissue=tissue*(1-lesion)+.29*lesion
    vessel=.66+np.where(side>0,.29,.30)*side+.015*field(r,60,(h,w))
    vessel=vessel*(1-.6*lesion)+.28*.6*lesion
    y=(tissue*(1-cover)+vessel*cover).clip(.21,.97)
    depth=(.56+.05*field(r,70,(h,w))+.55*cover+.1*lesion).clip(.36,1.28)
    amplitude=(.78+.035*field(r,120,(h,w))+.012*field(r,3,(h,w))-.05*cover).clip(.52,.93)
    power=(-.2+.05*field(r,100,(h,w))).clip(-.44,.04)
    small=[blur(m,.8)[::S,::S,None] for m in (y,depth,amplitude,power)]
    bands=source('optics')(*small)+r.normal(0,.003,(H,W,3))
    bands=np.rint(bands.clip(.004,1)*255).astype('uint8')
    truth=np.rint(small[0][...,0]*255).astype('uint8')
    photo=np.asarray(Image.open(PHOTO).crop(c['box']).resize((W*3,H*3),Image.LANCZOS))
    return bands,truth,photo
