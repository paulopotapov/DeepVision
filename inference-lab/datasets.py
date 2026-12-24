"""Research datasets: adapters, declarations and splits that keep each sample on one side.

A dataset is a numeric table with the columns `bands`, 'label', any recorded
parameters, and 'group'. The label is the oxygen saturation fraction, or NaN when
unknown. Rows with equal groups come from the same physical sample. Every version
has a manifest: the SHA-256 of each source file and the file that each row came from.
"""
import csv,hashlib,io,json,re,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import registry
from import_spectra import reduce_bands
from spectral import draw,features,scene

bands=('660 nm','730 nm','850 nm')
kinds=('simulated','phantom','measured')
limit=262144
generated='synthetic-study'
# Wavelengths of the upstream detector grids, in order
grid_nm=(660,730,810,850,930,970)
# Parameter names used in upstream file names, and their names in upstream manifests
tokens={'s':'sto2','sto':'sto2','c':'chb','b':'ublood','blood':'ublood','m':'mel','mel':'mel','p':'pblood',**{f'w{i}':f'w{i}' for i in range(1,6)}}

# Units as stated in the source code of both upstream repositories. Fractions are of a tissue layer
units={'sto2':'fraction','chb':'g/L','ublood':'volume fraction','mel':'volume fraction','pblood':'volume fraction',**{f'w{i}':'volume fraction' for i in range(1,6)}}
analytic_units=dict(depth='relative',amplitude='relative',power='exponent')

def group(text):
    """48 bits of a SHA-256, which a float64 column holds exactly."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:12],16)

def number(text,where):
    try:
        value=float(text)
    except (TypeError,ValueError):
        raise ValueError(f'{where}: {text!r} is not a number') from None
    if not np.isfinite(value):
        raise ValueError(f'{where}: value is not finite')
    return value

def table(x,label=None,parameters=None,groups=None):
    """Check the parts of a dataset and join them. Returns the array and its column names."""
    x=np.asarray(x,dtype='f8')
    if x.ndim!=2 or x.shape[1]!=3 or not 1<=len(x)<=limit:
        raise ValueError(f'Expected 1 to {limit} rows of three bands')
    dark=int((x.sum(1)<1e-6).sum())
    if dark:
        raise ValueError(f'{dark} of {len(x)} spectra are darker than the supported minimum, a sum of 1e-6')
    # Same limits as inference. Raises on anything outside them
    features(x)
    parameters=parameters or {}
    y=np.full(len(x),np.nan) if label is None else np.asarray(label,dtype='f8')
    if label is not None and not ((y>=0)&(y<=1)).all():
        raise ValueError('Labels must be saturation fractions in [0,1]')
    if groups is None:
        if parameters:
            # 4 decimals, the precision of upstream file names, so that both formats agree
            named=sorted({'sto2':y,**parameters}.items())
            groups=[group(','.join(f'{k}={v[i]:.4f}' for k,v in named)) for i in range(len(x))]
        else:
            groups=[group(row.tobytes().hex()) for row in x]
    return np.column_stack([x,y,*parameters.values(),np.asarray(groups,dtype='f8')]),[*bands,'label',*parameters,'group']

# Adapters. Each returns (array, columns, detail)

def vector(path):
    """Read a small numeric .npy file. Pickled content is refused, since loading it can run code."""
    if path.stat().st_size>4*2**20:
        raise ValueError(f'{path.name}: larger than 4 MiB')
    try:
        a=np.load(path,allow_pickle=False)
    except (ValueError,EOFError,OSError) as exc:
        raise ValueError(f'{path.name}: not a readable numeric array') from exc
    if not isinstance(a,np.ndarray) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all() or a.min(initial=0)<0:
        raise ValueError(f'{path.name}: expected finite nonnegative numbers')
    return a

def origin(folder):
    """Git commit and address of the checkout that holds a folder, where there is one."""
    def git(*args):
        return subprocess.check_output(['git','-C',str(folder),*args],text=True,stderr=subprocess.DEVNULL,timeout=20).strip()
    try:
        address=re.sub(r'//[^/@]*@','//',git('config','--get','remote.origin.url'))
        return dict(repository=address,commit=git('rev-parse','HEAD'),modified=bool(git('status','--porcelain','--','.')))
    except (OSError,subprocess.SubprocessError):
        return None

def describe(folders,adapter,files,rows,**detail):
    """Identify the files that were read. `files` holds (name, SHA-256) pairs, `rows` the file of every row."""
    listing=''.join(f'{sha}  {name}\n' for name,sha in sorted(files))
    return dict(adapter=adapter,files=len(files),files_sha256=registry.digest(listing.encode()),manifest=dict(files=dict(files),rows=rows),folders=[dict(name=f.name,origin=origin(f)) for f in folders],**detail)

def single(data,name,rows):
    """The same for one uploaded file."""
    sha=registry.digest(data)
    return dict(files=1,files_sha256=sha,manifest=dict(files={name:sha},rows=rows))

def pmcx_run(*folders):
    """PMCX runs in the 290626_xgb layout: one vector per sample and manifest.csv.

    Vectors have three response-weighted bands, or 63 wavelengths that are reduced
    here with Gaussian weights. Phantom runs have no saturation, so no label.
    """
    x,rows,files,used,widths,columns,settings=[],[],[],[],set(),None,[]
    for folder in map(Path,folders):
        manifest=folder/'manifest.csv'
        if not manifest.is_file():
            raise ValueError(f'{folder.name}: manifest.csv not found')
        data=manifest.read_bytes()
        files.append((f'{folder.name}/manifest.csv',registry.digest(data)))
        reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
        names=reader.fieldnames or []
        if 'filename' not in names or len(set(names))!=len(names) or len(names)<2:
            raise ValueError(f'{folder.name}: manifest.csv needs a filename and at least one parameter')
        if columns not in (None,names):
            raise ValueError('These runs record different parameters')
        columns=names
        listed=[]
        for line,r in enumerate(reader,2):
            name=r['filename']
            if None in r or not name or Path(name).name!=name or not name.endswith('.npy'):
                raise ValueError(f'{folder.name}: manifest line {line} is malformed')
            path=folder/name
            if not path.is_file():
                raise ValueError(f'{folder.name}: {name} is in the manifest but missing')
            a=vector(path)
            widths.add(a.shape)
            x.append(reduce_bands(a))
            rows.append([number(r[k],f'{folder.name}/{name} {k}') for k in names if k!='filename'])
            files.append((f'{folder.name}/{name}',registry.digest(path.read_bytes())))
            used.append(files[-1][0])
            listed.append(name)
        if len(set(listed))!=len(listed):
            raise ValueError(f'{folder.name}: manifest.csv repeats a file')
        extra={p.name for p in folder.glob('*.npy')}-set(listed)
        if extra:
            raise ValueError(f'{folder.name}: {len(extra)} files are not in the manifest, for example {min(extra)}')
        if (folder/'run_metadata.json').is_file():
            settings.append(json.loads((folder/'run_metadata.json').read_text()))
    if not x:
        raise ValueError('No simulations found')
    if len(widths)>1:
        raise ValueError(f'These runs mix spectra of shapes {sorted(widths)}')
    p=dict(zip([k for k in columns if k!='filename'],np.array(rows).T))
    label=p.pop('sto2',None)
    a,names=table(x,label,p)
    return a,names,describe([Path(f) for f in folders],'pmcx-run',files,used,channels=widths.pop()[0],metadata=settings,quantity='Simulated reflectance in relative units, one value per band',units={k:units.get(k,'not stated') for k in p},label_source=None if label is None else 'Simulation input, column sto2 of manifest.csv')

def mcx_grid(*folders):
    """MCX detector grids in the MCX_XGBOOST layout: six wavelengths × height × width.

    The bands are the sums over all detectors at 660, 730 and 850 nm. The parameters
    are in the file name, for example s_0.4000_c_73.0837_b_0.0267.npy.
    """
    x,rows,files,columns=[],[],[],None
    for folder in map(Path,folders):
        found=sorted(folder.glob('*.npy'))
        if not found:
            raise ValueError(f'{folder.name}: no .npy files found')
        for path in found:
            parts=path.stem.split('_')
            if len(parts)%2 or any(k not in tokens for k in parts[::2]):
                raise ValueError(f'{path.name}: parameters not recognized in the file name')
            names=[tokens[k] for k in parts[::2]]
            if len(set(names))!=len(names) or 'sto2' not in names:
                raise ValueError(f'{path.name}: expected each parameter once, including saturation')
            if columns not in (None,names):
                raise ValueError(f'{path.name}: records different parameters from the files before it')
            columns=names
            a=vector(path)
            if a.ndim!=3 or a.shape[0]!=len(grid_nm):
                raise ValueError(f'{path.name}: shape {a.shape}, expected {len(grid_nm)} wavelengths × height × width')
            total=a.astype('f8').sum(axis=(1,2))
            x.append([total[grid_nm.index(nm)] for nm in (660,730,850)])
            rows.append([number(v,path.name) for v in parts[1::2]])
            files.append((f'{folder.name}/{path.name}',registry.digest(path.read_bytes())))
    p=dict(zip(columns,np.array(rows).T))
    label=p.pop('sto2')
    a,names=table(x,label,p)
    return a,names,describe([Path(f) for f in folders],'mcx-grid',files,[name for name,_ in files],source_wavelengths_nm=list(grid_nm),quantity='Simulated detector signal in relative units, summed over all detectors',units={k:units[k] for k in p},label_source='Simulation input, stated in the file name')

def spectra_csv(data,name):
    """CSV with a header: r660, r730 and r850, then optional sto2, group and numeric parameters."""
    try:
        reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig')),strict=True)
        names=[n.strip().lower() for n in reader.fieldnames or []]
        rows=[]
        for r in reader:
            if len(rows)==limit:
                raise ValueError(f'More than {limit} rows')
            if None in r or None in r.values():
                raise ValueError(f'Line {reader.line_num}: wrong number of columns')
            rows.append(list(r.values()))
    except (UnicodeDecodeError,csv.Error) as exc:
        raise ValueError(f'Not a readable CSV file: {exc}') from exc
    needed=['r660','r730','r850']
    if any(n not in names for n in needed) or len(set(names))!=len(names) or '' in names:
        raise ValueError('The first line must name the columns r660, r730 and r850, each once')
    if len(names)>40 or any(n in ('label',*bands) for n in names) or any(len(n)>40 for n in names):
        raise ValueError('Use at most 40 columns with short names other than "label"')
    if not rows:
        raise ValueError('The file has no spectra')
    c={n:[r[i] for r in rows] for i,n in enumerate(names)}
    groups=c.pop('group',None)
    if groups is not None:
        if any(not g.strip() for g in groups):
            raise ValueError('Every row needs a group, or none')
        # Names are only comparable within one dataset
        groups=[group(f'{name}/{g.strip()}') for g in groups]
    c={n:np.array([number(v,f'Column {n}, spectrum {i}') for i,v in enumerate(col,1)]) for n,col in c.items()}
    x=np.column_stack([c.pop(n) for n in needed])
    label=c.pop('sto2',None)
    a,columns=table(x,label,c,groups)
    return a,columns,dict(adapter='csv',**single(data,name+'.csv','Row i is data row i of the file'),grouped=groups is not None,quantity='Reflectance in [0,1], as declared by the source',units={k:'not stated' for k in c},label_source=None if label is None else 'Column sto2 of the file. Its origin is what the source declares')

def decode(data,fmt):
    """Reflectance of an uploaded image or headerless CSV, as height × width × 3."""
    if fmt=='sample':
        return scene()
    if fmt=='csv':
        a=np.loadtxt(io.BytesIO(data),delimiter=',',dtype='f',ndmin=2)
        if not 1<=len(a)<=limit or a.shape[1]!=3:
            raise ValueError('Use 1–262144 rows of three columns')
        return a.reshape(-1,1,3)
    with Image.open(io.BytesIO(data),formats=['PNG','TIFF']) as im:
        if im.mode!='RGB' or max(im.size)>1024 or im.width*im.height>limit or getattr(im,'n_frames',1)!=1:
            raise ValueError('Use a single RGB frame up to 1024 per side and 262144 pixels')
        return np.asarray(im,dtype='f')/255

def pixels(cube,name,detail):
    """Unlabeled spectra of one image. Black pixels carry no spectrum and are left out."""
    x=cube.reshape(-1,3).astype('f8')
    kept=np.flatnonzero(x.sum(1)>=1e-6)
    if not len(kept):
        raise ValueError('The image is black')
    a,columns=table(x[kept],None,{'pixel':kept},[group(name+'/image')]*len(kept))
    return a,columns,dict(**detail,quantity='Pixel value as a fraction of full scale',units={'pixel':'row-major index'},label_source=None,height=cube.shape[0],width=cube.shape[1],black_pixels=len(x)-len(kept))

def image(data,name):
    """RGB PNG or TIFF whose channels are registered 660, 730 and 850 nm bands."""
    return pixels(decode(data,'image'),name,dict(adapter='image',**single(data,name+'.image','Column pixel is the row-major pixel index')))

def band_images(prefix,name):
    """Three grayscale files PREFIX_660.tif, PREFIX_730.tif and PREFIX_850.tif, or with nm after the number."""
    prefix=Path(prefix)
    planes,files=[],[]
    for nm in (660,730,850):
        found=[p for p in (prefix.with_name(f'{prefix.name}_{nm}{end}') for end in ('.tif','nm.tif')) if p.is_file()]
        if len(found)!=1:
            raise ValueError(f'Expected one file {prefix.name}_{nm}.tif or {prefix.name}_{nm}nm.tif')
        data=found[0].read_bytes()
        with Image.open(io.BytesIO(data),formats=['TIFF']) as im:
            if im.mode not in ('L','I;16','I;16B') or max(im.size)>1024 or im.width*im.height>limit or getattr(im,'n_frames',1)!=1:
                raise ValueError(f'{found[0].name}: use one 8 or 16-bit grayscale frame up to 1024 per side and 262144 pixels')
            planes.append(np.asarray(im).astype('f8')/(255 if im.mode=='L' else 65535))
        files.append((found[0].name,registry.digest(data)))
    if len({p.shape for p in planes})>1:
        raise ValueError('The three bands have different sizes')
    return pixels(np.stack(planes,axis=-1),name,describe([prefix.parent],'band-images',files,'Column pixel is the row-major pixel index in each file'))

# Registration

def pack(a):
    out=io.BytesIO()
    np.save(out,a)
    return out.getvalue()

def check_name(name):
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{2,47}',name) or name.startswith('synthetic-'):
        raise ValueError('Use a name of 3 to 48 lowercase letters, digits and hyphens. Names that start with "synthetic-" are reserved')

def add(name,a,columns,detail):
    """Store a table with its manifest."""
    listing=detail.pop('manifest',None)
    if listing and isinstance(listing['rows'],list) and len(listing['rows'])!=len(a):
        raise ValueError('The manifest does not name one file for every row')
    return registry.add_dataset(name,pack(a),dict(detail,role='research',rows=len(a),columns=columns,labeled=bool(np.isfinite(a[:,3]).all()),samples=len(np.unique(a[:,-1])),bands_nm=[660,730,850],label_unit='saturation fraction',manifest=listing and registry.put(json.dumps(dict(schema=1,**listing),sort_keys=True,indent=0).encode())))

def register(name,made,kind,source,authorization,non_patient):
    """Store an adapted dataset with the declaration of the person who imports it."""
    check_name(name)
    if non_patient is not True:
        raise ValueError('Only non-patient data can be imported. Confirm it explicitly')
    if kind not in kinds:
        raise ValueError(f"Kind must be one of {', '.join(kinds)}")
    source,authorization=source.strip(),authorization.strip()
    for title,text in (('source',source),('authorization',authorization)):
        if not 3<=len(text)<=500:
            raise ValueError(f'Describe the {title} in 3 to 500 characters')
    a,columns,detail=made
    declared=dict(source=source,kind=kind,authorization=authorization,non_patient=True)
    found=add(name,a,columns,dict(detail,**declared))
    # The same table under the same name is the version that already exists, with its first declaration
    changed=[k for k,v in declared.items() if found['detail'].get(k)!=v]
    if changed:
        raise ValueError(f"These data are already stored as {name} v{found['version']} with another {' and '.join(changed)}. Stored declarations do not change. Import them under a new name to declare them again")
    return found

def analytic(seed=2026,n=8192):
    """The analytic simulator of this lab with its optical parameters, for studies only.

    The seed differs from those of the shipped training, calibration, validation and test sets.
    """
    x,p=draw(seed,n)
    p={k:v.ravel() for k,v in p.items()}
    a,columns=table(x,p.pop('y'),p)
    return add(generated,a,columns,dict(source='spectral.draw',kind='simulated',authorization='Generated by this application',non_patient=True,adapter='analytic',seed=seed,quantity='Reflectance in [0,1]',units={k:analytic_units[k] for k in p},label_source='Input of the analytic simulator'))

class Data:
    """A dataset as a study sees it."""
    def __init__(self,name,contents,columns):
        a=np.load(io.BytesIO(contents),allow_pickle=False)
        self.name=name
        self.x,self.y=a[:,:3],a[:,3]
        self.parameters={c:a[:,i] for i,c in enumerate(columns) if 4<=i<len(columns)-1}
        self.group=a[:,-1].astype('i8')
        self.labeled=bool(np.isfinite(self.y).all())

def link(data):
    """Give one identity to rows that share a sample or have the same spectrum, across all datasets.

    Spectra are compared as features, so copies that differ only in brightness also match.
    Returns one array per dataset.
    """
    groups=np.concatenate([d.group for d in data])
    seen=np.concatenate([features(d.x).round(5)+0. for d in data])
    named,g=np.unique(groups,return_inverse=True)
    distinct,k=np.unique(seen,axis=0,return_inverse=True)
    n=len(named)+len(distinct)
    _,part=connected_components(coo_matrix((np.ones(len(g)),(g.ravel(),len(named)+k.ravel())),shape=(n,n)),directed=False)
    # Name each component after its smallest group, so that the order of datasets does not matter
    smallest=np.full(part.max()+1,2**48,dtype='i8')
    np.minimum.at(smallest,part[:len(named)],named)
    return np.split(smallest[part[g.ravel()]],np.cumsum([len(d.group) for d in data])[:-1])

parts=('training','validation','calibration','test')

def freeze(identity,part):
    """The split of one source as stored bytes: the sample identity and part of every row."""
    return pack(np.column_stack([identity,part]).astype('i8'))

def thaw(contents):
    a=np.load(io.BytesIO(contents),allow_pickle=False)
    return dict(identity=a[:,0],part=a[:,1])

def split(identity,seed,shares):
    """Assign each identity to a part by its hash. Returns the index of the part of every row."""
    named,back=np.unique(identity,return_inverse=True)
    place=np.array([int(hashlib.sha256(f'{seed}:{v}'.encode()).hexdigest()[:12],16)/2**48 for v in named])
    return np.searchsorted(np.cumsum(shares)[:-1],place,side='right')[back.ravel()]
