"""Identity of the code, processing and environment behind a result, and exports of it."""
import functools,importlib.metadata,inspect,io,json,os,subprocess,zipfile
from pathlib import Path
import registry
from spectral import features
from optimize_pre import fast
import engines

here=Path(__file__).resolve().parent
# Read once at import, so a later edit on disk is not mistaken for the running code
sources={p.name:p.read_bytes() for p in sorted([*here.glob('*.py'),here/'requirements.txt'])}

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def identity(value):
    return registry.digest(canonical(value))

def source(*functions):
    return registry.digest('\n'.join(inspect.getsource(f) for f in functions).encode())

checked=(engines.validate,engines.postprocess)
processing={
    # Reference normalization, used by training, validation and benchmarks
    'features':dict(name='features',sha256=source(features,*checked),steps='L1 normalization, negative log, L2 normalization, 10(a - .57). Output validated, then clipped to [0,1]'),
    # Faster equivalent, used by image and CSV analysis
    'fast':dict(name='fast',sha256=source(fast,*checked),steps='Same formula as features, computed with fewer array reductions')}

@functools.lru_cache
def commit():
    """Git commit of the running code, where known. File hashes stay authoritative."""
    if os.environ.get('BIOVISION_COMMIT'):
        return dict(commit=os.environ['BIOVISION_COMMIT'],modified=None)
    def git(*args):
        return subprocess.check_output(['git','-C',str(here),*args],text=True,stderr=subprocess.DEVNULL,timeout=5).strip()
    try:
        return dict(commit=git('rev-parse','HEAD'),modified=bool(git('status','--porcelain','--',*sources)))
    except (OSError,subprocess.SubprocessError):
        return dict(commit=None,modified=None)

def code():
    files={name:registry.digest(data) for name,data in sources.items()}
    return dict(sha256=identity(files),files=files,**commit())

@functools.lru_cache
def packages():
    """Installed versions of every pinned distribution, and those that differ from the pin."""
    pins=dict(line.split('==') for line in sources['requirements.txt'].decode().split())
    found={}
    for name in [*pins,'onnxruntime-gpu']:
        try:
            found[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name]=None
    # A CPU build of PyTorch reports 2.7.1+cpu for the pin 2.7.1
    return dict(packages=found,unpinned=[n for n,pin in pins.items() if (found[n] or '').split('+')[0]!=pin])

def environment(hardware):
    """Everything about the host that can change a result. Live GPU telemetry is left out."""
    env={k:v for k,v in hardware.items() if k!='gpu'}
    env['gpu']=hardware['gpu'] and {k:hardware['gpu'].get(k) for k in ('device','driver')}
    env['threads']={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')}
    env.update(packages())
    return dict(sha256=identity(env),**env)

def capture(hardware,kind='features'):
    """The parts of a provenance block that do not depend on the experiment."""
    return dict(schema=1,processing=processing[kind],code=code(),environment=environment(hardware))

def seal(record):
    """Set a digest over the rest of the record, to reveal later edits or corruption."""
    record['digest']=identity({k:v for k,v in record.items() if k!='digest'})
    return record

def sealed(record):
    return record.get('digest')==identity({k:v for k,v in record.items() if k!='digest'})

def conditions(p):
    """What must be unchanged for a measurement of an engine to stay valid, besides its models."""
    return dict(environment=p['environment']['sha256'],processing=p['processing']['sha256'],engines=p['code']['files']['engines.py'])

def stored(record):
    """Every stored object that a record refers to, as (path in an export, SHA-256)."""
    p=record['provenance']
    for v in [*p['models'],*p['outputs']]:
        yield f"artifacts/{v['model']}-v{v['version']}{Path(registry.seeds[v['model']]).suffix}",v['sha256']
    # Models trained inside a study. They belong to no release
    for a in p.get('artifacts',[]):
        yield 'research/'+a['name'],a['sha256']
    for s in p.get('splits',[]):
        yield f"splits/{s['source']}.npy",s['sha256']
    declared=record.get('study',{}).get('datasets',{})
    for d in p['datasets']:
        yield f"datasets/{d['name']}-v{d['version']}.npy",d['sha256']
        if declared.get(d['name'],{}).get('manifest'):
            yield f"datasets/{d['name']}-v{d['version']}.manifest.json",declared[d['name']]['manifest']
    for name,sha in p['code']['files'].items():
        yield 'code/'+name,sha

def missing(record):
    """What a passed study should contain but does not."""
    p,s=record['provenance'],record.get('study',{})
    results=s.get('results',{})
    parts={
        'datasets':(s.get('train',[])+s.get('external',[]),[d['name'] for d in p['datasets']]),
        'splits':(s.get('train',[]),[x['source'] for x in p.get('splits',[])]),
        'models':(s.get('train',[]),[a['source'] for a in p.get('artifacts',[])]),
        'evaluations':(s.get('train',[]),[e['source'] for e in results.get('evaluations',[])])}
    return [f'The study does not identify its {part}'+(f" for {', '.join(sorted(set(needed)-set(found)))}" if needed else '') for part,(needed,found) in parts.items() if not needed or set(needed)-set(found)]

# What a passed record of each kind must identify. Training uses no earlier model, so its models are outputs
required={
    'benchmark':('models','datasets','evaluations'),
    'acceleration':('models','datasets','evaluations'),
    'validation':('models','datasets','evaluations'),
    'conversion':('models','outputs','datasets','evaluations'),
    'training':('outputs','datasets','evaluations')}

def omissions(record):
    """References that a passed record of this kind should contain but does not."""
    p,kind=record['provenance'],record['kind']
    if kind=='study':
        return missing(record)
    if kind not in required:
        return [f'Unknown kind of experiment: {kind}']
    found=[f'The record does not identify its {part}' for part in required[kind] if not p[part]]
    models,data=[*p['models'],*p['outputs']],p['datasets']
    for item in p['evaluations']:
        for part,declared in (('model',models),('reference',models),('dataset',data)):
            if item[part] not in declared:
                found.append(f"The {part} of the {item['engine']} evaluation is not declared in the record")
    evaluated=[item['model'] for item in p['evaluations']]
    return found+[f"{v['model']} v{v['version']} was created but not evaluated" for v in p['outputs'] if v not in evaluated]

def trace(record):
    """Check that a record identifies its inputs, and that they are all still intact."""
    if 'provenance' not in record:
        return dict(id=record['id'],status=record['status'],complete=False,problems=['Recorded without full provenance. Data, processing and package versions were not identified'],provenance=None)
    problems=[]
    if not sealed(record):
        problems.append('The record does not match its own digest')
    p=record['provenance']
    if not p.get('code'):
        problems.append('Provenance could not be captured')
    else:
        for name,sha in stored(record):
            try:
                registry.get(sha)
            except registry.IntegrityError as exc:
                problems.append(f'{name}: {exc}')
        if record['status']=='passed':
            problems+=omissions(record)
    return dict(id=record['id'],status=record['status'],complete=not problems,problems=problems,provenance=p)

readme='''BioVision Inference Lab experiment export
Research use only. No clinical validation. Benchmarks use synthetic data. A study
declares the source and authorization of each dataset in record.json. Check them
before you share this file.

record.json     Original record with models, data, processing and environment
artifacts/      Exact model files
research/       Models trained by a study, if this is one
splits/         For each training source of a study, the sample identity and part
                (0 training, 1 validation, 2 calibration, 3 test) of every row
datasets/       Exact spectra: three reflectance columns, then the label. Study
                tables have more columns, named in record.json. Their manifests
                give the SHA-256 of every source file
code/           Source files that ran the experiment, with pinned requirements
MANIFEST.json   SHA-256 of every other file

With Python 3.12 and code/requirements.txt installed, run:
  python code/reproduce.py
It checks every file, then recomputes the recorded quality metrics. For a study,
add --retrain to train its models again as well.
It does not repeat other training, conversion or timing. Timing depends on the host.
'''

def bundle(record):
    """Return a self-contained zip of a passed experiment. Equal records give equal bytes."""
    if record['status']!='passed':
        raise registry.Conflict('Only passed experiments can be exported')
    checked=trace(record)
    if not checked['complete']:
        raise registry.Conflict('; '.join(checked['problems']))
    files={'record.json':json.dumps(record,indent=1,allow_nan=False).encode(),'README.txt':readme.encode()}
    files.update({name:registry.get(sha) for name,sha in stored(record)})
    files['MANIFEST.json']=json.dumps({name:registry.digest(data) for name,data in sorted(files.items())},indent=1).encode()
    out=io.BytesIO()
    # Uncompressed with a fixed date, so the archive depends only on its contents
    with zipfile.ZipFile(out,'w',zipfile.ZIP_STORED) as z:
        for name,data in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name,(1980,1,1,0,0,0)),data)
    return out.getvalue()
