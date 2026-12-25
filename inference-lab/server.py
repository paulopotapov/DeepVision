from optimize_pre import fast
import contextlib,fcntl,functools,io,logging,sqlite3,threading,uuid,datetime
from typing import Annotated,Literal
from fastapi import FastAPI,HTTPException,Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse,Response
from pydantic import BaseModel,ConfigDict,Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image
from engines import *
from spectral import train
from datasets import decode
import acceleration,datasets,provenance,research

app=FastAPI(title='BioVision Inference Lab')
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])
lock=threading.Lock()
root=Path('experiments')
root.mkdir(exist_ok=True)
active_job=None
from fastapi.responses import JSONResponse

@app.middleware("http")
async def local_only(request,call_next):
    origin=request.headers.get("origin")
    if request.method=="POST" and origin and origin!=str(request.base_url).rstrip("/"):
        return JSONResponse({"detail":"Cross-origin request rejected"},status_code=403)
    return await call_next(request)

def failure(status,message=None):
    async def respond(request,exc):
        return JSONResponse({'detail':message or str(exc.args[0])},status_code=status)
    return respond

app.add_exception_handler(registry.NotFound,failure(404))
app.add_exception_handler(registry.Conflict,failure(409))
app.add_exception_handler(registry.IntegrityError,failure(503))
app.add_exception_handler(sqlite3.Error,failure(503,'Model registry unavailable'))

def save(record):
    provenance.seal(record)
    path=root/(record['id']+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,allow_nan=False))
    tmp.replace(path)

def recover():
    """Mark jobs that a stopped process left running. Skip this while another process is working."""
    with exclusive('recovery'):
        for path in root.glob('*.json'):
            rec=json.loads(path.read_text())
            if rec['status']=='running':
                rec.update(status='interrupted')
                save(rec)

@app.get('/api/health')
def health():
    return {'live':True}

@app.get('/api/ready')
def ready():
    try:
        load('torch')(features(simulate(1,1)[0]))
    except Exception:
        raise HTTPException(503,'Reference unavailable')
    return {'ready':True}

def records():
    for path in root.glob('*.json'):
        yield json.loads(path.read_text())

def state(k,release,history=None):
    """Whether an engine may be used here: unavailable, experimental or validated. Returns (state, certificate)."""
    if not available(k,release):
        return 'unavailable',None
    if k not in accelerated:
        return 'validated',None
    found=acceleration.certificate(k,active(k,release),active('torch',release),records() if history is None else history,provenance.conditions(provenance.capture(host())))
    return 'validated' if found and found['equivalent'] else 'experimental',found

@app.get('/api/status')
def status():
    release=registry.current()
    states={k:state(k,release) for k in files}
    history=[]
    for path in sorted(root.glob('*.json'),key=lambda f:f.stat().st_mtime,reverse=True):
        r=json.loads(path.read_text())
        for row in r.get('results',[]):
            row.pop('raw_ms',None)
        # The full block is in the report. Models and datasets are enough for the interface
        if 'provenance' in r:
            r['provenance']={k:v for k,v in r['provenance'].items() if k in ('release','models','outputs','datasets')}
        if 'study' in r:
            r['study']={k:v for k,v in r['study'].items() if k in ('train','external')}
        # Shown from the full report
        r.pop('acceleration',None)
        history.append(r)
    engines={}
    for k,f in files.items():
        v=release['members'].get(models[k],{})
        engines[k]=dict(file=f,available=states[k][0]!='unavailable',accelerated=k in accelerated,state=states[k][0],certificate=states[k][1],bytes=v.get('bytes'),version=v.get('version'),sha256=v.get('sha256'))
    return dict(hardware=hardware(),active=active_job,history=history,release=release['id'],models=engines)

@app.get('/api/report/{key}')
def report(key:uuid.UUID):
    path=root/(key.hex+'.json')
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path,filename=path.name)

def record(key):
    path=root/(uuid.UUID(str(key)).hex+'.json')
    if not path.exists():
        raise registry.NotFound('Unknown experiment')
    return json.loads(path.read_text())

@app.get('/api/trace/{key}')
def trace(key:uuid.UUID):
    return provenance.trace(record(key))

@app.get('/api/export/{key}')
def export(key:uuid.UUID):
    return Response(provenance.bundle(record(key)),media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="biovision-{key.hex}.zip"'})

@app.get('/api/registry')
def registry_overview():
    return registry.overview()

@app.get('/api/registry/verify')
def verify():
    problems=registry.verify()
    return dict(intact=not problems,problems=problems)

Number=Annotated[int,Field(ge=1,le=2**31)]
Note=Annotated[str,Field(max_length=200)]

class Promotion(BaseModel):
    model_config=ConfigDict(extra='forbid')
    members:Annotated[dict[Literal['torch','tree','onnx','fused','int8'],Number],Field(min_length=1)]
    expected:Number|None=None
    note:Note=''

class Rollback(BaseModel):
    model_config=ConfigDict(extra='forbid')
    release:Number
    expected:Number|None=None
    note:Note=''

@app.post('/api/registry/promote')
def promote(body:Promotion):
    with exclusive('promotion'):
        registry.promote(body.members,provenance.processing['features']['sha256'],body.expected,body.note)
        return registry.overview()

@app.post('/api/registry/rollback')
def rollback(body:Rollback):
    with exclusive('rollback'):
        registry.rollback(body.release,body.expected,body.note)
        return registry.overview()

@app.post('/api/registry/validate/{key}/{number}')
def revalidate(key:Literal['torch','tree','onnx','fused','int8'],number:Number,reference:Number|None=None):
    registry.version(key,number)
    if reference:
        registry.version('torch',reference)
    return experiment('validation',[key],0,source=number,reference=reference)

@contextlib.contextmanager
def exclusive(kind):
    """Run one job at a time, also across processes that share the experiments folder."""
    global active_job
    if not lock.acquire(False):
        raise HTTPException(409,'Engine busy')
    try:
        with open(root/'.lock','w') as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise HTTPException(409,'Engine busy in another process')
            active_job=kind
            yield
    finally:
        active_job=None
        lock.release()

def add_refs(p,part,*items):
    """Record the identity of models or datasets once each."""
    for item in items:
        if registry.ref(item) not in p[part]:
            p[part].append(registry.ref(item))

def measure(r,p,keys,batch,release):
    add_refs(p,'models',*(active(k,release) for k in keys),active('torch',release))
    add_refs(p,'datasets',dataset('test')[2])
    save(r)
    r['results']=[benchmark(k,batch,release=release) for k in keys]
    for row in r['results']:
        p['evaluations'].append(dict(engine=row['engine'],model=registry.ref(active(row['engine'],release)),reference=registry.ref(active('torch',release)),dataset=p['datasets'][0],batch=batch,metrics={k:row[k] for k in metric_names}))

def check(r,p,versions,torch_version):
    """Validate versions, keep every outcome in the registry, and fail if any gate failed."""
    x,y,data=dataset('validation')
    add_refs(p,'datasets',data)
    failures=[]
    for v in versions:
        reference=v if v['model']=='torch' else torch_version
        passed,metrics,error=assess(v,reference,x,y)
        registry.add_validation(v,reference if v['model'] in registry.derived else None,p['processing']['sha256'],passed,r['id'],dict(metrics=metrics,gate=gates[v['model']],error=error,dataset=registry.ref(data),code=p['code']['sha256'],environment=p['environment']['sha256']))
        if metrics:
            r['validation']=metrics
            p['evaluations'].append(dict(engine=v['model'],model=registry.ref(v),reference=registry.ref(reference),dataset=registry.ref(data),batch=len(x),metrics=metrics))
        if not passed:
            failures.append(f"{v['model']} v{v['version']} failed validation: {error}")
    if failures:
        raise ValueError('; '.join(failures))

def register(r,p,model,data,origin,method,**detail):
    v=registry.add_version(model,data,origin,r['id'],dict(**method,**detail,processing=p['processing']['sha256'],code=p['code']['sha256'],environment=p['environment']['sha256']))
    add_refs(p,'outputs',v)
    return v

def make_conversion(r,p,key,source,reference,release):
    kind='torch' if key=='onnx' else 'onnx'
    parent=registry.version(kind,source) if source else active(kind,release)
    torch_version=parent if kind=='torch' else registry.version('torch',reference) if reference else registry.torch_reference(parent) or active('torch',release)
    add_refs(p,'models',parent,torch_version)
    spectra,used=None,[]
    if key=='int8':
        spectra,_,data=dataset('calibration')
        add_refs(p,'datasets',data)
        used=[registry.ref(data)]
    save(r)
    made,method=convert(key,parent,spectra)
    v=register(r,p,key,made,'converted',method,parents=[registry.ref(parent)],torch=registry.ref(torch_version),datasets=used)
    check(r,p,[v],torch_version)

def make_training(r,p):
    x,y,data=dataset('training')
    a,b,selection=dataset('validation')
    add_refs(p,'datasets',data,selection)
    save(r)
    made=[register(r,p,model,contents,'trained',method,datasets=[registry.ref(data),registry.ref(selection)]) for model,(contents,method) in train(x,y,a,b).items()]
    check(r,p,made,made[0])

def make_validation(r,p,key,source,reference,release):
    v=registry.version(key,source)
    torch_version=v if key=='torch' else registry.version('torch',reference) if reference else registry.torch_reference(v) or active('torch',release)
    add_refs(p,'models',v,torch_version)
    save(r)
    check(r,p,[v],torch_version)

def make_study(r,p,train,external):
    """Train and compare research models. They become candidates that no release can contain."""
    rows=[*train,*external]
    add_refs(p,'datasets',*rows)
    r['study']=dict(protocol=research.protocol,train=[d['name'] for d in train],external=[d['name'] for d in external],datasets={d['name']:d['detail'] for d in rows})
    save(r)
    data=[datasets.Data(d['name'],registry.get(d['sha256']),d['detail']['columns']) for d in rows]
    train,external=data[:len(train)],data[len(train):]
    # Protocol and splits are on record before any model exists
    splits=research.check(train,external,research.protocol)
    p['splits']=[dict(source=n,sha256=registry.put(datasets.freeze(**s)),parts=dict(zip(datasets.parts,np.bincount(s['part'],minlength=4).tolist()))) for n,s in splits.items()]
    save(r)
    splits={s['source']:datasets.thaw(registry.get(s['sha256'])) for s in p['splits']}
    made=research.fit(train,external,splits=splits)
    p['artifacts']=[dict(name=f"{source}-{family}-{i}.{'ubj' if family=='tree' else 'pt'}",source=source,family=family,sha256=registry.put(data)) for (source,family),members in made.items() for i,data in enumerate(members)]
    trained={d['name']:registry.ref(d) for d in rows}
    registry.add_candidates(r['id'],[dict(a,dataset=trained[a['source']],split=next(s['sha256'] for s in p['splits'] if s['source']==a['source']),processing=p['processing']['sha256'],code=p['code']['sha256'],environment=p['environment']['sha256']) for a in p['artifacts']])
    save(r)
    r['study']['results']=research.analyse(made,train,external,splits=splits)

def make_acceleration(r,p,keys,release):
    """Measure engines in isolated processes. One that fails is reported next to the others."""
    keys=['torch']+[k for k in keys if k!='torch']
    chosen={k:active(k,release) for k in keys}
    add_refs(p,'models',*chosen.values())
    add_refs(p,'datasets',dataset('test')[2])
    save(r)
    data=p['datasets'][0]
    r['acceleration']=found=acceleration.run({k:(v['sha256'],chosen['torch']['sha256']) for k,v in chosen.items()},data['sha256'])
    for row in found['engines']:
        if 'metrics' in row:
            p['evaluations'].append(dict(engine=row['engine'],model=registry.ref(chosen[row['engine']]),reference=registry.ref(chosen['torch']),dataset=data,batch=acceleration.protocol['cold_batch'],metrics=row['metrics']))
    if not found['engines'][0]['equivalent']:
        raise ValueError(f"The reference engine failed: {found['engines'][0]['error']}")

def experiment(kind,keys,batch,source=None,reference=None,chosen=None):
    """Run one job and keep its record, whatever the outcome.

    `source` is the version to convert or validate. `reference` is the PyTorch version to compare with.
    `chosen` holds the training and external datasets of a study.
    """
    with exclusive(kind):
        p=dict(models=[],outputs=[],datasets=[],evaluations=[])
        r=dict(id=uuid.uuid4().hex,date=datetime.datetime.now(datetime.timezone.utc).isoformat(),kind=kind,status='running',hardware=hardware(),keys=keys,batch=batch,dataset='declared' if kind=='study' else 'synthetic v1',results=[],provenance=p)
        save(r)
        try:
            p.update(provenance.capture(r['hardware']))
            for data in provenance.sources.values():
                registry.put(data)
            release=registry.current()
            p['release']=release['id']
            if kind=='benchmark':
                measure(r,p,keys,batch,release)
            elif kind=='acceleration':
                make_acceleration(r,p,keys,release)
            elif kind=='conversion':
                make_conversion(r,p,keys[0],source,reference,release)
            elif kind=='validation':
                make_validation(r,p,keys[0],source,reference,release)
            elif kind=='training':
                make_training(r,p)
            elif kind=='study':
                make_study(r,p,*chosen)
            else:
                raise ValueError(f'Unknown experiment {kind}')
            r['status']='passed'
        except Exception as exc:
            logging.exception('Experiment failed')
            r.update(status='failed',error=str(exc)[:400])
        save(r)
        return r

@app.post('/api/benchmark')
def bench(keys:list[str],batch:int=256):
    if batch not in (1,16,64,256,1024,4096):
        raise HTTPException(422,"Unsupported batch")
    if not keys or len(keys)>len(files) or len(set(keys))!=len(keys) or any(k not in files or not available(k) for k in keys):
        raise HTTPException(422,'Unknown, duplicate or unavailable engine')
    return experiment('benchmark',keys,batch)

@app.post('/api/acceleration')
def accelerate(keys:list[str]|None=None):
    """Measure engines, by default every one that this computer can run. A passed result validates an accelerated engine here."""
    if keys is None:
        keys=[k for k in files if available(k)]
    if not keys or len(set(keys))!=len(keys) or any(k not in files or not available(k) for k in keys):
        raise HTTPException(422,'Unknown, duplicate or unavailable engine')
    return experiment('acceleration',keys,0)

@app.post('/api/convert/{key}')
def optimize(key:Literal['onnx','fused','int8'],source:Number|None=None):
    """Create a validated candidate from a PyTorch (onnx) or ONNX (fused, int8) version, by default the active one."""
    if source:
        registry.version('torch' if key=='onnx' else 'onnx',source)
    return experiment('conversion',[key],0,source=source)

@functools.lru_cache(maxsize=4)
def detector(training,calibration):
    """Training range of a model, from the stored sets it was made with, or from the documented ones."""
    if training:
        parts=[np.load(io.BytesIO(registry.get(sha)),allow_pickle=False)[:,:3] for sha in (training,calibration)]
    else:
        parts=[simulate(*sets[role])[0] for role in ('training','validation')]
    return research.Detector(*map(features,parts))

def training_range(v,release,z):
    """Which spectra are unlike those that a model was trained on. Returns (summary, flags)."""
    if v['model'] in registry.derived:
        v=registry.torch_reference(v) or active('torch',release)
    used=v['detail'].get('datasets')
    if used and len(used)==2:
        found,names=detector(used[0]['sha256'],used[1]['sha256']),[f"{d['name']} v{d['version']}" for d in used]
    elif v['sha256']==shipped.get(v['model']):
        found,names=detector(None,None),['synthetic-training','synthetic-validation']
    else:
        return dict(known=False,reason='The training data of this model were not recorded'),None
    flags=found.outside(z)
    return dict(known=True,recorded=bool(used),training=names[0],calibration=names[1],quantile=research.protocol['detector']['quantile'],outside=int(flags.sum()),share=float(flags.mean())),flags.astype(int).tolist()

@functools.lru_cache
def host():
    return hardware()

def analyze(data,fmt,k):
    with exclusive('inference'):
        return infer_map(data,fmt,k)

def infer_map(data,fmt,k):
    try:
        start=time.perf_counter()
        cube=decode(data,fmt)
        z=fast(cube.reshape(-1,3))
        release=registry.current()
        v=active(k,release)
        run=load(k,v)
        raw=predict(run,(z[i:i+4096] for i in range(0,len(z),4096)))
        out=postprocess(raw,len(z)).ravel()
        elapsed=(time.perf_counter()-start)*1000
        shift,flags=training_range(v,release,z)
        source=dict(format=fmt,sha256=None if fmt=='sample' else registry.digest(data),decoded_sha256=registry.digest(cube.tobytes()),shape=list(cube.shape),dtype=str(cube.dtype))
        identified=dict(**provenance.capture(host(),'fast'),release=release['id'],models=[registry.ref(v)],input=source)
        return dict(width=cube.shape[1],height=cube.shape[0],preview_peak=float(cube.max()),input=np.rint(cube/cube.max()*255).astype('uint8').ravel().tolist(),map=out.tolist(),raw=raw.ravel().tolist(),out_of_range=out_of_range(raw),training_range=shift,outside=flags,mean=float(out.mean()),ms=elapsed,engine=k,source=fmt,provenance=identified)
    except (ValueError,OSError,Image.DecompressionBombError) as e:
        raise HTTPException(422,str(e))
    except (registry.IntegrityError,sqlite3.Error):
        raise
    except Exception:
        logging.exception('Inference failed')
        raise HTTPException(500,'Inference failed')

async def upload(request):
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>4194304:
            raise HTTPException(413,'4 MiB limit')
        data.extend(chunk)
    return bytes(data)

@app.post('/api/infer/{k}')
async def infer(request:Request,k:str,fmt:Literal['sample','csv','image']='sample'):
    if k not in files or not available(k):
        raise HTTPException(422,'Unavailable engine')
    if (await run_in_threadpool(state,k,registry.current()))[0]!='validated':
        raise HTTPException(422,'Experimental engine. Measure it on this computer before using it for analysis')
    return await run_in_threadpool(analyze,await upload(request),fmt,k)

# Research

class DatasetChoice(BaseModel):
    model_config=ConfigDict(extra='forbid')
    name:Annotated[str,Field(max_length=60)]
    version:Number|None=None

class Study(BaseModel):
    model_config=ConfigDict(extra='forbid')
    train:Annotated[list[DatasetChoice],Field(min_length=1,max_length=4)]
    external:Annotated[list[DatasetChoice],Field(max_length=8)]=[]

def choose(item):
    if item.name==datasets.generated and item.version is None:
        return datasets.analytic()
    found=registry.dataset(item.name,item.version)
    if found['detail'].get('role')!='research':
        raise HTTPException(422,f'{item.name} is not a research dataset')
    return found

@app.post('/api/research/study')
def study(body:Study):
    chosen=[[choose(d) for d in part] for part in (body.train,body.external)]
    return experiment('study',[f"{d['name']} v{d['version']}" for d in chosen[0]],0,chosen=chosen)

@app.get('/api/research')
def research_overview():
    """Research datasets and the protocol that every study follows."""
    return dict(generated=datasets.generated,protocol=research.protocol,datasets=[d for d in registry.overview()['datasets'] if d['detail'].get('role')=='research'])

def import_upload(data,fmt,name,declared):
    try:
        datasets.check_name(name)
        made=datasets.spectra_csv(data,name) if fmt=='csv' else datasets.image(data,name)
        return datasets.register(name,made,**declared)
    except (ValueError,OSError,Image.DecompressionBombError) as e:
        raise HTTPException(422,str(e))

@app.post('/api/research/import')
async def import_dataset(request:Request,name:str,fmt:Literal['csv','image'],kind:Literal['simulated','phantom','measured'],source:str,authorization:str,non_patient:bool):
    """Store uploaded spectra as a research dataset. The declaration is kept with every version."""
    return await run_in_threadpool(import_upload,await upload(request),fmt,name,dict(kind=kind,source=source,authorization=authorization,non_patient=non_patient))

try:
    recover()
except HTTPException:
    logging.warning('Another process is working, so interrupted jobs were not checked')
try:
    registry.adopt()
except (OSError,sqlite3.Error,RuntimeError):
    # Keep the process up, so that readiness and the interface can report the problem
    logging.exception('Model registry unavailable')
app.mount('/',StaticFiles(directory=Path(__file__).parent/'frontend',html=True))
