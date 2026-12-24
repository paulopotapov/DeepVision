from optimize_pre import fast
import io,logging,threading,uuid,datetime
from typing import Literal
from fastapi import FastAPI,HTTPException,Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from PIL import Image
from engines import *
from spectral import scene

app=FastAPI(title='BioVision Inference Lab')
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])
lock=threading.Lock()
root=Path('experiments')
root.mkdir(exist_ok=True)
active=None
from fastapi.responses import JSONResponse

@app.middleware("http")
async def local_only(request,call_next):
    origin=request.headers.get("origin")
    if request.method=="POST" and origin and origin!=str(request.base_url).rstrip("/"):
        return JSONResponse({"detail":"Cross-origin request rejected"},status_code=403)
    return await call_next(request)

def save(record):
    path=root/(record['id']+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,allow_nan=False))
    tmp.replace(path)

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

@app.get('/api/status')
def status():
    history=[]
    for path in sorted(root.glob('*.json'),key=lambda f:f.stat().st_mtime,reverse=True):
        r=json.loads(path.read_text())
        for row in r.get('results',[]):
            row.pop('raw_ms',None)
        history.append(r)
    return dict(hardware=hardware(),active=active,history=history,models={k:dict(file=f,available=available(k),bytes=artifact(k).stat().st_size if artifact(k).exists() else None) for k,f in files.items()})

@app.get('/api/report/{key}')
def report(key:uuid.UUID):
    path=root/(key.hex+'.json')
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path,filename=path.name)

def experiment(kind,keys,batch):
    global active
    if not lock.acquire(False):
        raise HTTPException(409,'Engine busy')
    active=kind
    try:
        r=dict(id=uuid.uuid4().hex,date=datetime.datetime.now(datetime.timezone.utc).isoformat(),kind=kind,status='running',hardware=hardware(),keys=keys,batch=batch,dataset='synthetic v1',results=[])
        save(r)
        try:
            if kind=='conversion':
                r['validation']=convert(keys[0])
            else:
                r['results']=[benchmark(k,batch) for k in keys]
            r['status']='passed'
        except Exception as exc:
            logging.exception('Experiment failed')
            r.update(status='failed',error=str(exc)[:400])
        save(r)
        return r
    finally:
        active=None
        lock.release()

@app.post('/api/benchmark')
def bench(keys:list[str],batch:int=256):
    if batch not in (1,16,64,256,1024,4096):
        raise HTTPException(422,"Unsupported batch")
    if not keys or len(keys)>len(files) or len(set(keys))!=len(keys) or any(k not in files or not available(k) for k in keys):
        raise HTTPException(422,'Unknown, duplicate or unavailable engine')
    return experiment('benchmark',keys,batch)

@app.post('/api/convert/{key}')
def optimize(key:Literal['onnx','fused','int8']):
    return experiment('conversion',[key],0)

def decode(data,fmt):
    if fmt=='sample':
        return scene()
    if fmt=='csv':
        a=np.loadtxt(io.BytesIO(data),delimiter=',',dtype='f',ndmin=2)
        if not 1<=len(a)<=262144 or a.shape[1]!=3:
            raise ValueError('Use 1–262144 rows of three columns')
        return a.reshape(-1,1,3)
    with Image.open(io.BytesIO(data),formats=['PNG','TIFF']) as im:
        if im.mode!='RGB' or max(im.size)>1024 or im.width*im.height>262144 or getattr(im,'n_frames',1)!=1:
            raise ValueError('Use a single RGB frame up to 1024 per side and 262144 pixels')
        return np.asarray(im,dtype='f')/255

def analyze(data,fmt,k):
    if not lock.acquire(False):
        raise HTTPException(409,'Engine busy')
    try:
        start=time.perf_counter()
        cube=decode(data,fmt)
        z=fast(cube.reshape(-1,3))
        run=load(k)
        raw=np.concatenate([run(z[i:i+4096]) for i in range(0,len(z),4096)])
        out=postprocess(raw,len(z)).ravel()
        elapsed=(time.perf_counter()-start)*1000
        return dict(width=cube.shape[1],height=cube.shape[0],preview_peak=float(cube.max()),input=np.rint(cube/cube.max()*255).astype('uint8').ravel().tolist(),map=out.tolist(),raw=raw.ravel().tolist(),out_of_range=out_of_range(raw),mean=float(out.mean()),ms=elapsed,engine=k,source=fmt)
    except (ValueError,OSError,Image.DecompressionBombError) as e:
        raise HTTPException(422,str(e))
    except Exception:
        logging.exception('Inference failed')
        raise HTTPException(500,'Inference failed')
    finally:
        lock.release()

@app.post('/api/infer/{k}')
async def infer(request:Request,k:str,fmt:Literal['sample','csv','image']='sample'):
    if k not in files or not available(k):
        raise HTTPException(422,'Unavailable engine')
    data=bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>4194304:
            raise HTTPException(413,'4 MiB limit')
        data.extend(chunk)
    return await run_in_threadpool(analyze,bytes(data),fmt,k)

app.mount('/',StaticFiles(directory=Path(__file__).parent/'frontend',html=True))
