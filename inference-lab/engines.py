import inspect, io, tempfile, subprocess, json, platform, time
from pathlib import Path
import numpy as np
import torch, onnxruntime as rt, onnx, psutil
from spectral import features,simulate,reference,sets,xgb
import registry

files={'torch':'base.pt','tree':'tree.ubj','onnx':'base.onnx','fused':'optimized.onnx','int8':'static.onnx','cuda':'base.pt','half':'base.pt','ort_gpu':'base.onnx','trt':'base.onnx','mps':'base.pt','mps_half':'base.pt','coreml':'base.onnx'}
gpu={'cuda','half','ort_gpu','trt'}
apple={'mps','mps_half','coreml'}
accelerated=gpu|apple
providers={'ort_gpu':'CUDAExecutionProvider','trt':'TensorrtExecutionProvider','coreml':'CoreMLExecutionProvider'}
# ML Program keeps FP32 on the CPU and GPU. The Neural Engine is left out because it computes in FP16 only
options={'coreml':{'ModelFormat':'MLProgram','MLComputeUnits':'CPUAndGPU'}}
devices={'cuda':'cuda','half':'cuda','mps':'mps','mps_half':'mps'}
# Accelerated engines run the same artifacts as the CPU ones
models={**{k:k for k in registry.seeds},**{k:'onnx' if k in providers else 'torch' for k in accelerated}}
# Largest accepted difference between raw outputs and the CPU PyTorch reference, see docs/BIL-005.md
limits={'torch':1e-5,'onnx':1e-5,'fused':1e-5,'int8':.06,'cuda':.001,'ort_gpu':.001,'trt':.001,'mps':.001,'coreml':.001,'half':.01,'mps_half':.01}
# A version may be promoted only within these limits, measured on the validation set
gates={'torch':{'mae':.06},'tree':{'mae':.06},'onnx':{'max_delta':1e-5,'mae_change':.003},'fused':{'max_delta':1e-5,'mae_change':.003},'int8':{'max_delta':.06,'mae_change':.003}}

# Files that this repository ships, trained as docs/ARCHITECTURE.md describes. The registry has no record of it
shipped={'torch':'9ac69fa62d571736ed26dde7d4b860b83aad31088aa6922e4f11b70ef6fbe3f5','tree':'307efb80d9115a732d1b13ddd99e3f43dd997d71d931293b52ffdd33dd34ffb6'}

def active(key,release=None):
    """The version that an engine runs in a release, by default the active one."""
    found=(release or registry.current())['members'].get(models[key])
    if not found:
        raise ValueError(f'No active version of {models[key]}')
    return found

def artifact(key):
    return registry.path(active(key)['sha256'])

def monitor():
    try:
        row=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'],timeout=2,text=True).strip().split(', ')
        return dict(zip(['device','driver','utilization_pct','used_MiB','total_MiB','temperature_C'],row))
    except (OSError,subprocess.SubprocessError):
        return None

def hardware():
    cpu=platform.processor()
    if platform.system()=='Darwin':
        cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    elif Path('/proc/cpuinfo').exists():
        # platform.processor() names only the architecture on Linux. ARM has no model name here
        names=[line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')]
        cpu=names[0] if names else cpu or platform.machine()
    return dict(cpu=cpu,os=platform.platform(),ram_GiB=round(psutil.virtual_memory().total/2**30,2),python=platform.python_version(),torch=torch.__version__,ort=rt.__version__,cuda=torch.version.cuda,mps=torch.backends.mps.is_available(),providers=rt.get_available_providers(),gpu=monitor())

def usable(k):
    """Whether this host can run an engine, whatever its artifact."""
    if k in gpu and not torch.cuda.is_available() or devices.get(k)=='mps' and not torch.backends.mps.is_available():
        return False
    return k not in providers or providers[k] in rt.get_available_providers()

def synchronize(k):
    """Wait until the device of a PyTorch engine is idle."""
    if k in gpu:
        torch.cuda.synchronize()
    elif k in devices:
        torch.mps.synchronize()

def available(k,release=None):
    found=(release or registry.current())['members'].get(models[k])
    return bool(found) and registry.path(found['sha256']).exists() and usable(k)

def load(k,version=None):
    """Build an engine from the verified bytes of a version, by default the active one."""
    if not usable(k):
        raise ValueError('Backend unavailable')
    return build(k,registry.get((version or active(k))['sha256']))

def build(k,data,threads=1,level=None,profile=None):
    """Build an engine from model bytes. The returned function carries its PyTorch `model` or ONNX Runtime `session`.

    `threads`, `level` (graph optimization) and `profile` (file prefix) apply to ONNX Runtime and serve measurements.
    """
    if k=='tree':
        m=xgb.Booster(params={"nthread":1})
        m.load_model(bytearray(data))
        return lambda x:m.inplace_predict(x).reshape(-1,1)
    if models[k]=='torch':
        m=reference(io.BytesIO(data))
        if k in devices:
            m.to(devices[k])
        if k in ('half','mps_half'):
            m.half()
        @torch.inference_mode()
        def run(x):
            z=torch.from_numpy(x).to(next(m.parameters()))
            return m(z).float().cpu().numpy()
        run.model=m
        return run
    opt=rt.SessionOptions()
    opt.intra_op_num_threads=threads
    opt.graph_optimization_level=getattr(rt.GraphOptimizationLevel,level or ('ORT_DISABLE_ALL' if k=='onnx' else 'ORT_ENABLE_ALL'))
    if profile:
        opt.enable_profiling=True
        opt.profile_file_prefix=profile
    p=providers.get(k,'CPUExecutionProvider')
    if k in accelerated:
        opt.add_session_config_entry('session.disable_cpu_ep_fallback','1')
    s=rt.InferenceSession(data,opt,providers=[(p,options.get(k,{}))])
    s.disable_fallback()
    if s.get_providers()[0]!=p:
        raise RuntimeError('Provider mismatch')
    def run(x):
        return s.run(None,{'bands':x})[0]
    run.session=s
    return run

def validate(raw,n):
    """Return a raw engine output unchanged if it holds one finite value for each of n spectra."""
    if raw.shape!=(n,1):
        raise ValueError(f'Invalid prediction shape {raw.shape}, expected {(n,1)}')
    if not np.isfinite(raw).all():
        raise ValueError('Non-finite prediction')
    return raw

def postprocess(raw,n):
    """Validate a raw engine output for n spectra, then limit it to the fraction range.

    Raw outputs are never modified. Validation precedes clipping because
    clipping would turn an infinite prediction into a plausible 0 or 1.
    """
    return validate(raw,n).clip(0,1)

def predict(run,batches):
    """Join raw outputs, checking each against its own batch.

    Checking only the joined length would miss errors that cancel out across batches.
    """
    return np.concatenate([validate(run(z),len(z)) for z in batches])

def out_of_range(raw):
    return int(((raw<0)|(raw>1)).sum())

metric_names=('mae','rmse','mae_change','max_delta','raw_mae','raw_rmse','raw_min','raw_max','out_of_range')

def compare(raw,ref,y):
    """Quality of the post-processed output and numerical agreement of the raw one."""
    out,base=postprocess(raw,len(y)),postprocess(ref,len(y))
    return dict(mae=float(abs(out-y).mean()),rmse=float(np.sqrt(((out-y)**2).mean())),mae_change=float(abs(out-y).mean()-abs(base-y).mean()),max_delta=float(abs(raw-ref).max()),raw_mae=float(abs(raw-y).mean()),raw_rmse=float(np.sqrt(((raw-y)**2).mean())),raw_min=float(raw.min()),raw_max=float(raw.max()),out_of_range=out_of_range(raw))

def evaluate(run,ref,x,y,batch):
    """Quality of an engine over a whole dataset, against labels and a reference engine."""
    raw=predict(run,(features(xx) for xx in np.split(x,len(x)//batch)))
    return compare(raw,ref(features(x)),y)

def dataset(role):
    """Generate a synthetic set and register its exact contents. Returns x, y and its version."""
    seed,n=sets[role]
    x,y=simulate(seed,n)
    buf=io.BytesIO()
    np.save(buf,np.hstack([x,y]))
    detail=dict(role=role,source='synthetic',generator='spectral.simulate',generator_sha256=registry.digest(inspect.getsource(simulate).encode()),seed=seed,rows=n,columns=['660 nm','730 nm','850 nm','label'])
    return x,y,registry.add_dataset('synthetic-'+role,buf.getvalue(),detail)

def convert(k,source,x=None):
    """Convert a stored version and return the new contents with a description of the method.

    `onnx` starts from PyTorch, the others from ONNX. Only `int8` needs calibration spectra x.
    Nothing is registered or activated here.
    """
    if k not in registry.derived:
        raise ValueError('Unsupported conversion')
    data=registry.get(source['sha256'])
    with tempfile.TemporaryDirectory() as d:
        path=d+'/new.onnx'
        if k=='onnx':
            method=dict(method='torch.onnx.export',opset=17)
            torch.onnx.export(reference(io.BytesIO(data)),torch.ones(2,3),path,input_names=['bands'],output_names=['estimate'],dynamic_axes={'bands':{0:'N'},'estimate':{0:'N'}},opset_version=17)
        elif k=='fused':
            method=dict(method='ONNX Runtime graph optimization',level='extended')
            opt=rt.SessionOptions()
            opt.optimized_model_filepath=path
            opt.graph_optimization_level=rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            rt.InferenceSession(data,opt,providers=['CPUExecutionProvider'])
        else:
            from onnxruntime.quantization import quantize_static, CalibrationDataReader,QuantType
            method=dict(method='Static QDQ quantization',weights='int8 per channel',activations='int8',calibration_batches=16)
            class Reader(CalibrationDataReader):
                batches=iter(np.split(features(x),16))
                def get_next(self):
                    x=next(self.batches,None)
                    return None if x is None else {'bands':x}
            Path(d+'/source.onnx').write_bytes(data)
            quantize_static(d+'/source.onnx',path,Reader(),activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True)
        onnx.checker.check_model(path)
        return Path(path).read_bytes(),method

def assess(version,torch_version,x,y):
    """Measure a version on validation data against its gate. Returns (passed, metrics, error)."""
    model=version['model']
    try:
        metrics=evaluate(load(model,version),load('torch',torch_version),x,y,len(x))
    except registry.IntegrityError:
        raise
    except Exception as exc:
        # An artifact that cannot run or returns invalid values has failed validation
        return False,{},str(exc)[:400]
    exceeded=[f'{name} {metrics[name]:.6g} is above {limit}' for name,limit in gates[model].items() if metrics[name]>limit]
    return not exceeded,metrics,'; '.join(exceeded)

def benchmark(k,batch,reps=50,release=None):
    release=release or registry.current()
    version=active(k,release)
    x,y=simulate(*sets['test'])
    ref=load('torch',active('torch',release))
    start=time.perf_counter_ns()
    run=load(k,version)
    loading=(time.perf_counter_ns()-start)/1e6
    if k in gpu:
        torch.cuda.reset_peak_memory_stats()
    rows=[]
    for i in range(reps+5):
        a=time.perf_counter_ns()
        z=features(x[:batch])
        b=time.perf_counter_ns()
        pred=run(z)
        synchronize(k)
        c=time.perf_counter_ns()
        postprocess(pred,batch)
        e=time.perf_counter_ns()
        if i>=5:
            rows.append([(b-a)/1e6,(c-b)/1e6,(e-c)/1e6,(e-a)/1e6])
    pre,lat,post,total=np.array(rows).T
    quality=evaluate(run,ref,x,y,batch)
    if k in limits and (quality['max_delta']>limits[k] or quality['mae_change']>.003):
        raise ValueError(f'Quality gate failed {quality}')
    return dict(engine=k,batch=batch,load_ms=loading,p50=float(np.median(lat)),p95=float(np.percentile(lat,95)),p99=float(np.percentile(lat,99)),mean_ms=float(lat.mean()),pre_ms=float(pre.mean()),post_ms=float(post.mean()),e2e_ms=float(total.mean()),spectra_s=int(batch*1000/total.mean()),rss_MiB=psutil.Process().memory_info().rss/2**20,torch_peak_bytes=torch.cuda.max_memory_allocated() if devices.get(k)=='cuda' else None,device_sample=monitor() if k in gpu else None,model=version['model'],version=version['version'],bytes=version['bytes'],sha256=version['sha256'],raw_ms=rows,**quality)

if __name__=='__main__':
    # Registers and validates new candidates from the active PyTorch version
    from manage import convert_all
    convert_all()
