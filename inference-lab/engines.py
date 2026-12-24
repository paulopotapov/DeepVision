import os, tempfile, subprocess, json, platform, hashlib, time
from pathlib import Path
import numpy as np
import torch, onnxruntime as rt, onnx, psutil
from spectral import features,simulate,reference,xgb

files={'torch':'base.pt','tree':'tree.ubj','onnx':'base.onnx','fused':'optimized.onnx','int8':'static.onnx','cuda':'base.pt','half':'base.pt','ort_gpu':'base.onnx','trt':'base.onnx'}
gpu={'cuda','half','ort_gpu','trt'}
providers={'ort_gpu':'CUDAExecutionProvider','trt':'TensorrtExecutionProvider'}
def artifact(key):
    return Path('models')/files[key]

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
    return dict(cpu=cpu,os=platform.platform(),ram_GiB=round(psutil.virtual_memory().total/2**30,2),python=platform.python_version(),torch=torch.__version__,ort=rt.__version__,cuda=torch.version.cuda,providers=rt.get_available_providers(),gpu=monitor())

def available(k):
    return artifact(k).exists() and (k not in gpu or (torch.cuda.is_available() and (k not in providers or providers[k] in rt.get_available_providers())))

def load(k,path=None):
    if path is None and not available(k):
        raise ValueError('Backend or artifact unavailable')
    if k=='tree':
        m=xgb.Booster(params={"nthread":1})
        m.load_model(str(artifact(k)))
        return lambda x:m.inplace_predict(x).reshape(-1,1)
    if k in ('torch','cuda','half'):
        m=reference()
        if k in gpu:
            m.cuda()
        if k=='half':
            m.half()
        @torch.inference_mode()
        def run(x):
            z=torch.from_numpy(x).to(next(m.parameters()))
            return m(z).float().cpu().numpy()
        return run
    opt=rt.SessionOptions()
    opt.intra_op_num_threads=1
    opt.graph_optimization_level=rt.GraphOptimizationLevel.ORT_DISABLE_ALL if k=='onnx' else rt.GraphOptimizationLevel.ORT_ENABLE_ALL
    p=providers.get(k,'CPUExecutionProvider')
    if k in gpu:
        opt.add_session_config_entry('session.disable_cpu_ep_fallback','1')
    s=rt.InferenceSession(str(path or artifact(k)),opt,providers=[p])
    s.disable_fallback()
    if s.get_providers()[0]!=p:
        raise RuntimeError('Provider mismatch')
    return lambda x:s.run(None,{'bands':x})[0]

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

def compare(raw,ref,y):
    """Quality of the post-processed output and numerical agreement of the raw one."""
    out,base=postprocess(raw,len(y)),postprocess(ref,len(y))
    return dict(mae=float(abs(out-y).mean()),rmse=float(np.sqrt(((out-y)**2).mean())),mae_change=float(abs(out-y).mean()-abs(base-y).mean()),max_delta=float(abs(raw-ref).max()),raw_mae=float(abs(raw-y).mean()),raw_rmse=float(np.sqrt(((raw-y)**2).mean())),raw_min=float(raw.min()),raw_max=float(raw.max()),out_of_range=out_of_range(raw))

def convert(k):
    if k not in ('onnx','fused','int8'):
        raise ValueError('Unsupported conversion')
    with tempfile.TemporaryDirectory(dir='models') as d:
        path=d+'/new.onnx'
        if k=='onnx':
            torch.onnx.export(reference(),torch.ones(2,3),path,input_names=['bands'],output_names=['estimate'],dynamic_axes={'bands':{0:'N'},'estimate':{0:'N'}},opset_version=17)
        elif k=='fused':
            opt=rt.SessionOptions()
            opt.optimized_model_filepath=path
            opt.graph_optimization_level=rt.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            rt.InferenceSession(str(artifact('onnx')),opt,providers=['CPUExecutionProvider'])
        else:
            from onnxruntime.quantization import quantize_static, CalibrationDataReader,QuantType
            class Reader(CalibrationDataReader):
                batches=iter(np.split(features(simulate(42,2048)[0]),16))
                def get_next(self):
                    x=next(self.batches,None)
                    return None if x is None else {'bands':x}
            quantize_static(str(artifact('onnx')),path,Reader(),activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,per_channel=True)
        onnx.checker.check_model(path)
        x,y=simulate(43,4096)
        a=features(x)
        stats=compare(load(k,path)(a),load('torch')(a),y)
        if stats['max_delta']>(.06 if k=='int8' else 1e-5) or stats['mae_change']>.003:
            raise ValueError(str(stats))
        os.replace(path,artifact(k))
        return stats

def benchmark(k,batch,reps=50):
    x,y=simulate(44,4096)
    ref=load('torch')(features(x))
    start=time.perf_counter_ns()
    run=load(k)
    loading=(time.perf_counter_ns()-start)/1e6
    if k in gpu:
        torch.cuda.reset_peak_memory_stats()
    rows=[]
    for i in range(reps+5):
        a=time.perf_counter_ns()
        z=features(x[:batch])
        b=time.perf_counter_ns()
        pred=run(z)
        if k in gpu:
            torch.cuda.synchronize()
        c=time.perf_counter_ns()
        postprocess(pred,batch)
        e=time.perf_counter_ns()
        if i>=5:
            rows.append([(b-a)/1e6,(c-b)/1e6,(e-c)/1e6,(e-a)/1e6])
    pre,lat,post,total=np.array(rows).T
    raw=predict(run,(features(xx) for xx in np.split(x,len(x)//batch)))
    quality=compare(raw,ref,y)
    limit={'int8':.06,'half':.01,'cuda':.001,'ort_gpu':.001,'trt':.001}.get(k,1e-5)
    if k!='tree' and (quality['max_delta']>limit or quality['mae_change']>.003):
        raise ValueError(f'Quality gate failed {quality}')
    return dict(engine=k,batch=batch,load_ms=loading,p50=float(np.median(lat)),p95=float(np.percentile(lat,95)),p99=float(np.percentile(lat,99)),mean_ms=float(lat.mean()),pre_ms=float(pre.mean()),post_ms=float(post.mean()),e2e_ms=float(total.mean()),spectra_s=int(batch*1000/total.mean()),rss_MiB=psutil.Process().memory_info().rss/2**20,torch_peak_bytes=torch.cuda.max_memory_allocated() if k in ('cuda','half') else None,device_sample=monitor() if k in gpu else None,bytes=artifact(k).stat().st_size,sha256=hashlib.sha256(artifact(k).read_bytes()).hexdigest(),raw_ms=rows,**quality)

if __name__=='__main__':
    for key in ['onnx','fused','int8']:
        print(key,convert(key))
