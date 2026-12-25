"""Measure engines in isolated processes and decide what may be claimed about them. See docs/BIL-005.md."""
import collections,json,os,resource,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
import psutil,torch
import engines,registry
from spectral import features

here=Path(__file__).resolve().parent
# Part of every record. A change here does not alter earlier records
protocol=dict(batches=[1,256,4096,65536],processes=3,warmups=10,repetitions=100,seconds=1.5,cold_batch=4096,domain_step=64,mae_change=.003,sweep=dict(batches=[4096,65536],levels=['ORT_DISABLE_ALL','ORT_ENABLE_BASIC','ORT_ENABLE_EXTENDED','ORT_ENABLE_ALL'],threads=[1,2,4],repetitions=30))
stages=('pre','inference','post','total')
timeout=300

def domain(step):
    """Spectra on a lattice over every ratio between the three bands. Preprocessing removes the overall scale."""
    a,b=np.meshgrid(range(step+1),range(step+1),indexing='ij')
    keep=a+b<=step
    return np.stack([a[keep],b[keep],step-a[keep]-b[keep]],1).astype('f')/step

# Inside a measuring process

def rss():
    return psutil.Process().memory_info().rss/2**20

def peak():
    """Largest resident memory of this process so far, in MiB. macOS reports bytes, Linux KiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 2**10)

def device_memory(k):
    """Device memory in MiB as reported by PyTorch, or None where no per-process figure exists."""
    if engines.devices.get(k)=='cuda':
        return dict(peak=torch.cuda.max_memory_allocated()/2**20,reserved=torch.cuda.max_memory_reserved()/2**20)
    if engines.devices.get(k)=='mps':
        return dict(current=torch.mps.current_allocated_memory()/2**20,reserved=torch.mps.driver_allocated_memory()/2**20)

def timed(k,run,x,repetitions,seconds):
    """Rows of milliseconds per stage, and the last raw output. Stops early after `seconds`, never below 20 rows."""
    for _ in range(protocol['warmups']):
        run(features(x))
    rows,start=[],time.perf_counter()
    while len(rows)<repetitions and (len(rows)<20 or time.perf_counter()-start<seconds):
        a=time.perf_counter_ns()
        z=features(x)
        b=time.perf_counter_ns()
        raw=run(z)
        engines.synchronize(k)
        c=time.perf_counter_ns()
        engines.postprocess(raw,len(x))
        d=time.perf_counter_ns()
        rows.append([(b-a)/1e6,(c-b)/1e6,(d-c)/1e6,(d-a)/1e6])
    return rows,raw

def session_profile(k,data,z,runs=50):
    """Time per operator and provider, from the profile that ONNX Runtime writes itself."""
    with tempfile.TemporaryDirectory() as folder:
        run=engines.build(k,data,profile=folder+'/ort')
        for _ in range(runs):
            run(z)
        events=json.loads(Path(run.session.end_profiling()).read_text())
    spent,providers=collections.Counter(),collections.Counter()
    for e in events:
        if e.get('cat')=='Node' and e['name'].endswith('_kernel_time'):
            where=e['args']['provider']
            spent[e['args']['op_name'],where]+=e['dur']/1e3/runs
            providers[where]+=1
    return dict(operators=[dict(name=n,provider=w,ms=ms) for (n,w),ms in spent.most_common()]),dict(providers)

def model_profile(k,run,z,runs=50):
    """Time per operator on the CPU, or per transfer and computation on a device."""
    if k not in engines.devices:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as found:
            for _ in range(runs):
                run(z)
        rows=sorted(found.key_averages(),key=lambda e:-e.self_cpu_time_total)[:8]
        return dict(operators=[dict(name=e.key,provider='cpu',ms=e.self_cpu_time_total/1e3/runs) for e in rows])
    parameter,total=next(run.model.parameters()),np.zeros(3)
    with torch.inference_mode():
        for _ in range(runs):
            marks=[time.perf_counter_ns()]
            value=torch.from_numpy(z)
            for step in (lambda v:v.to(parameter),run.model,lambda v:v.float().cpu()):
                value=step(value)
                engines.synchronize(k)
                marks.append(time.perf_counter_ns())
            total+=np.diff(marks)
    return dict(operators=[dict(name=n,provider=str(parameter.device),ms=ms) for n,ms in zip(('transfer to device','computation','transfer to host'),total/1e6/runs)])

def executed(k,run,providers):
    """Evidence of where the model ran. Raises if an accelerated engine did not run on its device."""
    if hasattr(run,'model'):
        parameter=next(run.model.parameters())
        if parameter.device.type!=engines.devices.get(k,'cpu'):
            raise RuntimeError(f'Ran on {parameter.device}')
        return dict(device=str(parameter.device),dtype=str(parameter.dtype))
    if k in engines.providers and set(providers)!={engines.providers[k]}:
        raise RuntimeError(f'Operators ran on {providers or "no provider"}')
    return dict(providers=providers) if providers else dict(device='cpu')

def measure(job):
    """One engine in this process. Timing comes first, so nothing else has touched its memory or caches."""
    k=job['engine']
    table=np.load(registry.path(job['dataset']),allow_pickle=False)
    x,y=table[:,:3],table[:,3:]
    # Before the first timing, so that neither is part of it
    cold=features(np.resize(x,(protocol['cold_batch'],3)))
    before,start=rss(),time.perf_counter_ns()
    data=registry.get(job['model'])
    run=engines.build(k,data)
    engines.synchronize(k)
    loaded=time.perf_counter_ns()
    run(cold)
    engines.synchronize(k)
    first=time.perf_counter_ns()
    result=dict(load_ms=(loaded-start)/1e6,first_ms=(first-loaded)/1e6,batches=[])
    outputs={}
    for batch in protocol['batches']:
        rows,outputs[batch]=timed(k,run,np.resize(x,(batch,3)),protocol['repetitions'],protocol['seconds'])
        result['batches'].append(dict(batch=batch,rows=rows))
    result.update(memory=dict(before=before,growth=rss()-before,peak=peak()),device_memory=device_memory(k),device_sample=engines.monitor() if k in engines.gpu else None)
    ref=engines.build('torch',registry.get(job['reference']))
    for item in result['batches']:
        batch=item['batch']
        item['max_delta']=float(abs(engines.validate(outputs[batch],batch)-ref(features(np.resize(x,(batch,3))))).max())
    if job['detail']:
        grid=features(domain(protocol['domain_step']))
        result['metrics']=engines.evaluate(run,ref,x,y,protocol['cold_batch'])
        result['domain_delta']=float(abs(engines.validate(run(grid),len(grid))-ref(grid)).max())
        profile,providers={},{}
        if hasattr(run,'session'):
            profile,providers=session_profile(k,data,cold)
        elif hasattr(run,'model'):
            profile=model_profile(k,run,cold)
        result.update(profile=profile,executed=executed(k,run,providers))
        if k=='torch':
            # Rounding error of FP16 arithmetic. Says nothing about the speed of FP16 on any device
            run.model.half()
            result['half_on_cpu']=dict(metrics=engines.evaluate(run,ref,x,y,protocol['cold_batch']),domain_delta=float(abs(run(grid)-ref(grid)).max()))
    return result

def sweep(job):
    """ONNX graph optimization levels and thread counts, one session at a time and repeated in turn."""
    x=np.load(registry.path(job['dataset']),allow_pickle=False)[:,:3]
    data,ref=registry.get(job['model']),engines.build('torch',registry.get(job['reference']))
    plan,found=protocol['sweep'],collections.defaultdict(list)
    inputs={b:features(np.resize(x,(b,3))) for b in plan['batches']}
    wanted={b:ref(z) for b,z in inputs.items()}
    worst=collections.defaultdict(float)
    for _ in range(protocol['processes']):
        for level in plan['levels']:
            for threads in plan['threads']:
                if threads>(psutil.cpu_count() or 1):
                    continue
                run=engines.build('onnx',data,threads,level)
                for batch,z in inputs.items():
                    times=[]
                    for _ in range(plan['repetitions']+5):
                        a=time.perf_counter_ns()
                        raw=run(z)
                        times.append((time.perf_counter_ns()-a)/1e6)
                    key=level,threads,batch
                    found[key].append(float(np.median(times[5:])))
                    worst[key]=max(worst[key],float(abs(raw-wanted[batch]).max()))
    return [dict(level=l,threads=t,batch=b,medians=m,max_delta=worst[l,t,b]) for (l,t,b),m in found.items()]

# In the calling process

def isolated(job):
    """Run a job in a fresh process. Returns its result, or {'error': reason}."""
    started=time.time()
    try:
        done=subprocess.run([sys.executable,str(here/'acceleration.py')],input=json.dumps({**job,'protocol':protocol,'started':started}),capture_output=True,text=True,timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(error=f'No result within {timeout} seconds')
    try:
        return json.loads(done.stdout.splitlines()[-1])
    except (IndexError,ValueError):
        reason=(done.stderr.strip().splitlines() or ['no message'])[-1]
        return dict(error=f'Process ended with status {done.returncode}: {reason}'[:400])

def summary(k,runs):
    """Join the processes of one engine and apply its gate."""
    failed=next((r['error'] for r in runs if 'error' in r),None)
    if failed:
        return dict(engine=k,equivalent=False,error=failed)
    out=dict(engine=k,cold=dict(import_ms=[r['import_ms'] for r in runs],load_ms=[r['load_ms'] for r in runs],first_ms=[r['first_ms'] for r in runs]),memory=[r['memory'] for r in runs],device_memory=runs[0]['device_memory'],device_sample=runs[0]['device_sample'],batches=[],**{n:runs[0][n] for n in ('metrics','domain_delta','profile','executed','half_on_cpu') if n in runs[0]})
    for i,batch in enumerate(protocol['batches']):
        rows=[np.array(r['batches'][i]['rows']) for r in runs]
        joined=np.concatenate(rows)
        inference,total=joined[:,1],joined[:,3]
        out['batches'].append(dict(batch=batch,n=len(joined),**{f'p{q}':float(np.percentile(inference,q)) for q in (50,95,99)},total_p50=float(np.median(total)),total_p95=float(np.percentile(total,95)),total_p99=float(np.percentile(total,99)),spectra_s=int(batch*1000/total.mean()),share={s:float(joined[:,j].sum()/total.sum()) for j,s in enumerate(stages[:3])},ceiling=float(total.sum()/(total.sum()-inference.sum())),medians=[float(np.median(r[:,3])) for r in rows],max_delta=max(r['batches'][i]['max_delta'] for r in runs),samples=[np.round(r,6).tolist() for r in rows]))
    problems=[]
    if k in engines.limits:
        found={f"batch {b['batch']}":b['max_delta'] for b in out['batches']}
        found['the test set']=out['metrics']['max_delta']
        if k!='int8':
            found['the domain grid']=out['domain_delta']
        problems=[f'Difference {v:.3g} on {n} is above {engines.limits[k]}' for n,v in found.items() if v>engines.limits[k]]
        if out['metrics']['mae_change']>protocol['mae_change']:
            problems.append(f"MAE increased by {out['metrics']['mae_change']:.3g}")
    return dict(out,equivalent=not problems if k in engines.limits else None,error='; '.join(problems) or None)

def verdict(a,b):
    """Whether process medians `a` are faster than `b`, by the rule in docs/BIL-005.md."""
    return 'faster' if max(a)<min(b) else 'slower' if min(a)>max(b) else 'no clear difference'

def comparisons(rows):
    """Each equivalent engine against PyTorch, and each accelerated one against the fastest equivalent CPU engine."""
    usable=[r for r in rows if r['equivalent']]
    found=[]
    for i,batch in enumerate(protocol['batches']):
        cpu=[r for r in usable if r['engine'] not in engines.accelerated]
        torch_row=next((r for r in cpu if r['engine']=='torch'),None)
        if not torch_row:
            return []
        best=min(cpu,key=lambda r:r['batches'][i]['total_p50'])
        for r in usable:
            for other in ([torch_row] if r is not torch_row else [])+([best] if r['engine'] in engines.accelerated and best is not torch_row else []):
                a,b=r['batches'][i],other['batches'][i]
                found.append(dict(engine=r['engine'],reference=other['engine'],batch=batch,ratio=b['total_p50']/a['total_p50'],verdict=verdict(a['medians'],b['medians'])))
    return found

def run(members,dataset):
    """Measure engines, given as {engine: (model SHA-256, reference SHA-256)}, on a stored dataset."""
    keys,runs=list(members),collections.defaultdict(list)
    load=os.getloadavg()
    for i in range(protocol['processes']):
        for k in keys[i%len(keys):]+keys[:i%len(keys)]:
            if not any('error' in r for r in runs[k]):
                model,reference=members[k]
                runs[k].append(isolated(dict(engine=k,model=model,reference=reference,dataset=dataset,detail=i==0)))
    rows=[dict(summary(k,runs[k]),sha256=members[k][0],reference=members[k][1]) for k in keys]
    result=dict(protocol=protocol,limits=engines.limits,load_average=load,engines=rows,comparisons=comparisons(rows))
    if 'onnx' in members:
        result['sweep']=isolated(dict(sweep=True,model=members['onnx'][0],reference=members['onnx'][1],dataset=dataset))
    return result

def certificate(k,version,reference,records,here_and_now):
    """The latest measurement of an engine under exactly these conditions, or None.

    `here_and_now` is provenance.conditions(...) for this host and code.
    """
    import provenance
    for r in sorted(records,key=lambda r:r['date'],reverse=True):
        if r['kind']!='acceleration' or r['status']!='passed' or not provenance.sealed(r) or provenance.conditions(r['provenance'])!=here_and_now:
            continue
        for row in r['acceleration']['engines']:
            if (row['engine'],row['sha256'],row['reference'])==(k,version['sha256'],reference['sha256']):
                return dict(experiment=r['id'],date=r['date'],equivalent=bool(row['equivalent']),error=row['error'])

if __name__=='__main__':
    ready=time.time()
    job=json.load(sys.stdin)
    protocol=job['protocol']
    try:
        answer=dict(rows=sweep(job)) if job.get('sweep') else dict(measure(job),import_ms=(ready-job['started'])*1000)
    except Exception as exc:
        answer=dict(error=f'{type(exc).__name__}: {exc}'[:400])
    print(json.dumps(answer,allow_nan=False))
