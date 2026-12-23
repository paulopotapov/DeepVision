from server import experiment
from engines import load,features,simulate,torch
for b in (1,64,256,1024,4096):
    r=experiment('benchmark',['torch','tree','onnx','fused','int8'],b)
    print(r['status'],b,[(x['engine'],round(x['p50'],5),round(x['mae'],6)) for x in r['results']])
    if r['status']!='passed':
        raise RuntimeError(r['error'])
run=load('torch')
x=simulate(44,1024)[0]
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
    for _ in range(50):
        with torch.profiler.record_function('normalize'):
            z=features(x)
        run(z)
open('docs/profile.txt','w').write(prof.key_averages().table(sort_by='self_cpu_time_total'))
