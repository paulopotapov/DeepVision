"""Measure the analysis path through in-memory PNG decoding and map creation."""
import io,time,json
from server import analyze,scene,Image,np,hardware
buf=io.BytesIO()
Image.fromarray(np.rint(scene()*255).astype('uint8')).save(buf,'PNG')
record=dict(hardware=hardware(),source='synthetic scene 192 x 128 PNG',engines={})
for k in ['torch','tree','onnx','fused','int8']:
    samples=[]
    for i in range(33):
        t=time.perf_counter_ns()
        out=analyze(buf.getvalue(),'image',k)
        if i>=3:
            samples.append((time.perf_counter_ns()-t)/1e6)
    record['engines'][k]=dict(raw_ms=samples,images_s=1000/np.mean(samples),p50_ms=np.median(samples))
    print(k,1000/np.mean(samples))
open('docs/images.json','w').write(json.dumps(record))
