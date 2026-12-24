"""Time every stage of an image analysis request, in memory. Prints JSON.

Usage: request_profile.py [ENGINE...], from the folder that holds models/ and experiments/.
"""
import io,json,sys,time
import numpy as np
from PIL import Image
import server

stages=dict(preprocessing='fast',inference='predict',training_range='training_range')

def main(engines,repetitions=9):
    side,spent=512,{}
    image=io.BytesIO()
    Image.fromarray(np.rint(server.simulate(45,side*side)[0].reshape(side,side,3)*255).astype('uint8')).save(image,'PNG')
    def clocked(stage,function):
        def call(*args):
            start=time.perf_counter()
            try:
                return function(*args)
            finally:
                spent[stage]=(time.perf_counter()-start)*1000
        return call
    for stage,name in stages.items():
        setattr(server,name,clocked(stage,getattr(server,name)))
    found=dict(hardware=server.hardware(),source=f'synthetic {side} x {side} PNG',repetitions=repetitions,engines={})
    for k in engines:
        rows=[]
        # The first two fill caches that a running server already has
        for i in range(repetitions+2):
            start=time.perf_counter()
            answer=server.analyze(image.getvalue(),'image',k)
            analysed=time.perf_counter()
            json.dumps(answer)
            done=time.perf_counter()
            rows.append(dict(spent,json=(done-analysed)*1000,request=(done-start)*1000))
        found['engines'][k]={stage:float(np.median([r[stage] for r in rows[2:]])) for stage in rows[0]}
    print(json.dumps(found,indent=1))

if __name__=='__main__':
    main(sys.argv[1:] or ['torch','onnx','fused'])
