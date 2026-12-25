"""Build index.html, a single file that needs no server, from page.html, the shipped models and the records.

    python -m venv env && env/bin/pip install -r requirements.txt
    env/bin/python build.py
"""
import base64,hashlib,io,json,sys
from pathlib import Path
import numpy as np
import onnx
import xgboost as xgb
from onnx import numpy_helper
from PIL import Image
import phantoms

here=Path(__file__).parent
lab=here.parent

def b64(data):
    return base64.b64encode(data).decode()

def array(a,dtype):
    return b64(np.asarray(a,dtype).tobytes())

def picture(a,kind,**options):
    buf=io.BytesIO()
    Image.fromarray(a).save(buf,kind,**options)
    return f'data:image/{kind.lower()};base64,'+b64(buf.getvalue())

def tensors(name):
    return {t.name:numpy_helper.to_array(t) for t in onnx.load(lab/'models'/name).graph.initializer}

def models():
    f=tensors('base.onnx')
    fp32=[dict(w=array(f[f'{i}.weight'],'<f4'),b=array(f[f'{i}.bias'],'<f4')) for i in (0,2,4)]
    q=tensors('static.onnx')
    names=['bands','/1/Relu_output_0','/3/Relu_output_0','/4/Gemm_output_0','estimate']
    int8=dict(
        steps=[[float(q[n+'_scale']),int(q[n+'_zero_point'])] for n in names],
        layers=[dict(w=array(q[f'{i}.weight_quantized']*q[f'{i}.weight_scale'][:,None],'<f4'),b=array(q[f'{i}.bias_quantized']*q[f'{i}.bias_quantized_scale'],'<f4')) for i in (0,2,4)])
    booster=xgb.Booster()
    booster.load_model(lab/'models/tree.ubj')
    learner=json.loads(booster.save_raw('json'))['learner']
    left,right,feature,value,roots=[],[],[],[],[]
    for t in learner['gradient_booster']['model']['trees']:
        base=len(left)
        roots.append(base)
        # A leaf points to itself, and its value is in split_conditions
        for i,(a,b,c,v) in enumerate(zip(t['left_children'],t['right_children'],t['split_indices'],t['split_conditions'])):
            leaf=a<0
            left.append(base+(i if leaf else a));right.append(base+(i if leaf else b))
            feature.append(3 if leaf else c);value.append(v)
    score=float(str(learner['learner_model_param']['base_score']).strip('[]'))
    tree=dict(left=array(left,'<u2'),right=array(right,'<u2'),feature=array(feature,'u1'),value=array(value,'<f4'),roots=array(roots,'<u2'),base=score)
    return dict(fp32=fp32,int8=int8,tree=tree)

def records():
    """The first benchmark session: one record per batch size, all from the same minute."""
    found=[json.loads(p.read_text()) for p in (lab/'experiments').glob('*.json')]
    found=sorted((r for r in found if r['kind']=='benchmark' and r['date'].startswith('2026-12-23T13:46')),key=lambda r:r['batch'])
    assert [r['batch'] for r in found]==[1,64,256,1024,4096]
    keep=('engine','p50','p95','e2e_ms','spectra_s','mae','rmse','max_delta','bytes','sha256')
    return dict(cpu=found[0]['hardware']['cpu'],date=found[0]['date'][:10],runs=[dict(id=r['id'],batch=r['batch'],results=[{k:x.get(k) for k in keep} for x in r['results']]) for r in found])

def main():
    device=here/'device.json'
    data=dict(width=phantoms.W,height=phantoms.H,phantoms=[],models=models(),records=records(),
              device=json.loads(device.read_text()) if device.exists() else None)
    data['t4']=json.loads((here/'t4.json').read_text())
    for file,digest in data['t4']['artifacts'].items():
        assert hashlib.sha256((lab/'models'/file).read_bytes()).hexdigest()==digest,f'{file} is not the file measured on the T4'
    logo=Image.open(lab/'frontend/deepvision.png')
    logo=logo.crop(logo.getbbox());logo.thumbnail((372,372),Image.LANCZOS)
    data['logo']=picture(np.asarray(logo),'PNG',optimize=True)
    shipped=dict(torch='base.pt',onnx='base.onnx',fused='optimized.onnx',int8='static.onnx',tree='tree.ubj')
    data['files']={k:hashlib.sha256((lab/'models'/v).read_bytes()).hexdigest() for k,v in shipped.items()}
    # A record describes a shipped file only if the hashes agree
    for r in data['records']['runs']:
        for x in r['results']:
            x['same']=x.pop('sha256')==data['files'][x['engine']]
    for name,c in phantoms.SCENES.items():
        bands,truth,photo=phantoms.make(name)
        data['phantoms'].append(dict(name=name,title=c['title'],rois=c['rois'],bands=picture(bands,'PNG'),truth=picture(truth,'PNG'),photo=picture(photo,'JPEG',quality=88)))
    page=(here/'page.html').read_text()
    assert page.count('/*DATA*/null')==1
    (here/'index.html').write_text(page.replace('/*DATA*/null',json.dumps(data,separators=(',',':'))))
    print('index.html',round((here/'index.html').stat().st_size/2**20,2),'MiB')

if __name__=='__main__':
    sys.exit(main())
