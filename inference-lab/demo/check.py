"""Compare the predictions of index.html with ONNX Runtime and XGBoost, on every phantom pixel.

Needs onnxruntime, and Node with Playwright and Chromium. The GPU path runs too, but on a computer
without graphics hardware it uses a software renderer, which checks the arithmetic and not a GPU.
"""
import base64,json,subprocess,sys
from pathlib import Path
import numpy as np
import onnxruntime as rt
import xgboost as xgb
import phantoms

here=Path(__file__).parent
script='''
const {chromium}=require('playwright');
(async()=>{
  const browser=await chromium.launch(),page=await browser.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto('file://'+process.argv[1]);
  await page.waitForFunction(()=>document.body.dataset.ready);
  const out=await page.evaluate(async()=>{
    const b=biovision,text=a=>{const u=new Uint8Array(a.buffer);let s='';for(let i=0;i<u.length;i+=8192)s+=String.fromCharCode(...u.subarray(i,i+8192));return btoa(s)},all=[];
    for(let i=0;i<b.scenes.length;i++){
      const s=b.scenes[i];
      if(!s.rgb){[...document.querySelectorAll('nav .p')][i].click();while(!s.rgb)await new Promise(r=>setTimeout(r,20))}
      const r={name:s.name,rgb:text(s.rgb)};
      for(const k of['fp32','int8','tree'])r[k]=text(b.cpu(k,s.rgb,s.rgb.length/3));
      if(b.gpu)r.gpu=text(b.gpu.run(s.rgb,480,384));
      all.push(r);
    }
    return{all,renderer:b.gpu?.raw};
  });
  await browser.close();
  console.log(JSON.stringify({...out,errors}));
})();
'''
result=json.loads(subprocess.run(['node','-e',script,str((here/'index.html').resolve())],capture_output=True,text=True,check=True).stdout)
assert not result['errors'],result['errors']
session=lambda name:rt.InferenceSession(str(here.parent/'models'/name),providers=['CPUExecutionProvider'])
fp32,int8=session('base.onnx'),session('static.onnx')
tree=xgb.Booster();tree.load_model(here.parent/'models/tree.ubj')
features=phantoms.source('features')
# A last-digit difference in a feature can change an 8-bit step or a tree branch, so INT8 and
# XGBoost may differ more on isolated pixels. The mean over all pixels has one limit for all
limits=dict(fp32=1e-5,gpu=1e-4,tree=.02,int8=.02)
failed=not result.get('renderer')
print('Renderer:',result.get('renderer'))
for scene in result['all']:
    rgb=np.frombuffer(base64.b64decode(scene['rgb']),'u1').reshape(-1,3)
    assert (rgb==phantoms.make(scene['name'])[0].reshape(-1,3)).all(),'The browser changed the pixels'
    x=features((rgb/255).astype('f'))
    net=fp32.run(None,{'bands':x})[0].ravel()
    want=dict(fp32=net,gpu=net,int8=int8.run(None,{'bands':x})[0].ravel(),tree=tree.inplace_predict(x).ravel())
    for key,limit in limits.items():
        if key not in scene:
            continue
        delta=abs(np.frombuffer(base64.b64decode(scene[key]),'<f4')-want[key].clip(0,1))
        ok=delta.max()<=limit and delta.mean()<=1e-5;failed|=not ok
        print(scene['name'],key,f'largest difference {delta.max():.2e}, mean {delta.mean():.2e}','ok' if ok else 'ABOVE THE LIMIT')
sys.exit(failed)
