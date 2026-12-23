const {useState:S,useEffect:E}=React
const names={torch:'PyTorch FP32',tree:'XGBoost',onnx:'ONNX FP32',fused:'ONNX fused',int8:'ONNX INT8',cuda:'CUDA FP32',half:'CUDA FP16',ort_gpu:'ONNX CUDA',trt:'TensorRT EP'}
const pages=['Overview','Image analysis','Model registry','Optimization lab','Benchmarks','GPU monitor','Reports']
async function api(url:string,body?:any){
 const r=await fetch('/api/'+url,body===undefined?{}:{method:'POST',body,headers:typeof body==='string'?{'Content-Type':'application/json'}:{}})
 const j=await r.json()
 if(!r.ok)throw Error(JSON.stringify(j.detail))
 return j
}
function MapView({data,input}){
 const ref=React.useRef(null)
 E(()=>{
 const c=ref.current,ctx=c.getContext('2d'),im=ctx.createImageData(c.width,c.height)
 data.map.forEach((v:number,i:number)=>{
 const rgb=input?data.input.slice(i*3,i*3+3):[20+220*v**3,32+220*v,85+95*Math.sin(5*v)]
 im.data.set([...rgb,255],4*i)})
 ctx.putImageData(im,0,0)
 },[data])
 return <div><h3>{input?'Band composite':'Predicted fraction'}</h3><canvas width={data.width} height={data.height} ref={ref}/>{input?'660 / 730 / 850 nm · scaled to input maximum':<div className="scale">0 <span>1</span></div>}</div>
}
function Chart({run}){
 if(!run)return <p>No completed benchmark.</p>
 const rows=run.results,max=Math.max(...rows.map(r=>r.p50)),peak=Math.max(...rows.map(r=>r.spectra_s))
 return <section><small>SYNTHETIC TEST SET · BATCH {run.batch} · {run.hardware.cpu}</small><h2>Engine comparison</h2>
 <div className="scroll"><table><thead><tr>{['Engine','P50 · ms','P95','P99','Spectra / s','MAE','Max Δ','GPU MiB'].map(t=><th key={t}>{t}</th>)}</tr></thead><tbody>
 {rows.map(r=><tr key={r.engine}><td>{names[r.engine]}</td><td>{r.p50.toFixed(5)}<i style={{width:100*r.p50/max+'%'}}/></td><td>{r.p95.toFixed(5)}</td><td>{r.p99.toFixed(5)}</td><td>{r.spectra_s.toLocaleString()}<i style={{width:100*r.spectra_s/peak+'%',background:'#6489ef'}}/></td><td>{r.mae.toFixed(6)}</td><td>{r.max_delta.toPrecision(3)}</td><td>{r.device_sample?.used_MiB??'—'}</td></tr>)}</tbody></table></div>
 <p>Lower latency and MAE are better. Throughput includes preprocessing and clipping.</p><a href={'/api/report/'+run.id}>↓ Raw JSON · {run.id.slice(0,8)}</a></section>
}
function Tradeoff({run}){
 if(!run)return null
 const rows=run.results,ms=Math.max(...rows.map(x=>x.p50)),lo=Math.min(...rows.map(x=>x.mae)),hi=Math.max(...rows.map(x=>x.mae))
 return <section><h2>Latency vs. error</h2><p>Median inference time (ms) → · Mean absolute error ↑ · Batch {run.batch}</p>
 <svg viewBox="0 0 720 190" width="100%">
 {[0,.5,1].map(t=><g key={t}><path stroke="#dae1e9" d={'M90 '+(150-130*t)+'h590'}/><text x="0" y={155-130*t}>{(lo+(hi-lo)*t).toFixed(6)}</text><text x={85+555*t} y="180">{(ms*t).toFixed(4)}</text></g>)}
 {rows.map((r,i)=><circle key={r.engine} cx={90+570*r.p50/ms} cy={150-130*(r.mae-lo)/(hi-lo||1)} r={9-i*.65} fill="none" stroke={'hsl('+i*67+',70%,38%)'} strokeWidth="2"><title>{names[r.engine]} · {r.p50} ms · {r.mae}</title></circle>)}</svg>
 {rows.map((r,i)=><label key={r.engine} style={{color:'hsl('+i*67+',70%,38%)'}}>● {names[r.engine]}</label>)}</section>
}
function App(){
 const [page,P]=S(0),[s,U]=S(null),[busy,B]=S(''),[err,F]=S(''),[model,M]=S('torch'),[file,H]=S(null),[out,O]=S(null),[batch,A]=S(1024),[keys,K]=S(['torch','tree','onnx','fused','int8']),[target,T]=S('fused'),[result,R]=S(null),[id,I]=S('')
 const refresh=()=>api('status').then(U).catch(e=>F(e.message))
 E(()=>{refresh();const t=setInterval(refresh,5000);return()=>clearInterval(t)},[])
 async function task(label,fn){
 B(label);F('')
 try{const j=await fn();if(j?.status==='failed')throw Error(j.error)}
 catch(e){F(e.message)}finally{await refresh();B('')}
 }
 if(!s)return <main>{err||'Connecting to lab…'}</main>
 const h=s.hardware,models=Object.keys(s.models),enabled=models.filter(k=>s.models[k].available),history=s.history,runs=history.filter(r=>r.kind==='benchmark'&&r.status==='passed').sort((a,b)=>b.date.localeCompare(a.date)),run=runs.find(r=>r.id===id)||runs[0]
 const facts=(o)=><div className="facts">{Object.entries(o).map(([k,v])=><div key={k}><small>{k}</small><strong>{String(v??'Unavailable')}</strong></div>)}</div>
 return <><aside><img src="/deepvision.png" alt="DeepVision Medical AI" style={{width:138,display:"block",margin:"-35px auto 10px"}}/><small>BioVision Inference Lab</small><nav>{pages.map((p,i)=><button key={p} className={page===i?'on':''} onClick={()=>P(i)}>{p}</button>)}</nav><p>Research use only<br/>No clinical validation</p></aside>
 <main><header><small>LAB / {String(page+1).padStart(2,'0')}</small><span>● {busy||s.active||'Idle'}</span></header><h1>{pages[page]}</h1>{err&&<p role="alert">{err}</p>}
 {page===0&&<>{facts({'Available engines':enabled.length,'Processor':h.cpu,'GPU telemetry':h.gpu?.device||'Unavailable','Benchmark runs':runs.length})}<section><small>LOCAL RUNTIME · PYTORCH {h.torch}</small><h2>Three-band oxygenation regression</h2><p>{enabled.map(k=>names[k]).join('  ·  ')}</p><button onClick={()=>P(1)}>Analyze spectra →</button></section><Chart run={runs[0]}/></>}
 {page===1&&<section><h2>Reflectance input</h2><p>Leave empty for a synthetic field. Upload headerless CSV triples [0,1] or RGB PNG/TIFF encoding 660, 730, 850 nm in that order. Ordinary photos are unsuitable. 4 MiB maximum.</p>
 <input type="file" accept=".csv,.png,.tif,.tiff" onChange={e=>{H(e.target.files[0]);O(null)}}/><select value={model} onChange={e=>M(e.target.value)}>{enabled.map(k=><option key={k} value={k}>{names[k]}</option>)}</select>
 <button disabled={!!busy} onClick={()=>task('Analyzing',async()=>{O(null);O(await api('infer/'+model+'?fmt='+(!file?'sample':/\.csv$/i.test(file.name)?'csv':'image'),file||''))})}>Run inference</button>
 {out&&<><h2>{out.source==='sample'?'Synthetic field':'Uploaded spectra'} · {names[out.engine]}</h2><p>{out.width} × {out.height} · Mean {out.mean.toFixed(4)} · {out.ms.toFixed(2)} ms including load</p><div className="maps"><MapView data={out} input/><MapView data={out} input={false}/></div><a download="prediction.json" href={'data:application/json,'+encodeURIComponent(JSON.stringify(out.map))}>↓ Predictions</a></>}</section>}
 {page===2&&<section><h2>v1 · Synthetic training set, seed 42</h2><p>MLP 3 → 32 → 32 → 1 · ReLU / sigmoid. Independent tree baseline with 120 boosting rounds. GPU paths unvalidated.</p>{models.map(k=><div className="line" key={k}><b>{names[k]}</b> {s.models[k].file} · {s.models[k].bytes??'—'} B <span>{enabled.includes(k)?'Available':'Unavailable'}</span></div>)}</section>}
 {page===3&&<section><h2>Convert neural checkpoint</h2><p>Validate on 4,096 synthetic spectra before replacing the selected artifact.</p><select value={target} onChange={e=>{T(e.target.value);R(null)}}>{['onnx','fused','int8'].map(k=><option key={k} value={k}>{names[k]} · {k==='int8'?'static QDQ':'FP32'}</option>)}</select><button disabled={!!busy} onClick={()=>task('Converting',async()=>{R(null);const r=await api('convert/'+target,'');R(r);return r})}>Convert and validate</button>{result&&<><h3>{result.status} · {s.models[result.keys[0]].file}</h3>{result.validation&&facts(result.validation)}</>}</section>}
 {page===4&&<><section><h2>Benchmark settings</h2>{enabled.map(k=><label key={k}><input type="checkbox" checked={keys.includes(k)} onChange={()=>K(keys.includes(k)?keys.filter(x=>x!==k):[...keys,k])}/>{names[k]}</label>)}<p>5 warm-ups · 50 measured repetitions · synthetic spectra</p><select value={batch} onChange={e=>A(+e.target.value)}>{[1,16,64,256,1024,4096].map(b=><option key={b} value={b}>{b} spectra</option>)}</select><button disabled={!keys.length||!!busy} onClick={()=>task('Measuring',async()=>{const r=await api('benchmark?batch='+batch,JSON.stringify(keys));if(r.status==='passed')I(r.id);return r})}>Run benchmark</button></section>
 History <select value={run?.id||''} onChange={e=>I(e.target.value)}>{runs.map(r=><option value={r.id} key={r.id}>{r.date.slice(0,19)} UTC · batch {r.batch}</option>)}</select><Chart run={run}/><Tradeoff run={run}/></>}
 {page===5&&<section><h2>{h.gpu?.device||'NVIDIA telemetry unavailable'}</h2><p>Device 0 · sampled every five seconds · GPU engines unvalidated</p>{facts(h.gpu||{CUDA:h.cuda,Providers:h.providers})}<p>Lab job · {s.active||busy||'Idle'}</p></section>}
 {page===6&&<section><h2>Experiment archive</h2><p>{h.os} · Python {h.python} · ONNX Runtime {h.ort}</p>{history.map(r=><div key={r.id} className="line">{r.date.slice(0,19)} UTC · {r.kind} {r.batch||''} · {r.status} <a href={'/api/report/'+r.id}>↓ JSON</a></div>)}</section>}
 </main></>
}
ReactDOM.createRoot(document.getElementById('root')).render(<App/>)
