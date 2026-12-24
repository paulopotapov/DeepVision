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
const kinds=['torch','tree','onnx','fused','int8']
function verdict(v){
 const c=v.validations[v.validations.length-1]
 return !c?'Not validated':c.passed?'Passed':'Failed'
}
function Registry({busy,task,runs}){
 const [d,D]=S(null),[pick,K]=S({}),[note,N]=S(''),[check,C]=S(null)
 const refresh=()=>api('registry').then(D)
 E(()=>{task('Loading registry',refresh)},[])
 if(!d)return <p>Loading registry…</p>
 const active=d.releases.find(r=>r.id===d.active)?.members||{}
 const act=(label,url,body?:any)=>task(label,async()=>{
 try{const j=await api(url,body===undefined?'':JSON.stringify(body));if(body!==undefined){K({});N('')}return j}finally{await refresh()}})
 const chosen=Object.entries(pick).filter(([m,n])=>n)
 const label=v=>v.model+' v'+v.version
 return <><section><small>ACTIVE RELEASE {d.active??'—'}</small><h2>Model versions</h2><p>Synthetic training data. GPU paths unvalidated. A version can be promoted after it passes validation. ONNX variants must be validated against the PyTorch version of the same release, so promote them together when PyTorch changes.</p>
 <div className="scroll"><table><thead><tr>{['Promote','Version','SHA-256','Origin','Created · UTC','Last validation','MAE','Runs',''].map((t,i)=><th key={i}>{t}</th>)}</tr></thead><tbody>
 {kinds.flatMap(m=>d.versions.filter(v=>v.model===m)).map(v=>{const c=v.validations[v.validations.length-1],on=active[v.model]===v.version
 return <tr key={v.id}><td>{on?<b className="live">Active</b>:<input type="checkbox" aria-label={'Select '+label(v)} checked={pick[v.model]===v.version} onChange={()=>K({...pick,[v.model]:pick[v.model]===v.version?0:v.version})}/>}</td><td>{names[v.model]} v{v.version}</td><td><code title={v.sha256}>{v.sha256.slice(0,12)}</code></td><td>{v.origin}</td><td>{v.created.slice(0,16).replace('T',' ')}</td><td title={c?.detail.error||''}>{verdict(v)}</td><td>{c?.detail.metrics.mae?.toFixed(6)??'—'}</td><td>{runs.filter(r=>[...(r.provenance?.models||[]),...(r.provenance?.outputs||[])].some(x=>x.model===v.model&&x.version===v.version)).length}</td><td><button className="quiet" aria-label={'Validate '+label(v)} disabled={!!busy} onClick={()=>act('Validating','registry/validate/'+v.model+'/'+v.version)}>Validate</button></td></tr>})}</tbody></table></div>
 <input type="text" className="note" aria-label="Release note" placeholder="Release note (optional)" maxLength={200} value={note} onChange={e=>N(e.target.value)}/>
 <button disabled={!!busy||!chosen.length} onClick={()=>act('Promoting','registry/promote',{members:Object.fromEntries(chosen),expected:d.active,note})}>{chosen.length?'Promote '+chosen.map(([m,n])=>m+' v'+n).join(', '):'Select versions to promote'}</button></section>
 <section><h2>Releases</h2>{d.releases.map(r=>{const same=JSON.stringify(Object.entries(r.members).sort())===JSON.stringify(Object.entries(active).sort())
 return <div className="line release" key={r.id}><b>Release {r.id}</b> {r.created.slice(0,16).replace('T',' ')} UTC · {r.action}{r.source?' to release '+r.source:''} · {kinds.filter(m=>r.members[m]).map(m=>m+' v'+r.members[m]).join(', ')}{r.note&&<em className="remark">{r.note}</em>}{r.id===d.active?<span>Active</span>:same?<span>Same models as active</span>:<button className="quiet" aria-label={'Roll back to release '+r.id} disabled={!!busy} onClick={()=>act('Rolling back','registry/rollback',{release:r.id,expected:d.active})}>Roll back</button>}</div>})}</section>
 <section><h2>Datasets</h2>{d.datasets.length?d.datasets.map(x=><div className="line" key={x.id}><b>{x.name} v{x.version}</b> {x.detail.rows.toLocaleString()} spectra · seed {x.detail.seed} <code title={x.sha256}>{x.sha256.slice(0,12)}</code></div>):<p>Datasets are registered by the first experiment that uses them.</p>}</section>
 <section><h2>Integrity</h2><p>Re-hash every stored model, dataset and source file.</p><button disabled={!!busy} onClick={()=>task('Verifying',async()=>C(await api('registry/verify')))}>Verify storage</button>{check&&<p role={check.intact?'status':'alert'}>{check.intact?'All stored files match their SHA-256':check.problems.join('; ')}</p>}</section></>
}
function Archive({history,task}){
 const [open,O]=S(null)
 return <>{history.map(r=><div key={r.id}><div className="line">{r.date.slice(0,19)} UTC · {r.kind} {r.batch||''} · {r.status}<div className="links"><button className="quiet" aria-label={'Trace '+r.id.slice(0,8)} onClick={()=>open?.id===r.id?O(null):task('Tracing',async()=>O(await api('trace/'+r.id)))}>Trace</button><a href={'/api/report/'+r.id}>↓ JSON</a>{r.status==='passed'&&r.provenance&&<a href={'/api/export/'+r.id} download>↓ Reproducible export</a>}</div></div>
 {open?.id===r.id&&<div className="trace"><b>{open.complete?'Models, data, processing and environment identified. Stored files intact.':'Not fully traceable'}</b>{open.problems.map(x=><p key={x}>{x}</p>)}{open.provenance?.code&&<dl>
 {[['Models used',open.provenance.models],['Models created',open.provenance.outputs],['Data',open.provenance.datasets]].filter(([,l])=>l.length).map(([t,l])=><React.Fragment key={t}><dt>{t}</dt><dd>{l.map(x=><div key={(x.model||x.name)+x.version}>{x.model||x.name} v{x.version} <code>{x.sha256}</code></div>)}</dd></React.Fragment>)}
 <dt>Processing</dt><dd>{open.provenance.processing.name} <code>{open.provenance.processing.sha256}</code></dd>
 <dt>Code</dt><dd><code>{open.provenance.code.sha256}</code>{open.provenance.code.commit&&<div>Commit {open.provenance.code.commit.slice(0,12)}{open.provenance.code.modified?' with local changes':''}</div>}</dd>
 <dt>Environment</dt><dd>{open.provenance.environment.cpu} · {open.provenance.environment.os} · Python {open.provenance.environment.python}{open.provenance.environment.unpinned.length>0&&<div>Differs from requirements.txt: {open.provenance.environment.unpinned.join(', ')}</div>} <code>{open.provenance.environment.sha256}</code></dd></dl>}</div>}</div>)}</>
}
function App(){
 const [page,P]=S(0),[s,U]=S(null),[busy,B]=S(''),[err,F]=S(''),[model,M]=S('torch'),[file,H]=S(null),[out,O]=S(null),[batch,A]=S(1024),[keys,K]=S(['torch','tree','onnx','fused','int8']),[target,T]=S('fused'),[result,R]=S(null),[id,I]=S(''),[source,V]=S(''),[versions,W]=S([])
 const refresh=()=>api('status').then(U).catch(e=>F(e.message))
 E(()=>{refresh();const t=setInterval(refresh,5000);return()=>clearInterval(t)},[])
 E(()=>{if(page===3)api('registry').then(d=>W(d.versions)).catch(e=>F(e.message))},[page,result])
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
 {out&&<><h2>{out.source==='sample'?'Synthetic field':'Uploaded spectra'} · {names[out.engine]}</h2><p>{out.width} × {out.height} · Mean {out.mean.toFixed(4)} · {out.ms.toFixed(2)} ms including load</p><div className="maps"><MapView data={out} input/><MapView data={out} input={false}/></div><a download="prediction.json" href={'data:application/json,'+encodeURIComponent(JSON.stringify(out.map))}>↓ Predictions</a> <a download="prediction-with-provenance.json" href={'data:application/json,'+encodeURIComponent(JSON.stringify({map:out.map,raw:out.raw,width:out.width,height:out.height,out_of_range:out.out_of_range,engine:out.engine,provenance:out.provenance}))}>↓ With provenance</a></>}</section>}
 {page===2&&<Registry busy={busy} task={task} runs={history}/>}
 {page===3&&<section><h2>Convert neural checkpoint</h2><p>Creates a candidate and validates it on 4,096 synthetic spectra. The active model does not change until you promote the candidate in the model registry.</p><select aria-label="Conversion" value={target} onChange={e=>{T(e.target.value);V('');R(null)}}>{['onnx','fused','int8'].map(k=><option key={k} value={k}>{names[k]} · {k==='int8'?'static QDQ':'FP32'}</option>)}</select><select aria-label="Source version" value={source} onChange={e=>V(e.target.value)}><option value="">From active {target==='onnx'?'PyTorch':'ONNX'}</option>{versions.filter(v=>v.model===(target==='onnx'?'torch':'onnx')).map(v=><option key={v.id} value={v.version}>From {names[v.model]} v{v.version}</option>)}</select><button disabled={!!busy} onClick={()=>task('Converting',async()=>{R(null);const r=await api('convert/'+target+(source&&'?source='+source),'');R(r);return r})}>Convert and validate</button>{result&&<><h3>{result.status} · {names[result.keys[0]]} {result.provenance.outputs[0]?'v'+result.provenance.outputs[0].version:''}</h3>{result.validation&&facts(result.validation)}</>}</section>}
 {page===4&&<><section><h2>Benchmark settings</h2>{enabled.map(k=><label key={k}><input type="checkbox" checked={keys.includes(k)} onChange={()=>K(keys.includes(k)?keys.filter(x=>x!==k):[...keys,k])}/>{names[k]}</label>)}<p>5 warm-ups · 50 measured repetitions · synthetic spectra</p><select value={batch} onChange={e=>A(+e.target.value)}>{[1,16,64,256,1024,4096].map(b=><option key={b} value={b}>{b} spectra</option>)}</select><button disabled={!keys.length||!!busy} onClick={()=>task('Measuring',async()=>{const r=await api('benchmark?batch='+batch,JSON.stringify(keys));if(r.status==='passed')I(r.id);return r})}>Run benchmark</button></section>
 History <select value={run?.id||''} onChange={e=>I(e.target.value)}>{runs.map(r=><option value={r.id} key={r.id}>{r.date.slice(0,19)} UTC · batch {r.batch}</option>)}</select><Chart run={run}/><Tradeoff run={run}/></>}
 {page===5&&<section><h2>{h.gpu?.device||'NVIDIA telemetry unavailable'}</h2><p>Device 0 · sampled every five seconds · GPU engines unvalidated</p>{facts(h.gpu||{CUDA:h.cuda,Providers:h.providers})}<p>Lab job · {s.active||busy||'Idle'}</p></section>}
 {page===6&&<section><h2>Experiment archive</h2><p>{h.os} · Python {h.python} · ONNX Runtime {h.ort}</p><Archive history={history} task={task}/></section>}
 </main></>
}
ReactDOM.createRoot(document.getElementById('root')).render(<App/>)
