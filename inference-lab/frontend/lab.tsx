const {useState:S,useEffect:E}=React
const names={torch:'PyTorch FP32',tree:'XGBoost',onnx:'ONNX FP32',fused:'ONNX fused',int8:'ONNX INT8',cuda:'CUDA FP32',half:'CUDA FP16',ort_gpu:'ONNX CUDA',trt:'TensorRT EP',mps:'Apple MPS FP32',mps_half:'Apple MPS FP16',coreml:'Apple CoreML'}
const pages=['Overview','Image analysis','Model registry','Optimization lab','Benchmarks','Acceleration','Reports','Research']
async function api(url:string,body?:any){
 const r=await fetch('/api/'+url,body===undefined?{}:{method:'POST',body,headers:typeof body==='string'?{'Content-Type':'application/json'}:{}})
 const j=await r.json()
 if(!r.ok)throw Error(JSON.stringify(j.detail))
 return j
}
function MapView({data,input,outside=false}:any){
 const ref=React.useRef(null)
 E(()=>{
 const c=ref.current,ctx=c.getContext('2d'),im=ctx.createImageData(c.width,c.height)
 data.map.forEach((v:number,i:number)=>{
 const rgb=outside?(data.outside[i]?[244,114,48]:[222,230,236]):input?data.input.slice(i*3,i*3+3):[20+220*v**3,32+220*v,85+95*Math.sin(5*v)]
 im.data.set([...rgb,255],4*i)})
 ctx.putImageData(im,0,0)
 },[data])
 return <div><h3>{outside?'Outside training range':input?'Band composite':'Predicted fraction'}</h3><canvas width={data.width} height={data.height} ref={ref}/>{outside?'Orange spectra are unlike the training data':input?'660 / 730 / 850 nm · scaled to input maximum':<div className="scale">0 <span>1</span></div>}</div>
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
 return <><section><small>ACTIVE RELEASE {d.active??'—'}</small><h2>Model versions</h2><p>Synthetic training data. A version can be promoted after it passes validation. ONNX variants must be validated against the PyTorch version of the same release, so promote them together when PyTorch changes.</p>
 <div className="scroll"><table><thead><tr>{['Promote','Version','SHA-256','Origin','Created · UTC','Last validation','MAE','Runs',''].map((t,i)=><th key={i}>{t}</th>)}</tr></thead><tbody>
 {kinds.flatMap(m=>d.versions.filter(v=>v.model===m)).map(v=>{const c=v.validations[v.validations.length-1],on=active[v.model]===v.version
 return <tr key={v.id}><td>{on?<b className="live">Active</b>:<input type="checkbox" aria-label={'Select '+label(v)} checked={pick[v.model]===v.version} onChange={()=>K({...pick,[v.model]:pick[v.model]===v.version?0:v.version})}/>}</td><td>{names[v.model]} v{v.version}</td><td><code title={v.sha256}>{v.sha256.slice(0,12)}</code></td><td>{v.origin}</td><td>{v.created.slice(0,16).replace('T',' ')}</td><td title={c?.detail.error||''}>{verdict(v)}</td><td>{c?.detail.metrics.mae?.toFixed(6)??'—'}</td><td>{runs.filter(r=>[...(r.provenance?.models||[]),...(r.provenance?.outputs||[])].some(x=>x.model===v.model&&x.version===v.version)).length}</td><td><button className="quiet" aria-label={'Validate '+label(v)} disabled={!!busy} onClick={()=>act('Validating','registry/validate/'+v.model+'/'+v.version)}>Validate</button></td></tr>})}</tbody></table></div>
 <input type="text" className="note" aria-label="Release note" placeholder="Release note (optional)" maxLength={200} value={note} onChange={e=>N(e.target.value)}/>
 <button disabled={!!busy||!chosen.length} onClick={()=>act('Promoting','registry/promote',{members:Object.fromEntries(chosen),expected:d.active,note})}>{chosen.length?'Promote '+chosen.map(([m,n])=>m+' v'+n).join(', '):'Select versions to promote'}</button></section>
 <section><h2>Releases</h2>{d.releases.map(r=>{const same=JSON.stringify(Object.entries(r.members).sort())===JSON.stringify(Object.entries(active).sort())
 return <div className="line release" key={r.id}><b>Release {r.id}</b> {r.created.slice(0,16).replace('T',' ')} UTC · {r.action}{r.source?' to release '+r.source:''} · {kinds.filter(m=>r.members[m]).map(m=>m+' v'+r.members[m]).join(', ')}{r.note&&<em className="remark">{r.note}</em>}{r.id===d.active?<span>Active</span>:same?<span>Same models as active</span>:<button className="quiet" aria-label={'Roll back to release '+r.id} disabled={!!busy} onClick={()=>act('Rolling back','registry/rollback',{release:r.id,expected:d.active})}>Roll back</button>}</div>})}</section>
 <section><h2>Datasets</h2>{d.datasets.length?d.datasets.map(x=><div className="line" key={x.id}><b>{x.name} v{x.version}</b> {x.detail.rows.toLocaleString()} spectra · {x.detail.seed!==undefined?'seed '+x.detail.seed:x.detail.adapter} <code title={x.sha256}>{x.sha256.slice(0,12)}</code></div>):<p>Datasets are registered by the first experiment that uses them.</p>}</section>
 <section><h2>Integrity</h2><p>Re-hash every stored model, dataset and source file.</p><button disabled={!!busy} onClick={()=>task('Verifying',async()=>C(await api('registry/verify')))}>Verify storage</button>{check&&<p role={check.intact?'status':'alert'}>{check.intact?'All stored files match their SHA-256':check.problems.join('; ')}</p>}</section></>
}
function Archive({history,task}){
 const [open,O]=S(null)
 return <>{history.map(r=><div key={r.id}><div className="line">{r.date.slice(0,19)} UTC · {r.kind} {r.batch||''} · {r.status}<div className="links"><button className="quiet" aria-label={'Trace '+r.id.slice(0,8)} onClick={()=>open?.id===r.id?O(null):task('Tracing',async()=>O(await api('trace/'+r.id)))}>Trace</button><a href={'/api/report/'+r.id}>↓ JSON</a>{r.status==='passed'&&r.provenance&&<a href={'/api/export/'+r.id} download>↓ Reproducible export</a>}</div></div>
 {open?.id===r.id&&<div className="trace"><b>{open.complete?'Models, data, processing and environment identified. Stored files intact.':'Not fully traceable'}</b>{open.problems.map(x=><p key={x}>{x}</p>)}{open.provenance?.code&&<dl>
 {[['Models used',open.provenance.models],['Models created',[...open.provenance.outputs,...(open.provenance.artifacts||[]).map(a=>({name:a.name,sha256:a.sha256}))]],['Data',open.provenance.datasets]].filter(([,l])=>l.length).map(([t,l])=><React.Fragment key={t}><dt>{t}</dt><dd>{l.map(x=><div key={(x.model||x.name)+(x.version||'')}>{x.model||x.name} {x.version?'v'+x.version:''} <code>{x.sha256}</code></div>)}</dd></React.Fragment>)}
 <dt>Processing</dt><dd>{open.provenance.processing.name} <code>{open.provenance.processing.sha256}</code></dd>
 <dt>Code</dt><dd><code>{open.provenance.code.sha256}</code>{open.provenance.code.commit&&<div>Commit {open.provenance.code.commit.slice(0,12)}{open.provenance.code.modified?' with local changes':''}</div>}</dd>
 <dt>Environment</dt><dd>{open.provenance.environment.cpu} · {open.provenance.environment.os} · Python {open.provenance.environment.python}{open.provenance.environment.unpinned.length>0&&<div>Differs from requirements.txt: {open.provenance.environment.unpinned.join(', ')}</div>} <code>{open.provenance.environment.sha256}</code></dd></dl>}</div>}</div>)}</>
}
const ink=['#257de0','#f47230','#00b894','#6a4ce2']
const families={tree:'XGBoost',mlp:'MLP'}
const pct=v=>(100*v).toFixed(1)+'%'
function Lines({title,x,series,format,band,unit}:any){
 // One measure against a tested setting. Settings are evenly spaced, since they are not on one scale
 const [at,A]=S(null),W=720,H=230,l=52,b=34,w=W-l-12,h=H-b-12
 const top=Math.max(...series.flatMap(s=>s.y))*1.08||1,px=i=>l+w*i/(x.length-1),py=v=>12+h*(1-v/top)
 const inside=band?x.map((v,i)=>v>=band[0]-1e-3&&v<=band[1]+1e-3?i:-1).filter(i=>i>=0):[]
 return <figure><figcaption>{title}</figcaption><svg viewBox={'0 0 '+W+' '+H} width="100%" role="img" aria-label={title} onMouseLeave={()=>A(null)} onMouseMove={e=>{const r=e.currentTarget.getBoundingClientRect();A(Math.max(0,Math.min(x.length-1,Math.round(((e.clientX-r.left)*W/r.width-l)/w*(x.length-1)))))}}>
 {inside.length>0&&<rect x={px(inside[0])-6} y="12" width={px(inside[inside.length-1])-px(inside[0])+12} height={h} fill="#eef3f7"/>}
 {[0,.5,1].map(t=><g key={t}><path stroke="#dae1e9" d={'M'+l+' '+py(top*t)+'h'+w}/><text x="4" y={py(top*t)+4}>{(top*t).toFixed(3)}</text></g>)}
 {x.map((v,i)=><text key={i} x={px(i)} y={H-12} textAnchor="middle">{format(v)}</text>)}
 {at!==null&&<path stroke="#8aa0b0" d={'M'+px(at)+' 12v'+h}/>}
 {series.map(s=><g key={s.name}><path d={s.y.map((v,i)=>(i?'L':'M')+px(i)+' '+py(v)).join('')} fill="none" stroke={s.colour} strokeWidth="2"/>{s.y.map((v,i)=><circle key={i} cx={px(i)} cy={py(v)} r="4.5" fill={s.colour} stroke="white" strokeWidth="1.5"/>)}</g>)}</svg>
 <div className="legend">{series.map(s=><label key={s.name}><i style={{background:s.colour}}/>{s.name}{at!==null&&<b> {s.y[at].toFixed(4)}</b>}</label>)}<small>{at!==null?unit+' '+format(x[at]):band?'Shaded: trained range':'Mean absolute error'}</small></div></figure>
}
function Residuals({e,colour}){
 const [at,A]=S(null),n=e.histogram,top=Math.max(...n),W=720,H=190,w=W/40
 return <figure><figcaption>Residuals · prediction minus label · {e.source} on {e.target}</figcaption><svg viewBox={'0 0 '+W+' '+H} width="100%" role="img" aria-label="Residual histogram" onMouseLeave={()=>A(null)}>
 {n.map((v,i)=><g key={i} onMouseEnter={()=>A(i)}><rect x={i*w} y="0" width={w} height="160" fill="transparent"/><rect x={i*w+1} y={160-150*v/top} width={w-2} height={150*v/top} rx="2" fill={colour}/></g>)}
 <path stroke="#8aa0b0" d={'M0 160h'+W}/><path stroke="#142c41" strokeDasharray="4 4" d={'M'+W/2+' 4v156'}/>
 {[-1,-.5,0,.5,1].map(v=><text key={v} x={W*(v+1)/2} y="180" textAnchor={v===-1?'start':v===1?'end':'middle'}>{v}</text>)}</svg>
 <div className="legend"><small>{at===null?'Bias '+e.bias.toFixed(4)+' · standard deviation '+e.residual_sd.toFixed(4)+' · middle 90% from '+e.residual_quantiles.p05.toFixed(3)+' to '+e.residual_quantiles.p95.toFixed(3):n[at]+' of '+e.n+' spectra between '+(at*.05-1).toFixed(2)+' and '+(at*.05-.95).toFixed(2)}</small></div></figure>
}
function StudyView({r}){
 const [family,F]=S('tree'),[matched,M]=S(false),[pick,K]=S('')
 const s=r.study.results,sources=s.sources.map(x=>x.name),colour=n=>ink[sources.indexOf(n)]
 const rows=s.evaluations.filter(e=>e.family===family)
 const targets=[...sources,...r.study.external],cell=(a,t)=>rows.find(e=>e.source===a&&e.target===t&&e.matched===(matched&&a!==t&&sources.includes(t)))
 const [a,t]=pick?pick.split('|'):[sources[0],sources[0]],chosen=cell(a,t)
 const topics=[...new Set(s.findings.map(f=>f.topic))] as string[]
 const parameters=[...new Set(s.sweeps.map(w=>w.parameter))] as string[]
 return <><section><small>STUDY {r.id.slice(0,8)} · {r.date.slice(0,16).replace('T',' ')} UTC</small><h2>Error by training source and evaluation set</h2>
 <select aria-label="Model family" value={family} onChange={e=>F(e.target.value)}>{Object.entries(families).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select><label><input type="checkbox" checked={matched} onChange={()=>M(!matched)}/>Match mean band intensities between sources</label>
 <div className="scroll"><table className="matrix"><thead><tr><th>Trained on</th>{targets.map(t=><th key={t}>{t}<br/>{sources.includes(t)?'test split':'external'}</th>)}</tr></thead><tbody>{sources.map(a=><tr key={a}><td>{a}</td>{targets.map(t=>{const e=cell(a,t);return <td key={t}><button className={'cell'+(a+'|'+t===(pick||sources[0]+'|'+sources[0])?' chosen':'')} aria-label={a+' on '+t} onClick={()=>K(a+'|'+t)}>{e.mae===undefined?'No labels':<><b>{e.mae.toFixed(4)}</b><span>{e.gain_ci[0]>0?'▲ better than constant':e.gain_ci[1]<0?'▼ worse than constant':'= no better than constant'}</span></>}<span>{pct(e.outside)} outside range</span></button></td>})}</tr>)}</tbody></table></div>
 <p>Mean absolute error of the saturation fraction. The constant is the median training label. Outside range is the share of spectra unlike the training data. Select a cell for details.</p>
 {chosen&&<><h3>{a} on {t}{chosen.matched?', matched bands':''}</h3><div className="facts">{Object.entries(chosen.mae===undefined?{Spectra:chosen.n,'Outside range':pct(chosen.outside)}:{MAE:chosen.mae.toFixed(4)+' ('+chosen.mae_ci.map(v=>v.toFixed(4)).join('–')+')',RMSE:chosen.rmse.toFixed(4),Bias:chosen.bias.toFixed(4)+' ('+chosen.bias_ci.map(v=>v.toFixed(4)).join(' to ')+')','R²':chosen.r2===null?'—':chosen.r2.toFixed(3),'Constant MAE':chosen.baseline_mae.toFixed(4),['Coverage, target '+pct(r.study.protocol.interval)]:pct(chosen.coverage),'Interval width':chosen.width.toFixed(3),Spectra:chosen.n}).map(([k,v])=><div key={k}><small>{k}</small><strong>{v}</strong></div>)}</div>{chosen.mae!==undefined&&<Residuals e={chosen} colour={colour(a)}/>}</>}</section>
 <section><h2>Sensitivity</h2><Lines title="Error against band noise, on each source's own test split" unit="Noise" x={s.noise[0].levels} format={v=>(100*v).toFixed(1).replace('.0','')+'%'} series={s.noise.filter(n=>n.family===family).map(n=>({name:n.source,colour:colour(n.source),y:n.results.map(q=>q.mae)}))}/>
 {parameters.map(p=>{const w=s.sweeps.find(q=>q.parameter===p&&q.family===family);return <Lines key={p} title={'Error against '+{depth:'optical depth',power:'scattering slope',absorption:'absorption scale'}[p]+' · analytic simulator'} unit={p} x={w.values} format={v=>String(v)} band={w.trained} series={[{name:w.source,colour:colour(w.source),y:w.results.map(q=>q.mae)}]}/>})}
 <details><summary>Error by quartile of each recorded parameter</summary><div className="scroll"><table><thead><tr>{['Source','Parameter','Q1','Q2','Q3','Q4','Rank correlation','p'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{s.strata.filter(q=>q.family===family).map(q=><tr key={q.source+q.parameter}><td>{q.source}</td><td>{q.parameter}</td>{q.mae.map((v,i)=><td key={i}>{v.toFixed(4)}</td>)}<td>{q.rank===null?'—':q.rank.toFixed(3)}</td><td>{q.p===null?'—':q.p<.0001?'<0.0001':q.p.toFixed(4)}</td></tr>)}</tbody></table></div></details></section>
 <section><h2>Conclusions</h2><p>Derived from the numbers above by fixed rules. "Not supported" means that the data do not show it. They apply to simulated spectra only and say nothing about patients. {r.provenance.artifacts.length} models of this study are recorded as candidates, and no release can contain them.</p>
 {topics.map(x=>{const l=s.findings.filter(f=>f.topic===x);return <details key={x}><summary>{x} · {l.filter(f=>f.supported).length} of {l.length} supported</summary>{l.map((f,i)=><p key={i}><b className={f.supported?'live':'no'}>{f.supported?'✓ Supported':'✕ Not supported'}</b> {f.text}</p>)}</details>})}
 <div className="links"><a href={'/api/report/'+r.id}>↓ JSON</a><a href={'/api/export/'+r.id} download>↓ Reproducible export</a></div><p>The export contains the datasets. Check their authorization before you share it.</p></section></>
}
function Research({busy,task,history}){
 const [d,D]=S(null),[role,R]=S({}),[id,I]=S(''),[open,O]=S(null),[file,H]=S(null),[f,F]=S({name:'',kind:'simulated',source:'',authorization:'',non_patient:false})
 const refresh=()=>api('research').then(D)
 E(()=>{task('Loading research',refresh)},[])
 const studies=history.filter(r=>r.kind==='study'&&r.status==='passed').sort((a,b)=>b.date.localeCompare(a.date)),current=id||studies[0]?.id
 E(()=>{if(current&&open?.id!==current){O(null);api('report/'+current).then(O).catch(()=>O(null))}},[current])
 if(!d)return <p>Loading research…</p>
 const latest=[...new Map(d.datasets.map(x=>[x.name,x])).values()] as any[]
 const rows=latest.some(x=>x.name===d.generated)?latest:[{name:d.generated,detail:{kind:'simulated',labeled:true,source:'Generated by the first study'}},...latest]
 const names=v=>rows.filter(x=>role[x.name]===v).map(x=>({name:x.name}))
 const set=(k,v)=>F({...f,[k]:v})
 return <><section><h2>Research datasets</h2><p>Training sources are split by physical sample into training, validation, calibration and test. External sets are only evaluated. A study stops if they share a sample or a spectrum.</p>
 <div className="scroll"><table><thead><tr>{['Use in study','Dataset','Kind','Spectra','Samples','Labels','Source'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{rows.map(x=><tr key={x.name}><td><select aria-label={'Use '+x.name} value={role[x.name]||''} onChange={e=>R({...role,[x.name]:e.target.value})}><option value="">Not used</option>{x.detail.labeled&&<option value="train">Training source</option>}<option value="external">External set</option></select></td><td>{x.name} {x.version?'v'+x.version:''}</td><td>{x.detail.kind}</td><td>{x.detail.rows?.toLocaleString()??'—'}</td><td>{x.detail.samples?.toLocaleString()??'—'}</td><td>{x.detail.labeled?'Saturation':'None'}</td><td className="wrap" title={x.detail.authorization}>{x.detail.source}</td></tr>)}</tbody></table></div>
 <button disabled={!!busy||!names('train').length||names('train').length>4||names('external').length>8} onClick={()=>task('Running study',async()=>{const r=await api('research/study',JSON.stringify({train:names('train'),external:names('external')}));await refresh();if(r.status==='passed'){O(null);I(r.id)}return r})}>Run study</button><p>Trains ten models per source on this computer. Up to four training sources and eight external sets.</p></section>
 <section><h2>Import spectra</h2><p>CSV with the header r660, r730, r850 and optional sto2, group and numeric parameters, or an RGB PNG or TIFF that holds the three bands. Give repeated measurements of one sample the same group. 4 MiB maximum. MCX and PMCX folders are imported from the command line, as the README explains.</p>
 <input type="file" aria-label="Spectra file" accept=".csv,.png,.tif,.tiff" onChange={e=>H(e.target.files[0])}/><div className="form">
 <input type="text" aria-label="Dataset name" placeholder="Name, for example phantom-a" value={f.name} onChange={e=>set('name',e.target.value)}/><select aria-label="Kind of data" value={f.kind} onChange={e=>set('kind',e.target.value)}>{['simulated','phantom','measured'].map(k=><option key={k}>{k}</option>)}</select>
 <input type="text" aria-label="Source" placeholder="Source of the data" value={f.source} onChange={e=>set('source',e.target.value)}/><input type="text" aria-label="Authorization" placeholder="Why you may use them" value={f.authorization} onChange={e=>set('authorization',e.target.value)}/></div>
 <label><input type="checkbox" checked={f.non_patient} onChange={e=>set('non_patient',e.target.checked)}/>These data contain no patient data</label>
 <button disabled={!!busy||!file||!f.name||!f.source||!f.authorization||!f.non_patient} onClick={()=>task('Importing',async()=>{await api('research/import?'+new URLSearchParams({...f,non_patient:String(f.non_patient),fmt:/\.csv$/i.test(file.name)?'csv':'image'} as any),file);await refresh()})}>Import</button></section>
 {studies.length>0&&<>Study <select aria-label="Study" value={current} onChange={e=>I(e.target.value)}>{studies.map(r=><option key={r.id} value={r.id}>{r.date.slice(0,16).replace('T',' ')} UTC · {r.study.train.join(', ')}</option>)}</select></>}
 {open&&open.id===current?<StudyView key={open.id} r={open}/>:current&&<p>Loading study…</p>}</>
}
const share=['pre','inference','post'],shareInk=['#257de0','#f47230','#00b894'],mid=l=>[...l].sort((a,b)=>a-b)[l.length>>1]
function Measured({r}){
 const a=r.acceleration,[batch,A]=S(4096),i=a.protocol.batches.indexOf(batch),ran=a.engines.filter(e=>e.batches),failed=a.engines.filter(e=>e.error)
 const verdict=(e,o)=>{const c=a.comparisons.find(c=>c.engine===e&&c.reference===o&&c.batch===batch);return c?(c.verdict==='no clear difference'?'= no clear difference':(c.verdict==='faster'?'▲ ':'▼ ')+c.ratio.toFixed(2)+'×'):'—'}
 const best=e=>a.comparisons.find(c=>c.engine===e&&c.reference!=='torch'&&c.batch===batch)?.reference
 return <><section><small>MEASUREMENT {r.id.slice(0,8)} · {r.date.slice(0,16).replace('T',' ')} UTC · {r.hardware.gpu?.device||r.hardware.cpu}</small><h2>Latency and equivalence</h2>
 <select aria-label="Measured batch" value={batch} onChange={e=>A(+e.target.value)}>{a.protocol.batches.map(b=><option key={b} value={b}>{b.toLocaleString()} spectra</option>)}</select>
 <div className="scroll"><table><thead><tr>{['Engine','P50 · ms','P95','P99','Spectra / s','Max Δ','Limit','Whole path vs. PyTorch','vs. fastest CPU, one thread'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{ran.map(e=>{const b=e.batches[i];return <tr key={e.engine}><td>{names[e.engine]}</td><td>{b.p50.toFixed(4)}</td><td>{b.p95.toFixed(4)}</td><td>{b.p99.toFixed(4)}</td><td>{b.spectra_s.toLocaleString()}</td><td>{e.equivalent===null?'—':b.max_delta.toPrecision(2)}</td><td>{e.equivalent===null?'Other model':a.limits[e.engine]}</td><td>{verdict(e.engine,'torch')}</td><td>{best(e.engine)?verdict(e.engine,best(e.engine)):'—'}</td></tr>})}</tbody></table></div>
 {failed.map(e=><p key={e.engine}><b className="no">{names[e.engine]} not validated</b> {e.error}</p>)}
 <p>Faster or slower is stated only if every one of {a.protocol.processes} separate processes agrees. CPU engines use one thread here, so also compare the thread table below. P50, P95 and P99 cover inference with transfers. Synthetic spectra.</p>
 <h3>Where the time goes</h3>{ran.map(e=>{const b=e.batches[i];return <div className="stage" key={e.engine}><span>{names[e.engine]}</span><div>{share.map((s,j)=><i key={s} title={s+' '+pct(b.share[s])} style={{width:100*b.share[s]+'%',background:shareInk[j]}}/>)}</div><small>at most {b.ceiling.toFixed(1)}× faster</small></div>})}
 <div className="legend">{['Preprocessing','Inference and transfers','Output checks'].map((n,j)=><label key={n}><i style={{background:shareInk[j]}}/>{n}</label>)}<small>The limit on the right is what instant inference would give</small></div></section>
 <section><h2>Cold start, memory and precision</h2><div className="scroll"><table><thead><tr>{['Engine','Process start · ms','Model load','First inference','Warm P50','Memory growth · MiB','Device · MiB','Δ MAE','Max Δ, whole input domain'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{ran.map(e=><tr key={e.engine}><td>{names[e.engine]}</td><td>{mid(e.cold.import_ms).toFixed(0)}</td><td>{mid(e.cold.load_ms).toFixed(2)}</td><td>{mid(e.cold.first_ms).toFixed(2)}</td><td>{e.batches[a.protocol.batches.indexOf(a.protocol.cold_batch)].p50.toFixed(2)}</td><td>{mid(e.memory.map(m=>m.growth)).toFixed(0)}</td><td>{e.device_memory?(e.device_memory.peak??e.device_memory.current).toFixed(1):'—'}</td><td>{e.metrics.mae_change.toExponential(1)}</td><td>{e.equivalent===null?'—':e.domain_delta.toPrecision(2)}</td></tr>)}</tbody></table></div>
 <p>Process start loads every library and is the same work for all engines. First inference and warm P50 use {a.protocol.cold_batch.toLocaleString()} spectra. The input domain covers every ratio between the bands, far beyond the training range.{ran.some(e=>e.engine==='int8'&&e.domain_delta>a.limits.int8)&&' ONNX INT8 is only close to PyTorch near its training range. Do not use it for spectra marked as outside.'}</p>
 {a.engines[0].half_on_cpu&&<p>FP16 arithmetic changes the PyTorch output by at most {a.engines[0].half_on_cpu.metrics.max_delta.toPrecision(2)} on the test set and {a.engines[0].half_on_cpu.domain_delta.toPrecision(2)} on the whole domain. This was computed on the CPU and says nothing about speed.</p>}
 {a.sweep?.rows&&<details><summary>ONNX graph optimization and threads</summary><div className="scroll"><table><thead><tr>{['Graph optimization','Threads','Batch','Median · ms','Range of medians','Max Δ'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{a.sweep.rows.map(s=><tr key={s.level+s.threads+s.batch}><td>{s.level.replace('ORT_','').replace('ENABLE_','').replace('_ALL','').toLowerCase()}</td><td>{s.threads}</td><td>{s.batch.toLocaleString()}</td><td>{mid(s.medians).toFixed(3)}</td><td>{Math.min(...s.medians).toFixed(3)}–{Math.max(...s.medians).toFixed(3)}</td><td>{s.max_delta.toPrecision(2)}</td></tr>)}</tbody></table></div></details>}
 <div className="links"><a href={'/api/report/'+r.id}>↓ JSON</a><a href={'/api/export/'+r.id} download>↓ Reproducible export</a></div></section></>
}
function Acceleration({s,busy,task,history}){
 const h=s.hardware,runs=history.filter(r=>r.kind==='acceleration'&&r.status==='passed').sort((a,b)=>b.date.localeCompare(a.date)),[id,I]=S(''),[open,O]=S(null),current=id||runs[0]?.id
 E(()=>{if(current&&open?.id!==current){O(null);api('report/'+current).then(O).catch(()=>O(null))}},[current])
 const reason=(k,m)=>m.state==='validated'?(m.certificate?'Measured '+m.certificate.date.slice(0,16).replace('T',' ')+' UTC':'Reference platform, covered by the automated tests'):m.state==='unavailable'?'Not supported by this computer':m.certificate?.error||'Not measured under the current conditions'
 return <><section><h2>Engines on this computer</h2><p>An accelerated engine is experimental until it is measured here and matches PyTorch. Image analysis offers validated engines only. A change of driver, package, model or engine code makes it experimental again.</p>
 <div className="scroll"><table><thead><tr>{['Engine','Device','State',''].map((t,i)=><th key={i}>{t}</th>)}</tr></thead><tbody>{Object.entries(s.models).map(([k,m]:any)=><tr key={k}><td>{names[k]}</td><td>{['mps','mps_half','coreml'].includes(k)?'Apple':m.accelerated?'NVIDIA':'CPU'}</td><td><b className={m.state==='validated'?'live':m.state==='experimental'?'no':''}>{m.state}</b></td><td className="wrap">{reason(k,m)}</td></tr>)}</tbody></table></div>
 <button disabled={!!busy} onClick={()=>task('Measuring engines',async()=>{const r=await api('acceleration','null');if(r.status==='passed'){O(null);I(r.id)}return r})}>Measure engines</button><p>Three separate processes per engine. Takes a minute or more. Close other programs for steadier results.</p></section>
 <section><h2>{h.gpu?.device||'NVIDIA telemetry unavailable'}</h2><p>Device 0 · sampled every five seconds</p><div className="facts">{Object.entries(h.gpu||{'CUDA version of PyTorch':h.cuda,'Apple MPS':h.mps,Providers:h.providers.join(', ')}).map(([k,v])=><div key={k}><small>{k}</small><strong>{String(v??'Unavailable')}</strong></div>)}</div></section>
 {runs.length>1&&<>Measurement <select aria-label="Measurement" value={current} onChange={e=>I(e.target.value)}>{runs.map(r=><option key={r.id} value={r.id}>{r.date.slice(0,16).replace('T',' ')} UTC · {r.hardware.gpu?.device||r.hardware.cpu}</option>)}</select></>}
 {open&&open.id===current?<Measured key={open.id} r={open}/>:current&&<p>Loading measurement…</p>}</>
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
 const h=s.hardware,models=Object.keys(s.models),enabled=models.filter(k=>s.models[k].available),validated=models.filter(k=>s.models[k].state==='validated'),history=s.history,runs=history.filter(r=>r.kind==='benchmark'&&r.status==='passed').sort((a,b)=>b.date.localeCompare(a.date)),run=runs.find(r=>r.id===id)||runs[0]
 const facts=(o)=><div className="facts">{Object.entries(o).map(([k,v])=><div key={k}><small>{k}</small><strong>{String(v??'Unavailable')}</strong></div>)}</div>
 return <><aside><img src="/deepvision.png" alt="DeepVision Medical AI" style={{width:138,display:"block",margin:"-35px auto 10px"}}/><small>BioVision Inference Lab</small><nav>{pages.map((p,i)=><button key={p} className={page===i?'on':''} onClick={()=>P(i)}>{p}</button>)}</nav><p>Research use only<br/>No clinical validation</p></aside>
 <main><header><small>LAB / {String(page+1).padStart(2,'0')}</small><span>● {busy||s.active||'Idle'}</span></header><h1>{pages[page]}</h1>{err&&<p role="alert">{err}</p>}
 {page===0&&<>{facts({'Validated engines':validated.length,'Processor':h.cpu,'GPU telemetry':h.gpu?.device||'Unavailable','Benchmark runs':runs.length})}<section><small>LOCAL RUNTIME · PYTORCH {h.torch}</small><h2>Three-band oxygenation regression</h2><p>{validated.map(k=>names[k]).join('  ·  ')}</p><button onClick={()=>P(1)}>Analyze spectra →</button></section><Chart run={runs[0]}/></>}
 {page===1&&<section><h2>Reflectance input</h2><p>Leave empty for a synthetic field. Upload headerless CSV triples [0,1] or RGB PNG/TIFF encoding 660, 730, 850 nm in that order. Ordinary photos are unsuitable. 4 MiB maximum.</p>
 <input type="file" accept=".csv,.png,.tif,.tiff" onChange={e=>{H(e.target.files[0]);O(null)}}/><select value={model} onChange={e=>M(e.target.value)}>{validated.map(k=><option key={k} value={k}>{names[k]}</option>)}</select>
 <button disabled={!!busy} onClick={()=>task('Analyzing',async()=>{O(null);O(await api('infer/'+model+'?fmt='+(!file?'sample':/\.csv$/i.test(file.name)?'csv':'image'),file||''))})}>Run inference</button>
 {out&&<><h2>{out.source==='sample'?'Synthetic field':'Uploaded spectra'} · {names[out.engine]}</h2><p>{out.width} × {out.height} · Mean {out.mean.toFixed(4)} · {out.ms.toFixed(2)} ms including load</p><div className="maps"><MapView data={out} input/><MapView data={out} input={false}/>{out.outside&&<MapView data={out} outside/>}</div><p>{out.training_range.known?(100*out.training_range.share).toFixed(1)+'% of the spectra are outside the range of '+out.training_range.training+', where about '+Math.round(100-100*out.training_range.quantile)+'% is expected. Predictions there are not supported by the training data. A spectrum inside the range can still be predicted wrongly.':out.training_range.reason}</p><a download="prediction.json" href={'data:application/json,'+encodeURIComponent(JSON.stringify(out.map))}>↓ Predictions</a> <a download="prediction-with-provenance.json" href={'data:application/json,'+encodeURIComponent(JSON.stringify({map:out.map,raw:out.raw,width:out.width,height:out.height,out_of_range:out.out_of_range,training_range:out.training_range,outside:out.outside,engine:out.engine,provenance:out.provenance}))}>↓ With provenance</a></>}</section>}
 {page===2&&<Registry busy={busy} task={task} runs={history}/>}
 {page===3&&<section><h2>Convert neural checkpoint</h2><p>Creates a candidate and validates it on 4,096 synthetic spectra. The active model does not change until you promote the candidate in the model registry.</p><select aria-label="Conversion" value={target} onChange={e=>{T(e.target.value);V('');R(null)}}>{['onnx','fused','int8'].map(k=><option key={k} value={k}>{names[k]} · {k==='int8'?'static QDQ':'FP32'}</option>)}</select><select aria-label="Source version" value={source} onChange={e=>V(e.target.value)}><option value="">From active {target==='onnx'?'PyTorch':'ONNX'}</option>{versions.filter(v=>v.model===(target==='onnx'?'torch':'onnx')).map(v=><option key={v.id} value={v.version}>From {names[v.model]} v{v.version}</option>)}</select><button disabled={!!busy} onClick={()=>task('Converting',async()=>{R(null);const r=await api('convert/'+target+(source&&'?source='+source),'');R(r);return r})}>Convert and validate</button>{result&&<><h3>{result.status} · {names[result.keys[0]]} {result.provenance.outputs[0]?'v'+result.provenance.outputs[0].version:''}</h3>{result.validation&&facts(result.validation)}</>}</section>}
 {page===4&&<><section><h2>Benchmark settings</h2>{enabled.map(k=><label key={k}><input type="checkbox" checked={keys.includes(k)} onChange={()=>K(keys.includes(k)?keys.filter(x=>x!==k):[...keys,k])}/>{names[k]}</label>)}<p>5 warm-ups · 50 measured repetitions · synthetic spectra</p><select value={batch} onChange={e=>A(+e.target.value)}>{[1,16,64,256,1024,4096].map(b=><option key={b} value={b}>{b} spectra</option>)}</select><button disabled={!keys.length||!!busy} onClick={()=>task('Measuring',async()=>{const r=await api('benchmark?batch='+batch,JSON.stringify(keys));if(r.status==='passed')I(r.id);return r})}>Run benchmark</button></section>
 History <select value={run?.id||''} onChange={e=>I(e.target.value)}>{runs.map(r=><option value={r.id} key={r.id}>{r.date.slice(0,19)} UTC · batch {r.batch}</option>)}</select><Chart run={run}/><Tradeoff run={run}/></>}
 {page===5&&<Acceleration s={s} busy={busy} task={task} history={history}/>}
 {page===6&&<section><h2>Experiment archive</h2><p>{h.os} · Python {h.python} · ONNX Runtime {h.ort}</p><Archive history={history} task={task}/></section>}
 {page===7&&<Research busy={busy} task={task} history={history}/>}
 </main></>
}
ReactDOM.createRoot(document.getElementById('root')).render(<App/>)
