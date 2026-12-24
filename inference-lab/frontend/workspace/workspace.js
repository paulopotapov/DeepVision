"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const names = {torch:"PyTorch FP32",tree:"XGBoost",onnx:"ONNX FP32",fused:"ONNX fused",int8:"ONNX INT8",cuda:"CUDA FP32",half:"CUDA FP16",ort_gpu:"ONNX CUDA",trt:"TensorRT EP"};
  const cpu = ["torch","tree","onnx","fused","int8"];
  const colors = ["#55d5c7","#e5b866"];
  const ramp = [[8,5,28],[52,8,81],[120,11,100],[179,38,82],[229,91,59],[249,166,48],[252,248,170]];
  const fmt = (n,d=1) => Number.isFinite(n) ? n.toFixed(d) : "—";
  const pct = n => Number.isFinite(n) ? fmt(100*n,1)+"%" : "—";
  const clamp = (x,a,b) => Math.min(b,Math.max(a,x));
  const state = {status:null,result:null,source:null,regions:[],active:0,busy:false,drag:null,bases:[],phantom:null};

  // Deterministic analytical phantom, not a medical image. The Beer–Lambert-like
  // coefficients, depth and scattering model follow spectral.optics. The
  // branching geometry is illustrative. Output is a genuine 3-band RGB PNG
  // (channels encode 660, 730, 850 nm, not a photograph), fed to /api/infer.
  const phantomSpec = {name:"Vascular phantom 014",generator:"analytic-vascular-v1",width:352,height:264,seed:14,bands_nm:[660,730,850]};
  function createPhantom() {
    const {width:w,height:h}=phantomSpec;
    const paths=[
      {r:.018,p:[[-.04,.91],[.20,.69],[.35,.55],[.54,.48],[.75,.28],[1.04,.10]]},
      {r:.011,p:[[.23,.67],[.29,.49],[.19,.24],[.24,-.05]]},
      {r:.011,p:[[.38,.54],[.46,.36],[.54,.17],[.48,-.04]]},
      {r:.010,p:[[.55,.47],[.70,.57],[.85,.56],[1.04,.66]]},
      {r:.008,p:[[.73,.30],[.68,.17],[.79,-.04]]},
      {r:.008,p:[[.19,.73],[.30,.80],[.50,.90],[.66,1.04]]},
      {r:.006,p:[[.30,.47],[.12,.41],[-.04,.28]]},
      {r:.006,p:[[.46,.36],[.33,.24],[.34,.04]]},
      {r:.006,p:[[.70,.57],[.68,.72],[.80,.96]]},
      {r:.005,p:[[.85,.56],[.90,.43],[1.03,.37]]},
      {r:.0045,p:[[.36,.84],[.45,.72],[.56,.68]]},
      {r:.0045,p:[[.24,.15],[.10,.10],[-.04,.01]]},
      {r:.004,p:[[.54,.17],[.68,.11],[.73,-.03]]}
    ];
    // Smooth piecewise Catmull–Rom centre lines.
    const segments=[];
    for(const {r,p} of paths){
      let prev=p[0];
      for(let j=0;j<p.length-1;j++){
        const a=p[Math.max(0,j-1)],b=p[j],c=p[j+1],d=p[Math.min(p.length-1,j+2)];
        for(let i=1;i<=9;i++){
          const t=i/9,t2=t*t,t3=t2*t;
          const q=[0,1].map(k=>.5*((2*b[k])+(-a[k]+c[k])*t+(2*a[k]-5*b[k]+4*c[k]-d[k])*t2+(-a[k]+3*b[k]-3*c[k]+d[k])*t3));
          const dx=q[0]-prev[0],dy=q[1]-prev[1];
          segments.push({x:prev[0],y:prev[1],dx,dy,len:dx*dx+dy*dy,r:r*(1-.18*(j+t)/(p.length-1))});
          prev=q;
        }
      }
    }
    let seed=phantomSpec.seed;
    const random=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
    const bytes=new Uint8Array(w*h*3),truth=new Float32Array(w*h);
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const u=x/(w-1),v=y/(h-1),grain=(random()+random()+random()-1.5);
      let vessel=0,halo=0;
      for(const s of segments){
        const ax=u-s.x,ay=v-s.y;
        if(Math.abs(ax)>.22||Math.abs(ay)>.22)continue;
        const t=clamp((ax*s.dx+ay*s.dy)/s.len,0,1);
        const ds=((ax-s.dx*t)**2+(ay-s.dy*t)**2)/(s.r*s.r);
        if(ds<18){vessel=Math.max(vessel,Math.exp(-ds*1.65));halo=Math.max(halo,Math.exp(-ds*.32))}
      }
      const texture=.50*Math.sin(u*19+v*12)+.30*Math.sin(v*37-u*14)+.20*Math.sin(u*65+v*48);
      const cloud=Math.sin(u*8+v*5)*Math.cos(v*9-u*4);
      const patch=Math.exp(-((u-.69)**2+(v-.75)**2)*25);
      const saturation=clamp(.79+.065*cloud+.035*texture-.17*patch-.46*vessel-.055*halo+.018*grain,.20,.98);
      const depth=clamp(.73+.14*texture+.10*cloud+.22*vessel+.02*grain,.35,1.3);
      const amplitude=clamp(.84+.035*cloud+.035*texture-.24*vessel-.08*halo+.02*grain,.5,.95);
      const power=-.20+.075*Math.sin(v*6+u*5);
      const idx=y*w+x; truth[idx]=saturation;
      for(let c=0;c<3;c++){
        const mu=saturation*[.12,.18,.42][c]+(1-saturation)*[1.2,.43,.28][c];
        const value=amplitude*(phantomSpec.bands_nm[c]/730)**power*Math.exp(-depth*mu)+(random()-.5)*.006;
        bytes[idx*3+c]=Math.round(255*clamp(value,.004,1));
      }
    }
    return {bytes,truth,w,h,blob:rgbPng(w,h,bytes)};
  }
  // PNG color type 2 (RGB). Stored DEFLATE blocks avoid browser-dependent
  // canvas PNG encoders emitting RGBA, which the API correctly rejects.
  const be = n => Uint8Array.of(n>>>24,n>>>16,n>>>8,n);
  function concat(...parts){
    const out=new Uint8Array(parts.reduce((n,p)=>n+p.length,0));let at=0;
    for(const p of parts){out.set(p,at);at+=p.length}return out;
  }
  function crc32(bytes){
    let c=0xffffffff;
    for(const b of bytes){c^=b;for(let i=0;i<8;i++)c=(c>>>1)^((c&1)?0xedb88320:0)}
    return (c^0xffffffff)>>>0;
  }
  function zlib(bytes){
    const pieces=[Uint8Array.of(0x78,0x01)];let a=1,b=0;
    for(let i=0;i<bytes.length;i+=65535){
      const size=Math.min(65535,bytes.length-i),inv=(~size)&65535;
      pieces.push(Uint8Array.of(i+size===bytes.length?1:0,size&255,size>>>8,inv&255,inv>>>8),bytes.subarray(i,i+size));
    }
    for(const v of bytes){a=(a+v)%65521;b=(b+a)%65521}
    pieces.push(be((b<<16)|a));return concat(...pieces);
  }
  function rgbPng(w,h,bands){
    const stride=w*3,scan=new Uint8Array(h*(stride+1));
    for(let y=0;y<h;y++)scan.set(bands.subarray(y*stride,(y+1)*stride),y*(stride+1)+1);
    const chunk=(tag,bytes)=>{
      const body=concat(new TextEncoder().encode(tag),bytes);
      return concat(be(bytes.length),body,be(crc32(body)));
    };
    return new Blob([Uint8Array.of(137,80,78,71,13,10,26,10),
      chunk("IHDR",concat(be(w),be(h),Uint8Array.of(8,2,0,0,0))),
      chunk("IDAT",zlib(scan)),chunk("IEND",new Uint8Array(0))],{type:"image/png"});
  }
  async function api(path,body){
    const response=await fetch("/api/"+path,body===undefined?{}:{method:"POST",body,headers:typeof body==="string"?{"Content-Type":"application/json"}:{}});
    let data;
    try{data=await response.json()}catch{throw Error("Server returned HTTP "+response.status+" without JSON")}
    if(!response.ok)throw Error(typeof data.detail==="string"?data.detail:JSON.stringify(data.detail||"HTTP "+response.status));
    return data;
  }
  function message(text=""){
    $("error").hidden=!text;$("error").textContent=text;
  }
  function engineLabel(key){return names[key]||key}
  // Legacy status exposes CPU engines; newer BIL-005 status explicitly
  // distinguishes experimental engines from validated ones.
  const inferenceEngines = models => Object.entries(models||{}).filter(([k,v])=>v.available&&(v.state===undefined?cpu.includes(k):v.state==="validated"));
  function controls(){
    const available=inferenceEngines(state.status?.models).map(([k])=>k);
    const availableCpu=cpu.filter(k=>state.status?.models?.[k]?.available);
    const validUpload=$("source").value!=="file"||($("upload").files.length&&$("non-patient").checked);
    const blocked=state.busy||Boolean(state.status?.active);
    $("engine").disabled=blocked||!available.length;
    $("source").disabled=state.busy;$("upload").disabled=state.busy;$("non-patient").disabled=state.busy;
    $("run").disabled=blocked||!available.length||!validUpload;
    $("benchmark").disabled=blocked||!availableCpu.length;
    $("export").disabled=state.busy||!state.result;
    $("reset-rois").disabled=!state.result;
    $("show-ood").disabled=!state.result?.outside;
  }
  async function refresh(){
    try{
      const data=await api("status");state.status=data;
      const previous=$("engine").value,enabled=inferenceEngines(data.models);
      $("engine").replaceChildren(...enabled.map(([k])=>new Option(engineLabel(k),k)));
      if(!enabled.length)$("engine").append(new Option("No engine available",""));
      else $("engine").value=enabled.some(([k])=>k===previous)?previous:enabled.some(([k])=>k==="onnx")?"onnx":enabled[0][0];
      $("connection-dot").classList.add("ready");$("connection").textContent=data.active?"Local · busy":"Local · connected";
      $("status-runtime").textContent=data.hardware?.cpu?String(data.hardware.cpu).slice(0,70):"LOCAL API";
      if(!state.busy && !state.result)$("run-info").textContent=data.active?"A lab job is running.":enabled.length?"Ready to analyze.":"No engine available.";
      updateBenchmark();controls();return true;
    }catch(e){
      state.status=null;$("connection-dot").classList.remove("ready");$("connection").textContent="Local · unavailable";
      $("run-info").textContent="Start the BioVision server.";
      message(e.message);controls();return false;
    }
  }
  function updateBenchmark(){
    const history=state.status?.history||[];
    const run=history.filter(x=>x.kind==="benchmark"&&x.status==="passed"&&Array.isArray(x.results)).sort((a,b)=>String(b.date).localeCompare(String(a.date)))[0];
    const tbody=$("benchmark-results");tbody.replaceChildren();
    if(!run||!run.results.length){
      const tr=tbody.insertRow(),td=tr.insertCell();td.colSpan=2;td.textContent="No recorded result";
      $("benchmark-label").textContent="Synthetic benchmark";$("benchmark-report").hidden=true;return;
    }
    $("benchmark-label").textContent="Latest completed run · batch "+(run.batch??"—");
    for(const row of run.results){
      const tr=tbody.insertRow();tr.insertCell().textContent=engineLabel(row.engine);
      tr.insertCell().textContent=fmt(row.mae,4);
    }
    $("benchmark-report").href="/api/report/"+encodeURIComponent(run.id);
    $("benchmark-report").hidden=false;
  }
  function resetResult(){
    state.result=null;state.regions=[];state.bases=[];state.drag=null;
    for(const id of ["reflectance","oxygen"]){const c=$(id);c.width=1;c.height=1}
    $("reflectance-empty").hidden=false;$("oxygen-empty").hidden=false;
    for(const id of ["roi-mean","roi-std","roi-count","roi-outside","result-engine","result-version","result-time","dimensions","map-stats"])$(id).textContent="—";
    $("range-note").textContent="Outside-distribution information will appear after inference. Predictions are not clinical measurements.";
    $("range-note").classList.remove("warning");$("status-model").textContent="MODEL NOT LOADED";
    $("show-ood").checked=false;drawSpectrum();controls();
  }
  function sourceChanged(){
    const source=$("source").value,file=$("upload").files[0];
    $("upload-controls").hidden=source!=="file";
    const title=source==="phantom"?phantomSpec.name:source==="sample"?"Built-in synthetic field":file?.name||"Choose a spectral file";
    $("source-name").textContent=title;
    $("source-detail").replaceChildren(document.createTextNode(source==="file"?"Declared non-patient bands":"Analytic simulation"),document.createElement("br"));
    const span=document.createElement("span");span.textContent="660 / 730 / 850 nm";$("source-detail").append(span);
    $("work-description").textContent=(source==="file"?"User-supplied reflectance":"Simulated reflectance")+" · three-band oxygenation regression";
    $("status-source").textContent=source==="phantom"?"SIMULATED PHANTOM":source==="sample"?"SYNTHETIC FIELD":"DECLARED NON-PATIENT INPUT";
    resetResult();message("");controls();
  }
  function validateResult(result){
    const {width:w,height:h,input,map,outside,preview_peak:peak}=result,n=w*h;
    if(Math.max(w,h)>8192)throw Error("This workspace supports image previews up to 8192 pixels on one side. Use the full lab or split a long CSV into smaller files.");
    if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||n>262144||
      !Array.isArray(input)||input.length!==n*3||!input.every(v=>Number.isInteger(v)&&v>=0&&v<=255)||
      !Array.isArray(map)||map.length!==n||!map.every(v=>Number.isFinite(v)&&v>=0&&v<=1)||
      !Number.isFinite(peak)||peak<=0||peak>1||
      (outside!=null&&(!Array.isArray(outside)||outside.length!==n||!outside.every(v=>v===0||v===1))))
      throw Error("The lab returned invalid or incomplete image data.");
  }
  async function runInference(){
    if(state.busy||$("run").disabled)return;
    const selection=$("source").value,model=$("engine").value,file=$("upload").files[0];
    state.busy=true;message("");resetResult();controls();
    $("run-info").textContent="Preparing spectra…";
    try{
      let body="",format="sample",source={kind:selection,name:$("source-name").textContent};
      if(selection==="phantom"){
        state.phantom ||= createPhantom();body=state.phantom.blob;format="image";
        source={...source,...phantomSpec};
      }else if(selection==="file"){
        if(!file||!$("non-patient").checked)throw Error("Choose a spectral file and confirm it contains no patient data.");
        if(file.size>4194304)throw Error("The API accepts files up to 4 MiB.");
        body=file;format=/\.csv$/i.test(file.name)?"csv":"image";
        source.non_patient=true;
      }
      $("run-info").textContent="Running "+engineLabel(model)+"…";
      const result=await api("infer/"+encodeURIComponent(model)+"?fmt="+format,body);
      validateResult(result);
      state.result=result;state.source=source;
      defaultRegions();buildBases();render();
      $("run-info").textContent="Inference complete.";
    }catch(e){resetResult();message(e.message);$("run-info").textContent="Inference failed."}
    finally{state.busy=false;await refresh();controls()}
  }
  // Rendering is based only on the server's normalized input and returned model
  // predictions. The false-color display uses a fixed warm channel mapping.
  function color(v){
    const t=clamp(v,0,1)*(ramp.length-1),i=Math.min(ramp.length-2,Math.floor(t)),f=t-i;
    return ramp[i].map((c,k)=>Math.round(c+(ramp[i+1][k]-c)*f));
  }
  function buildBases(){
    const r=state.result;
    state.bases=["reflectance","oxygen"].map((id,j)=>{
      const canvas=document.createElement("canvas");canvas.width=r.width;canvas.height=r.height;
      const ctx=canvas.getContext("2d"),im=ctx.createImageData(r.width,r.height);
      for(let i=0;i<r.map.length;i++){
        const rgb=j?color(r.map[i]):[clamp(r.input[i*3+2]*1.18,0,255),r.input[i*3+1]*.86,r.input[i*3]*.84];
        im.data.set([...rgb,255],i*4);
      }
      ctx.putImageData(im,0,0);return canvas;
    });
  }
  function defaultRegions(){
    if(!state.result)return;
    const {width:w,height:h}=state.result;
    state.regions=[[.42,.42],[.67,.67]].map(([x,y])=>{
      const rw=Math.max(1,Math.round(w*.12)),rh=Math.max(1,Math.round(h*.13));
      return {x:clamp(Math.round(w*x-rw/2),0,w-rw),y:clamp(Math.round(h*y-rh/2),0,h-rh),w:rw,h:rh};
    });
  }
  function drawImages(){
    if(!state.result)return;
    for(const [j,id] of ["reflectance","oxygen"].entries()){
      const c=$(id),r=state.result;
      // Render at at least 320 pixels for high-contrast ROI outlines on small images.
      const scale=Math.max(1,Math.min(8,Math.ceil(320/Math.max(r.width,r.height))));
      c.width=r.width*scale;c.height=r.height*scale;
      const ctx=c.getContext("2d");
      ctx.imageSmoothingEnabled=false;ctx.drawImage(state.bases[j],0,0,c.width,c.height);
      if(j===1&&$("show-ood").checked&&r.outside){
        ctx.fillStyle="rgba(255,255,255,.55)";
        for(let i=0;i<r.outside.length;i++)if(r.outside[i]&&((i%r.width+Math.floor(i/r.width))%4===0))ctx.fillRect((i%r.width)*scale,Math.floor(i/r.width)*scale,scale,scale);
      }
      for(const [i,roi] of state.regions.entries()){
        const {x,y,w,h}=roi,isActive=i===state.active;
        ctx.strokeStyle=isActive?"#fff":colors[i];ctx.lineWidth=Math.max(1,scale*.65);
        ctx.strokeRect(x*scale+.5,y*scale+.5,Math.max(.5,w*scale-1),Math.max(.5,h*scale-1));
        if(c.width>100&&c.height>45){
          const label="ROI 0"+(i+1),font=Math.max(8,Math.floor(c.width/42));
          ctx.font="600 "+font+"px sans-serif";
          const by=Math.max(font+2,y*scale-3),bx=clamp(x*scale,0,Math.max(0,c.width-ctx.measureText(label).width-4));
          ctx.fillStyle="rgba(10,15,20,.78)";ctx.fillRect(bx,by-font-1,ctx.measureText(label).width+4,font+3);
          ctx.fillStyle=isActive?"#fff":colors[i];ctx.fillText(label,bx+2,by);
        }
      }
      $(id+"-empty").hidden=true;
    }
  }
  function stats(roi){
    const r=state.result;let n=0,s=0,ss=0,outside=0,bands=[0,0,0];
    for(let y=roi.y;y<roi.y+roi.h;y++)for(let x=roi.x;x<roi.x+roi.w;x++){
      const i=y*r.width+x,v=r.map[i];n++;s+=v;ss+=v*v;outside+=r.outside?.[i]||0;
      for(let j=0;j<3;j++)bands[j]+=r.input[i*3+j]*r.preview_peak/255;
    }
    const mean=s/n;
    return {n,mean,std:Math.sqrt(Math.max(0,ss/n-mean*mean)),outside:r.outside?outside/n:null,bands:bands.map(x=>x/n)};
  }
  function drawSpectrum(){
    const c=$("spectrum"),rect=c.getBoundingClientRect(),width=Math.max(1,Math.round(rect.width)),height=Math.max(1,Math.round(rect.height)),dpr=window.devicePixelRatio||1;
    c.width=Math.round(width*dpr);c.height=Math.round(height*dpr);
    const ctx=c.getContext("2d");ctx.scale(dpr,dpr);ctx.clearRect(0,0,width,height);
    if(width<100||height<100)return;
    const l=48,t=12,b=height-39,r=width-19;
    const x=i=>l+(r-l)*i/2,y=v=>b-(b-t)*v;
    ctx.font="11px system-ui";ctx.lineWidth=1;ctx.textBaseline="middle";
    for(let i=0;i<=5;i++){
      const v=i/5,yy=y(v);ctx.strokeStyle="#303b45";ctx.beginPath();ctx.moveTo(l,yy);ctx.lineTo(r,yy);ctx.stroke();
      ctx.fillStyle="#91a2ae";ctx.textAlign="right";ctx.fillText(v.toFixed(1),l-8,yy);
    }
    for(const [i,nm] of [660,730,850].entries()){
      const xx=x(i);ctx.strokeStyle="#303b45";ctx.beginPath();ctx.moveTo(xx,t);ctx.lineTo(xx,b);ctx.stroke();
      ctx.fillStyle="#91a2ae";ctx.textAlign="center";ctx.fillText(String(nm),xx,b+14);
    }
    ctx.fillStyle="#a5b4be";ctx.textAlign="center";ctx.fillText("Wavelength (nm)",(l+r)/2,height-5);
    ctx.save();ctx.translate(10,(t+b)/2);ctx.rotate(-Math.PI/2);ctx.fillText("Reflectance",0,0);ctx.restore();
    if(!state.result){ctx.fillStyle="#83949f";ctx.fillText("No spectrum selected",(l+r)/2,(t+b)/2);return}
    const labels=[];
    state.regions.forEach((roi,i)=>{
      const result=stats(roi);ctx.lineWidth=2;ctx.strokeStyle=colors[i];ctx.fillStyle=colors[i];
      ctx.beginPath();result.bands.forEach((v,j)=>j?ctx.lineTo(x(j),y(v)):ctx.moveTo(x(j),y(v)));ctx.stroke();
      result.bands.forEach((v,j)=>{ctx.beginPath();ctx.arc(x(j),y(v),3.7,0,Math.PI*2);ctx.fill()});
      labels.push("ROI "+(i+1)+": "+result.bands.map(v=>fmt(v,3)).join(", "));
    });
    c.setAttribute("aria-label","Approximate reflectance at 660, 730 and 850 nm. "+labels.join(". "));
  }
  function render(){
    if(!state.result)return;
    drawImages();drawSpectrum();
    const r=state.result,s=stats(state.regions[state.active]),model=r.provenance?.models?.[0],range=r.training_range||{};
    $("roi-tag").textContent="ROI 0"+(state.active+1);$("roi-tag").classList.toggle("amber",state.active===1);
    $("roi-mean").textContent=pct(s.mean);$("roi-std").textContent="Spatial SD "+fmt(s.std*100,1)+" pp (not uncertainty)";
    $("roi-count").textContent=s.n.toLocaleString();$("roi-outside").textContent=s.outside==null?"Unknown":pct(s.outside);
    $("result-engine").textContent=engineLabel(r.engine);$("result-version").textContent=model?.version!=null?"v"+model.version:"Unknown";
    $("result-time").textContent=Number.isFinite(r.ms)?fmt(r.ms,2)+" ms":"—";
    $("dimensions").textContent=r.width+" × "+r.height;
    $("map-stats").textContent="Mean "+pct(r.mean);
    $("status-model").textContent=engineLabel(r.engine)+(model?.version!=null?" · v"+model.version:"");
    $("range-note").textContent=(range.known?pct(range.share)+" of spectra outside the recorded training distribution. Values outside it are not supported by the training data; values inside it can still be wrong.":(range.reason||"Training distribution unavailable.")+" Predictions may be wrong.")+" No clinical validation.";
    $("range-note").classList.toggle("warning",!range.known||range.share>.05);controls();
  }
  function setActive(i){
    state.active=i;
    document.querySelectorAll(".roi-choice").forEach((b,j)=>{
      b.classList.toggle("selected",i===j);b.setAttribute("aria-pressed",String(i===j));b.querySelector("span").textContent=i===j?"Active":"";
    });
    render();
  }
  function pointer(c,e){
    const r=state.result,rect=c.getBoundingClientRect();
    // object-fit: contain; account for blank margins when aspect ratios differ
    const scale=Math.min(rect.width/c.width,rect.height/c.height);
    const w=c.width*scale,h=c.height*scale;
    return {x:clamp(Math.floor((e.clientX-rect.left-(rect.width-w)/2)/w*r.width),0,r.width-1),
      y:clamp(Math.floor((e.clientY-rect.top-(rect.height-h)/2)/h*r.height),0,r.height-1)};
  }
  for(const id of ["reflectance","oxygen"]){
    const c=$(id);
    c.addEventListener("pointerdown",e=>{
      if(!state.result||e.button!==0)return;e.preventDefault();c.focus();
      const p=pointer(c,e);state.drag={at:p,id:e.pointerId,canvas:c,previous:{...state.regions[state.active]},region:state.active};
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove",e=>{
      const d=state.drag;if(!d||d.id!==e.pointerId||d.canvas!==c)return;
      const p=pointer(c,e);state.regions[d.region]={x:Math.min(d.at.x,p.x),y:Math.min(d.at.y,p.y),w:Math.abs(d.at.x-p.x)+1,h:Math.abs(d.at.y-p.y)+1};render();
    });
    c.addEventListener("pointerup",e=>{
      const d=state.drag;if(!d||d.id!==e.pointerId||d.canvas!==c)return;
      const p=pointer(c,e);if(p.x===d.at.x&&p.y===d.at.y){
        const prev=d.previous,r=state.result;
        state.regions[d.region]={...prev,x:clamp(p.x-Math.floor(prev.w/2),0,r.width-prev.w),y:clamp(p.y-Math.floor(prev.h/2),0,r.height-prev.h)};
      }
      state.drag=null;render();
    });
    c.addEventListener("pointercancel",()=>{const d=state.drag;if(d){state.regions[d.region]=d.previous;state.drag=null;render()}});
    c.addEventListener("keydown",e=>{
      if(!state.result||!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key))return;e.preventDefault();
      const roi=state.regions[state.active],r=state.result,step=e.shiftKey?5:1;
      roi.x=clamp(roi.x+step*(Number(e.key==="ArrowRight")-Number(e.key==="ArrowLeft")),0,r.width-roi.w);
      roi.y=clamp(roi.y+step*(Number(e.key==="ArrowDown")-Number(e.key==="ArrowUp")),0,r.height-roi.h);render();
    });
  }
  $("source").addEventListener("change",sourceChanged);
  $("upload").addEventListener("change",()=>{$("non-patient").checked=false;sourceChanged()});
  $("non-patient").addEventListener("change",controls);
  $("engine").addEventListener("change",()=>{resetResult();message("")});
  $("run").addEventListener("click",runInference);
  $("show-ood").addEventListener("change",drawImages);
  $("reset-rois").addEventListener("click",()=>{defaultRegions();render()});
  document.querySelectorAll(".roi-choice").forEach(b=>b.addEventListener("click",()=>setActive(Number(b.dataset.roi))));
  $("export").addEventListener("click",()=>{
    if(!state.result)return;
    const result={source:state.source,inference:state.result,regions:state.regions.map(r=>({...r,summary:stats(r)})),reflectance_summary:"Approximate from 8-bit server preview"};
    const href=URL.createObjectURL(new Blob([JSON.stringify(result)],{type:"application/json"}));
    const a=document.createElement("a");a.href=href;a.download="biovision-inference.json";document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(href),1000);
  });
  $("benchmark").addEventListener("click",async()=>{
    if($("benchmark").disabled)return;
    const keys=cpu.filter(k=>state.status.models[k]?.available);
    state.busy=true;message("");controls();$("benchmark").textContent="Measuring…";
    try{const r=await api("benchmark?batch=1024",JSON.stringify(keys));if(r.status!=="passed")throw Error(r.error||"Benchmark failed.")}
    catch(e){message(e.message)}
    finally{state.busy=false;$("benchmark").textContent="Run CPU benchmark";await refresh();controls()}
  });
  if(window.ResizeObserver)new ResizeObserver(drawSpectrum).observe($("spectrum").parentElement);
  else window.addEventListener("resize",drawSpectrum);
  sourceChanged();
  refresh().then(ok=>{if(ok&&!$("run").disabled)runInference()});
  setInterval(()=>{if(!state.busy)refresh()},8000);
})();
