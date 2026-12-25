// Measure index.html on this computer and take the portfolio screenshots, with real graphics hardware if there is any.
// node capture.mjs OUTPUT_FOLDER [CHROME]    Needs Node 22 or later and Chrome. No packages.
import {spawn} from 'node:child_process';
import {existsSync,mkdirSync,mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir,cpus} from 'node:os';
import {join,resolve,dirname} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';

const out=resolve(process.argv[2]??'capture');mkdirSync(out,{recursive:true});
const here=dirname(fileURLToPath(import.meta.url));
const page=pathToFileURL([join(here,'index.html'),join(here,'biovision-demo.html')].find(existsSync)).href;
const chrome=process.argv[3]??['Google Chrome','Chromium','Microsoft Edge','Brave Browser'].map(n=>`/Applications/${n}.app/Contents/MacOS/${n}`).find(existsSync);
if(!chrome)throw new Error('Chrome was not found. Pass its path as the second argument');
const profile=mkdtempSync(join(tmpdir(),'biovision-'));      // never the profile of the user
const child=spawn(chrome,['--headless=new','--remote-debugging-port=0',`--user-data-dir=${profile}`,'--no-first-run',...(process.getuid?.()===0?['--no-sandbox']:[]),'about:blank'],{stdio:['ignore','ignore','pipe']});
try{
  const address=await new Promise((ok,no)=>{let s='';child.stderr.on('data',d=>{s+=d;const m=s.match(/ws:\/\/\S+/);if(m)ok(m[0])});child.on('exit',()=>no(new Error('Chrome closed: '+s)));setTimeout(()=>no(new Error('Chrome did not start')),30000).unref()});
  const socket=new WebSocket(address);await new Promise(r=>socket.onopen=r);
  let id=0;const waiting=new Map();
  socket.onmessage=e=>{const m=JSON.parse(e.data),w=waiting.get(m.id);if(w){waiting.delete(m.id);m.error?w[1](new Error(m.error.message)):w[0](m.result)}};
  const send=(method,params={},sessionId)=>new Promise((ok,no)=>{waiting.set(++id,[ok,no]);socket.send(JSON.stringify({id,method,params,sessionId}))});
  const {targetId}=await send('Target.createTarget',{url:'about:blank'});
  const {sessionId:s}=await send('Target.attachToTarget',{targetId,flatten:true});
  const run=async expression=>{const r=await send('Runtime.evaluate',{expression:`(async()=>{${expression}})()`,awaitPromise:true,returnByValue:true},s);if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception.description);return r.result.value};
  const wait=ms=>new Promise(r=>setTimeout(r,ms));
  const size=(width,height)=>send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:2,mobile:false},s);
  const shot=async name=>{await run('getSelection().removeAllRanges();if(!document.querySelector(".menu:not([hidden])"))document.activeElement?.blur();await document.fonts.ready');await wait(400);const r=await send('Page.captureScreenshot',{format:'png'},s);writeFileSync(join(out,name+'.png'),Buffer.from(r.data,'base64'));console.log(name)};
  const settled='for(let i=0;i<600&&!(document.body.dataset.ready&&!document.getElementById("run").disabled&&Object.keys(biovision.scenes[biovision.state.scene].scores).length===3);i++)await new Promise(r=>setTimeout(r,50));';
  await size(1440,960);
  await send('Page.navigate',{url:page},s);await wait(1500);
  await run(settled);
  const gpu=await run('return biovision.gpu&&{name:biovision.gpu.name,software:biovision.gpu.software,raw:biovision.gpu.raw,delta:biovision.gpu.delta}');
  console.log(gpu);
  await run('document.getElementById("run").click();await new Promise(r=>setTimeout(r,300));'+settled);
  await shot('biovision-card');
  await size(1600,900);await wait(300);
  await shot('1-image-analysis');
  await run('document.getElementById("model").click()');await shot('2-ai-model');
  await run('document.getElementById("device").click()');await shot('3-gpu-device');
  await run('document.dispatchEvent(new Event("pointerdown",{bubbles:true}));document.getElementById("device").click();document.querySelectorAll("nav .p")[1].click();await new Promise(r=>setTimeout(r,500));'+settled);
  await shot('4-low-oxygen');
  await run('location.hash="benchmarks";await new Promise(r=>setTimeout(r,300));await biovision.measure()');
  await shot('5-benchmarks');
  const device=await run('return biovision.device');
  writeFileSync(join(out,'device.json'),JSON.stringify({recorded:`${cpus()[0].model}, ${new Date().toISOString().slice(0,10)}`,renderer:gpu?.raw,delta:gpu?.delta,...device},null,1));
  await run('location.hash="models"');await wait(300);
  await shot('6-models');
  socket.close();
}finally{
  child.kill();await new Promise(r=>child.exitCode!==null||child.signalCode?r():child.once('exit',r));
  try{rmSync(profile,{recursive:true,force:true,maxRetries:5,retryDelay:200})}catch{console.log('Left behind:',profile)}      // Chrome can still be writing
}
