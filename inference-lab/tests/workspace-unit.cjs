const assert=require("node:assert/strict");
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path"),zlib=require("node:zlib");
const filename=path.join(__dirname,"../frontend/workspace/workspace.js");
const source=fs.readFileSync(filename,"utf8");
// Run the JS functions without a DOM; the production script remains unchanged.
const end=source.lastIndexOf('  for(const id of ["reflectance","oxygen"]){');
assert(end>0);
const sandbox={Blob,TextEncoder,Uint8Array,Float32Array,Math,Number,Array};
sandbox.globalThis=sandbox;
vm.runInNewContext(source.slice(0,end)+'\nglobalThis.test={createPhantom,validateResult,stats,state,color,defaultRegions,inferenceEngines};})();',sandbox);
(async()=>{
  const {createPhantom,validateResult,stats,state,color,defaultRegions,inferenceEngines}=sandbox.test;
  const p=createPhantom(),q=createPhantom();
  assert.equal(p.w,352);assert.equal(p.h,264);assert.equal(p.bytes.length,p.w*p.h*3);
  assert.equal(Buffer.compare(Buffer.from(p.bytes),Buffer.from(q.bytes)),0);
  assert(p.truth.every(v=>Number.isFinite(v)&&v>=.199&&v<=.981));
  assert(p.bytes.every(v=>v>0));
  const png=Buffer.from(await p.blob.arrayBuffer());
  assert.equal(png.subarray(0,8).toString("hex"),"89504e470d0a1a0a");
  assert.equal(png.readUInt32BE(16),352);assert.equal(png.readUInt32BE(20),264);assert.equal(png[24],8);assert.equal(png[25],2);
  let at=8,parts=[];
  while(at<png.length){const n=png.readUInt32BE(at),tag=png.subarray(at+4,at+8).toString();if(tag==="IDAT")parts.push(png.subarray(at+8,at+8+n));at+=n+12}
  const scan=zlib.inflateSync(Buffer.concat(parts)),stride=p.w*3;
  assert.equal(scan.length,p.h*(stride+1));
  for(let y=0;y<p.h;y++){assert.equal(scan[y*(stride+1)],0);assert.equal(Buffer.compare(scan.subarray(y*(stride+1)+1,(y+1)*(stride+1)),Buffer.from(p.bytes.subarray(y*stride,(y+1)*stride))),0)}
  assert.equal(inferenceEngines({torch:{available:true},cuda:{available:true},half:{available:true,state:"experimental"},ort_gpu:{available:true,state:"validated"}}).map(([k])=>k).join(","),"torch,ort_gpu");
  const good={width:2,height:2,input:[100,120,140,100,120,140,150,160,170,200,210,220],map:[.2,.4,.6,.8],outside:[1,0,0,1],preview_peak:.9};
  validateResult(good);
  for(const edited of [{map:[NaN,.4,.6,.8]},{map:[.2]},{outside:[1]},{preview_peak:0},{width:0},{input:[1]}])assert.throws(()=>validateResult({...good,...edited}));
  state.result=good;defaultRegions();
  const s=stats({x:0,y:0,w:2,h:2});
  assert.equal(s.n,4);assert(Math.abs(s.mean-.5)<1e-12);assert.equal(s.outside,.5);assert(Math.abs(s.std-Math.sqrt(.05))<1e-12);
  assert.equal(color(0).join(","),"8,5,28");assert.equal(color(1).join(","),"252,248,170");
  if(process.env.BIOVISION_PHANTOM_PNG)fs.writeFileSync(process.env.BIOVISION_PHANTOM_PNG,png);
  console.log("Workspace unit checks passed (deterministic phantom, RGB PNG, validation, ROI statistics)");
})().catch(error=>{console.error(error);process.exitCode=1});
