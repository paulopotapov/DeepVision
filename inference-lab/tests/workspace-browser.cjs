/* Run against a running BioVision lab:
   node tests/workspace-browser.cjs [http://127.0.0.1:18741]
   Set BIOVISION_BROWSER=chromium (or leave default Chrome channel).
   Optional BIOVISION_WORKSPACE_SHOT writes a screenshot of that server. */
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
(async()=>{
  const browser=await chromium.launch(process.env.BIOVISION_BROWSER==="chromium"?{executablePath:process.env.CHROMIUM_PATH||"/usr/bin/chromium",headless:true,args:["--no-sandbox"]}:{channel:"chrome",headless:true});
  try{
    const p=await browser.newPage({viewport:{width:1440,height:960}}),errors=[];
    p.on("pageerror",error=>errors.push(error.message));
    const base=process.argv[2]||"http://127.0.0.1:18741";
    const inferred=p.waitForResponse(r=>r.url().includes("/api/infer/")&&r.request().method()==="POST",{timeout:90000});
    await p.goto(base+"/workspace/");
    const response=await inferred;assert(response.ok(),await response.text());const data=await response.json();
    assert.equal(data.width,352);assert.equal(data.height,264);assert.equal(data.map.length,352*264);
    await p.locator("#roi-mean").waitFor();
    await p.waitForFunction(()=>document.querySelector("#roi-mean").textContent.endsWith("%"));
    assert.equal(await p.locator("#dimensions").textContent(),"352 × 264");
    assert.equal(await p.locator("#reflectance-empty").isVisible(),false);
    assert.equal(await p.locator("#oxygen-empty").isVisible(),false);
    assert.equal(await p.locator("#error").isVisible(),false);
    const before=await p.locator("#roi-count").textContent();
    const r=await p.locator("#oxygen").boundingBox();
    await p.mouse.move(r.x+r.width*.21,r.y+r.height*.30);
    await p.mouse.down();await p.mouse.move(r.x+r.width*.38,r.y+r.height*.49,{steps:5});await p.mouse.up();
    assert.notEqual(await p.locator("#roi-count").textContent(),before);
    await p.locator("[data-roi='1']").click();
    assert.equal(await p.locator("#roi-tag").textContent(),"ROI 02");
    await p.locator("#reflectance").focus();await p.keyboard.press("ArrowRight");
    await p.locator("#reset-rois").click();
    if(data.outside)await p.locator("#show-ood").check();
    const save=p.waitForEvent("download");await p.locator("#export").click();const downloaded=await save;
    assert.equal(downloaded.suggestedFilename(),"biovision-inference.json");
    const fs=require("node:fs");const doc=JSON.parse(fs.readFileSync(await downloaded.path(),"utf8"));
    assert.equal(doc.inference.map.length,data.map.length);assert.equal(doc.regions.length,2);
    assert.equal(doc.source.generator,"analytic-vascular-v1");
    assert.equal(doc.inference.provenance.models[0].version,data.provenance.models[0].version);
    if(data.outside)await p.locator("#show-ood").uncheck();await p.locator("[data-roi='0']").click();
    if(process.env.BIOVISION_WORKSPACE_SHOT)await p.screenshot({path:process.env.BIOVISION_WORKSPACE_SHOT,fullPage:true});
    await p.setViewportSize({width:390,height:844});await p.waitForTimeout(100);
    assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),"Mobile overflow");
    await p.selectOption("#source","file");
    assert(await p.locator("#run").isDisabled());
    await p.locator("#upload").setInputFiles({name:"bands.csv",mimeType:"text/csv",buffer:Buffer.from(".5,.6,.7\n.6,.7,.8")});
    assert(await p.locator("#run").isDisabled());
    await p.locator("#non-patient").check();assert(await p.locator("#run").isEnabled());
    const csv=p.waitForResponse(r=>r.url().includes("/api/infer/")&&r.request().method()==="POST");
    await p.locator("#run").click();const small=await(await csv).json();
    assert.equal(small.width,1);assert.equal(small.height,2);
    await p.waitForFunction(()=>document.querySelector("#dimensions").textContent==="1 × 2");
    assert.deepEqual(errors,[]);
    console.log("Workspace browser checks passed");
  }finally{await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
