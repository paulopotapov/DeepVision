const ts=require('typescript'),fs=require('fs')
const result=ts.transpileModule(fs.readFileSync('frontend/lab.tsx','utf8'),{reportDiagnostics:true,compilerOptions:{jsx:ts.JsxEmit.React,target:ts.ScriptTarget.ES2020}})
if(result.diagnostics.length)throw Error(result.diagnostics.map(d=>d.messageText))
fs.writeFileSync('frontend/lab.js',result.outputText)
