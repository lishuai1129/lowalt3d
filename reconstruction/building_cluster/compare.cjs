const {chromium, launchOptions} = require('../common/browser.cjs');
require('../common/browser.cjs').useOutput('DJI_01_Campus_Structured');
const fs=require('node:fs'),path=require('node:path'),url=require('node:url');
(async()=>{
 const b=await chromium.launch({...launchOptions,args:['--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--disable-background-networking']});
 try{
 for (let legacy of [true,false]){
 const p=await b.newPage({viewport:{width:1870,height:1000}});p.on('pageerror',e=>console.log(e.message.slice(0,240)));
 await p.goto(url.pathToFileURL(path.resolve('DJI_01_Viewer.html')).href);
 const file=legacy?'../DJI_01_Campus/DJI_01_Campus.glb':'DJI_01_Campus.glb';
 await p.locator('#pick').setInputFiles(path.resolve(file));await p.waitForFunction(()=>window.ready||window.failed,null,{timeout:90000});
 if(await p.evaluate(()=>window.failed))throw Error('failed');
 for (let i of [9,10,11,0,3,4,13,14,12,7,15]){
 if(legacy&&![9,10,11,0,3,4,15].includes(i))continue;
 await p.evaluate(n=>window.setPose(n,n===15?[[-28,17,-110],[-33,-.5,-45]]:null),i);
 await p.waitForTimeout(110);await p.screenshot({path:'work/'+(legacy?'before':'after')+i+'.jpg',quality:96});console.log(legacy,i)
 }await p.close()
 }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
