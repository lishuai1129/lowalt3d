const {chromium, launchOptions} = require('../common/browser.cjs');
require('../common/browser.cjs').useOutput('DJI_01_Campus_Structured');
const fs=require('node:fs');
(async()=>{
const browser=await chromium.launch({...launchOptions,args:['--no-first-run','--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--disable-background-networking','--disable-extensions']});
try{
const w=Number(process.argv[2]||1190);const page=await browser.newPage({viewport:{width:w,height:Math.round(w*.61)}});page.on('pageerror',e=>console.log(e.message.slice(0,260)));page.on('console',m=>console.log(m.text().slice(0,160)));
await page.goto(fs.readFileSync('work/serve.log','utf8').trim()+(process.argv[3]==='full'?'':'?main'),{timeout:90000});
await page.waitForFunction(()=>window.ready||window.failed,null,{timeout:100000});if(await page.evaluate(()=>window.failed))throw Error('preview failed');
console.log('loaded');await page.locator('#green').click();await page.locator('#green').click();
for(let i of (process.argv[4]||'0,1,2,3,4,5,6,7,8').split(',')){
 await page.evaluate(n=>window.setPose(+n),i);await page.waitForTimeout(120);await page.screenshot({path:'work/look'+i+'.jpg',quality:95});console.log(i)
}
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
