const {chromium, launchOptions} = require('../common/browser.cjs');
require('../common/browser.cjs').useOutput('DJI_01_AutoStage1');
const path=require('node:path'),url=require('node:url');
(async()=>{
const browser=await chromium.launch({...launchOptions,args:['--no-first-run','--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--disable-background-networking','--disable-extensions']});
try{
const page=await browser.newPage({viewport:{width:1440,height:910}});page.on('pageerror',e=>console.log(e.message.slice(0,250)));page.on('console',m=>console.log(m.text().slice(0,140)));
await page.goto(url.pathToFileURL(path.resolve('Auto_Compare.html')).href,{timeout:60000});
await page.waitForFunction(()=>window.loaded||window.failed,null,{timeout:60000});if(await page.evaluate(()=>window.failed))throw Error('preview failed');
await page.locator('#ref').click();await page.locator('#old').click();await page.locator('#auto').click();await page.locator('#fins').click();console.log('button',await page.locator('#fins').innerText());
for(let [k,...args] of [['all',0,0],['new',5,0],['prior',5,1],['photo',5,2],['front',1,0],['slats',2,0],['hide',2,0,0,true],['rear',3,0],['up',4,0],['semantic',1,0,2],['white',0,0,1]]){
 if(k==='new') await page.setViewportSize({width:1874,height:1408});if(k==='front')await page.setViewportSize({width:1440,height:910});
 await page.evaluate(p=>window.showTest(...p),args);await page.waitForTimeout(110);await page.screenshot({path:'work/v_'+k+'.jpg',quality:95});console.log(k)
}
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
