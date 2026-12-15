const {chromium, launchOptions} = require('../common/browser.cjs');
require('../common/browser.cjs').useOutput('DJI_01_Campus_Structured');
(async()=>{
 const b=await chromium.launch({...launchOptions,args:['--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--disable-background-networking']});
 try{const p=await b.newPage({viewport:{width:1220,height:776}});p.on('pageerror',e=>console.log(e.message.slice(0,300)));
 await p.goto(require('url').pathToFileURL(require('path').resolve('楼群独立预览.html')).href,{timeout:90000});
 await p.waitForFunction(()=>window.ready||window.failed,null,{timeout:90000});
 if(await p.evaluate(()=>window.failed))throw Error(await p.locator('#msg').textContent());
 await p.screenshot({path:'work/standalone.jpg',quality:90});for(const k of ['fins','color','white']){await p.locator('#'+k).click();console.log(k,await p.locator('#'+k).innerText());await p.locator('#'+k).click()}
 for(const id of [0,3,4,10,11,9,12,15,16]){await p.locator('[data-i="'+id+'"]').click();await p.waitForTimeout(60)}console.log('OK')
 }finally{await b.close()}
})().catch(e=>{console.log(e);process.exitCode=1})
