const {chromium, launchOptions} = require('../common/browser.cjs');
require('../common/browser.cjs').useOutput('DJI_01_Campus_Structured');
(async()=>{
 const b=await chromium.launch({...launchOptions,args:['--enable-unsafe-swiftshader','--ignore-gpu-blocklist','--disable-background-networking']});
 try{const p=await b.newPage({viewport:{width:1220,height:776}});p.on('pageerror',e=>console.log(e.message.slice(0,300)));
 await p.goto(require('url').pathToFileURL(require('path').resolve('DJI_01_Offline.html')).href,{timeout:90000});
 await p.waitForFunction(()=>window.ready||window.failed,null,{timeout:90000});
 if(await p.evaluate(()=>window.failed))throw Error(await p.locator('#msg').textContent());
 await p.screenshot({path:'work/verified.jpg',quality:90});for(const k of ['outer','green','fins','fill','color','white']){await p.locator('#'+k).click();console.log(k,await p.locator('#'+k).innerText());await p.locator('#'+k).click()}
 console.log('OK')
 }finally{await b.close()}
})().catch(e=>{console.log(e);process.exitCode=1})
