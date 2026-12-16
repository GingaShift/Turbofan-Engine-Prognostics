import {readFile, access} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {resolve,dirname} from 'node:path';
import validator from 'gltf-validator';
import {firefox,webkit} from 'playwright';
import {serve} from './server.mjs';
import {launch} from './capture.mjs';

process.chdir(fileURLToPath(new URL('.',import.meta.url)));
const docs='../docs/';
const text=path=>readFile(path,'utf8');
const readRows=async path=>(await text('../report/results/m4_'+path+'.csv')).trim().split(/\r?\n/).slice(1);
const saved=JSON.parse(await text(docs+'data.json'));
const {metrics,intervals,endpoints,history:h}=saved;
const training=(await text('../data/raw/CMAPSSData/train_FD001.txt')).trim().split(/\r?\n/).slice(0,192);
const oof=(await readRows('development/predictions')).filter(r=>r.startsWith('1,'));
assert.equal(h.s3.length,192);
assert.equal(oof.length,192);
for(let i=0;i<192;i++){
  const r=training[i].trim().split(/\s+/).map(Number);
  const p=oof[i].split(',').map(Number);
  assert.deepEqual([h.unit,i+1,h.s3[i],h.s4[i]],[r[0],r[1],r[7],r[8]]);
  assert.deepEqual([h.unit,i+1,h.rul[i],h.stacking[i],h.fold],[p[0],p[1],p[2],p[6],p[8]]);
}
for(const [file,rows] of [['metrics',metrics],['predictions',endpoints],['bootstrap_95ci',intervals]]){
  const lines=await readRows('official_test/'+file);
  for(const row of rows){
    assert(lines.some(line=>line.split(',').every((val,i)=>String(Object.values(row)[i])===
      (val!==''&&isFinite(val)?String(Number(val)):val))),file+' differs from saved CSV');
  }
}
assert.deepEqual([metrics.length,intervals.length,endpoints.length],[4,3,100]);
assert.deepEqual(intervals.map(r=>r.metric).sort(),['mae_true','nasa_score','rmse_true']);
assert(intervals.every(row=>row.model==='lstm' && row.reference==='m3_stacking'));
console.log('All 192 training cycles, 100 official endpoints, 4 models and 3 paired intervals match the saved files.');

const model=await validator.validateBytes(await readFile(docs+'turbofan.glb'));
assert.equal(model.issues.numErrors,0);
assert.equal(model.issues.numWarnings,0);
assert.equal(model.info.animationCount,1);
assert(model.info.totalVertexCount>50000);
console.log('Animated glTF passed validation.',model.info.totalVertexCount,'unique vertices.');
const png=await readFile(docs+'turbofan.png');
assert.deepEqual([png.readUInt32BE(16),png.readUInt32BE(20)],[3840,2160]);
const gif=await readFile('../assets/readme/turbofan.gif');
assert(gif.length<10_000_000);
assert.deepEqual([gif.readUInt16LE(6),gif.readUInt16LE(8)],[768,432]);
assert(gif.includes(Buffer.from('NETSCAPE2.0\x03\x01\x00\x00')));
const webp=await readFile('../assets/readme/turbofan.webp');
assert(webp.length<gif.length);
const delays=[];
let repeats;
for(let offset=12;offset<webp.length;){
  const size=webp.readUInt32LE(offset+4);
  const chunk=webp.toString('ascii',offset,offset+4);
  if(chunk==='ANIM') repeats=webp.readUInt16LE(offset+12);
  if(chunk==='ANMF') delays.push(webp.readUIntLE(offset+20,3));
  offset+=8+size+size%2;
}
assert.equal(repeats,0);
assert.equal(delays.length,150);
assert(Math.abs(delays.reduce((a,b)=>a+b,0)-10000)<=1);
console.log('WebP has 150 frames with continuous looping.');
const mp4=await readFile(docs+'turbofan.mp4');
assert(mp4.indexOf('moov')>0&&mp4.indexOf('moov')<mp4.indexOf('mdat'));
for(const [file,count] of [['../assets/readme/turbofan.gif',125],[docs+'turbofan.mp4',300]]){
  const bytes=240*135;
  const pixels=execFileSync(process.env.FFMPEG||'ffmpeg',['-v','error','-xerror','-i',file,
    '-vf','scale=240:135','-pix_fmt','gray','-fps_mode','passthrough','-f','rawvideo','-'],
    {maxBuffer:bytes*count*2});
  assert.equal(pixels.length,bytes*count);
  // Compare the actual decoded wrap step to normal adjacent motion.
  const steps=Array.from({length:count},(_,n)=>{
    let diff=0;
    for(let i=0;i<bytes;i++) diff+=Math.abs(pixels[n*bytes+i]-pixels[((n+1)%count)*bytes+i]);
    return diff/bytes;
  });
  const seam=steps.at(-1), max=Math.max(...steps.slice(0,-1));
  assert(Math.min(...steps)>0 && seam<=max*1.1,'Unexpected freeze or seam');
  console.log(file,count,'decoded frames. Mean absolute gray change at wrap',seam.toFixed(3),
    'vs max adjacent',max.toFixed(3));
}

for(const md of ['../README.md','README.md']){
  const content=await text(md);
  for(const match of content.matchAll(/(?:\]\(|(?:href|src|srcset)=")([^\s"\)]+)/g)){
    const [path,id]=match[1].split('#');
    if(/^https?:/.test(path)) continue;
    const target=path?resolve(dirname(md),path):md;
    await access(target);
    if(id) {
      const headings=(await text(target)).match(/^#{1,6} .+$/gm);
      assert(headings.some(h=>h.replace(/^#+ /,'').toLowerCase().replace(/ /g,'-')===id),match[1]);
    }
  }
}

const {server,url}=await serve();
async function exercise(browser) {
  const page=await browser.newPage({viewport:{width:1366,height:768},reducedMotion:'reduce'});
  page.setDefaultTimeout(15000);
  const errors=[];
  page.on('pageerror',err=>errors.push(err.message));
  page.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text());});
  page.on('response',r=>{if(!r.ok()) errors.push(r.url()+' '+r.status());});
  await page.goto(url);
  await page.waitForSelector('#pins .probe');
  assert.equal(await page.locator('#play').getAttribute('aria-label'),'Resume animation');
  const atStart=await page.locator('#cycle').inputValue();
  await page.click('#play');
  await page.waitForFunction(value=>document.querySelector('#cycle').value!==value,atStart);
  await page.click('#play');
  const stop=await page.locator('#cycle').inputValue();
  await page.waitForTimeout(180);
  assert.equal(await page.locator('#cycle').inputValue(),stop);
  await page.click('#sensors');
  await page.waitForSelector('#pins .probe',{state:'hidden'});
  await page.click('#sensors');
  await page.waitForSelector('#pins .probe');
  const images=[];
  for(const view of ['solid','wire','transparent']){
    await page.click('[data-view='+view+']');
    const shot=await page.locator('#model').screenshot();
    assert(shot.length>18000);
    assert(!images.some(previous=>previous.equals(shot)));
    images.push(shot);
  }
  const pos=()=>page.locator('.probe').first().evaluate(el=>el.style.left);
  const center=await pos();
  await page.click('#plus');
  await page.waitForFunction(value=>document.querySelector('.probe').style.left!==value,center);
  await page.click('#minus');
  await page.click('#home');
  await page.locator('#model').press('ArrowRight');
  await page.waitForFunction(value=>document.querySelector('.probe').style.left!==value,center);
  await page.click('#home');
  const box=await page.locator('#stage').boundingBox();
  await page.mouse.move(box.x+320,box.y+220);
  await page.mouse.down();
  await page.mouse.move(box.x+450,box.y+230,{steps:4});
  await page.mouse.up();
  await page.waitForFunction(value=>document.querySelector('.probe').style.left!==value,center);
  const options=await page.locator('#part option').allTextContents();
  assert.equal(options.length,10);
  for (const label of [...options.slice(1),options[0]]) {
    await page.selectOption('#part',{label});
    assert((await page.textContent('#description')).length>30);
  }
  await page.locator('#cycle').press('End');
  assert.deepEqual(await page.locator('.channel b').allTextContents(),
    [h.s3,h.s4,h.stacking].map(series=>series.at(-1).toFixed(2)));
  for (const m of intervals){
    await page.click('[data-field='+m.metric+']');
    assert((await page.textContent('#interval')).includes(m.estimate.toFixed(3)));
    assert.deepEqual(await page.locator('#bars b').allTextContents(),metrics.map(row=>row[m.metric].toFixed(3)));
  }
  for(const index of [0,39,99]){
    await page.selectOption('#testUnit',{index});
    assert.deepEqual(await page.locator('#predictions td:nth-child(2)').allTextContents(),
      metrics.map(row=>endpoints[index][row.model].toFixed(2)));
  }
  assert(await page.isDisabled('#next'));
  await page.click('#prev');
  assert.equal(await page.inputValue('#testUnit'),'99');
  for(const width of [320,390,768,1024,1440]){
    await page.setViewportSize({width,height:800});
    await page.waitForTimeout(70);
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Overflow at '+width);
    assert(await page.locator('#stage').evaluate(el=>el.scrollWidth===el.clientWidth),'Stage overflow at '+width);
  }
  assert.deepEqual(errors,[]);
  console.log(browser.browserType().name(),browser.version(),'passed viewer and results interaction tests.');
}
try{
  const variants=process.argv.includes('--all')?['chrome','msedge','firefox','webkit']:[process.env.BROWSER||'chrome'];
  for(const name of variants) {
    const browser=['firefox','webkit'].includes(name)?await ({firefox,webkit})[name].launch():await launch(name);
    try {await exercise(browser);} finally {await browser.close();}
  }
  const browser=await launch();
  try{
    const page=await browser.newPage();
    await page.addInitScript(()=>{HTMLCanvasElement.prototype.getContext=()=>null;});
    await page.goto(url);
    await page.waitForSelector('.fallback img');
    await page.locator('#cycle').press('Home');
    assert.equal(await page.inputValue('#cycle'),'1');
    assert.equal(await page.locator('#predictions tr').count(),4);
    console.log('Fallback still, data and controls available without WebGL.');
  }finally{await browser.close();}
} finally {server.close();}

