import {build} from 'esbuild';
import {copyFile, mkdir, readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';
import * as T from 'three';
import {GLTFExporter} from 'three/addons/exporters/GLTFExporter.js';
import {engineParts, spools} from '../docs/model.js';

process.chdir(fileURLToPath(new URL('.', import.meta.url)));
const docs = '../docs/';
await mkdir(docs+'vendor', {recursive:true});
// Bundle only the public surface the viewer needs. Pages has no CDN dependency.
await build({
  stdin: {resolveDir:process.cwd(), contents:
    "export {BufferGeometry, Float32BufferAttribute, Vector3, Matrix4, CatmullRomCurve3, TubeGeometry, CylinderGeometry, WebGLRenderer, Scene, PerspectiveCamera, InstancedMesh, Mesh, DoubleSide, ShaderMaterial, Group} from 'three';"+
    "export {OrbitControls} from 'three/addons/controls/OrbitControls.js'"},
  outfile:docs+'vendor/three.js', format:'esm', bundle:true, minify:true,
  banner:{js:'/*! Three.js r180 including OrbitControls | MIT | see THREE-LICENSE.txt */'}
});
await copyFile('node_modules/three/LICENSE',docs+'vendor/THREE-LICENSE.txt');

// This export only reads the existing experiment. No Python or model imports.
const lines = async path => (await readFile('../'+path,'utf8')).trim().split(/\r?\n/);
async function csv(path) {
  const [header,...rows] = await lines('report/results/m4_'+path+'.csv');
  const keys = header.split(',');
  return rows.map(line=> {
    assert(!line.includes('"'), 'Expected plain numeric CSV with unquoted names');
    const parts = line.split(',');
    assert.equal(parts.length,keys.length);
    return Object.fromEntries(keys.map((k,i)=>[k,parts[i] && isFinite(parts[i]) ? +parts[i] : parts[i]]));
  });
}
const metrics = await csv('official_test/metrics');
const endpoints = await csv('official_test/predictions');
const intervals = (await csv('official_test/bootstrap_95ci')).filter(row=>
  row.reference==='m3_stacking' && row.model==='lstm' &&
  ['rmse_true','mae_true','nasa_score'].includes(row.metric));
assert.equal(metrics.length,4);
assert.equal(endpoints.length,100);
assert.equal(new Set(endpoints.map(p=>p.unit_id)).size,100);
assert.equal(intervals.length,3);
assert.equal(new Set(intervals.map(r=>r.metric)).size,3);
const unit=1;
const raw = (await lines('data/raw/CMAPSSData/train_FD001.txt'))
  .map(line=>line.split(/\s+/).map(Number)).filter(r=>r[0]===unit);
const oof=(await csv('development/predictions')).filter(r=>r.unit_id===unit);
assert.equal(oof.length,raw.length);
const history = {unit, fold:oof[0].outer_fold, s3:[], s4:[], stacking:[], rul:[]};
oof.forEach((p,i)=>{
  assert.equal(raw[i][1],p.cycle);
  assert.equal(p.cycle,i+1);
  assert.equal(p.outer_fold,history.fold);
  assert.equal(p.RUL,oof.length-i-1);
  history.s3.push(raw[i][7]);
  history.s4.push(raw[i][8]);
  history.stacking.push(p.m3_stacking);
  history.rul.push(p.RUL);
});
await writeFile(docs+'data.json',JSON.stringify({metrics,intervals,endpoints,history})+'\n');

// Exchange file for DCC editors. Linked meshes preserve blade instances.
// Materials are portable PBR approximations of the custom WebGL drawing.
const finishes = {steel:0x769db8, bright:0xb8deef, fan:0x578ba8, deep:0x285171,
  dark:0x1e3d5c, alloy:0x8db0cb, ice:0x52edff, glass:0x4aaed0};
const scene = new T.Scene();
const groups = {};
const animations = [];
for(const [name,rate] of Object.entries(spools)){
  const group = new T.Group();
  scene.add(group);
  group.name = 'spool_'+name;
  groups[name]=group;
  if (!rate) continue;
  const times = Array.from({length:17},(_,i)=>10*i/16);
  animations.push(new T.QuaternionKeyframeTrack(group.name+'.quaternion',times,
    times.flatMap(t=>new T.Quaternion().setFromAxisAngle(new T.Vector3(1,0,0),
      rate*2*Math.PI*t/10).toArray())));
}
const materials = new Map(), sections = new Map();
const parts=engineParts(T);
for(const {geo,name,section,motion,finish,layer,instances} of parts) {
  const id = section+'_'+motion;
  if (!sections.has(id)) {
    const obj = new T.Group();
    obj.name=id;
    groups[motion].add(obj);
    sections.set(id,obj);
  }
  const opacity = ['skin','cover','shroud'].includes(layer) ? .18 : 1;
  const key = finish+opacity;
  if (!materials.has(key)) materials.set(key,new T.MeshStandardMaterial({
    name:key, color:finishes[finish], metalness:.53, roughness:.33, side:T.DoubleSide,
    transparent:opacity<1,opacity
  }));
  for (const [i,m] of instances.entries()) {
    const mesh = new T.Mesh(geo,materials.get(key));
    mesh.name=name+' '+(i+1);
    mesh.applyMatrix4(m);
    sections.get(id).add(mesh);
  }
}
globalThis.FileReader = class {
  async readAsArrayBuffer(blob) {
    this.result = await blob.arrayBuffer();
    this.onloadend();
  }
};
const binary = await new GLTFExporter().parseAsync(scene,{
  binary:true,trs:true,animations:[new T.AnimationClip('Spools',10,animations)]
});
await writeFile(docs+'turbofan.glb',Buffer.from(binary));
console.log(parts.length,'meshes,', parts.reduce((s,p)=>s+p.instances.length*p.geo.index.count/3,0),
  'triangles,',binary.byteLength,'bytes GLB,',history.s3.length,'recorded cycles');

