import {sensors} from './model.js';

const $=s=>document.querySelector(s);
const names={linear:'Linear regression', m2_rf:'Random forest', m3_stacking:'Stacking', lstm:'LSTM'};
const padded=n=>String(n).padStart(3,'0');
const signed=(n,d=3)=>(n>0?'+':'')+n.toFixed(d);
function segmented(id,field,action){
  const buttons=[...$(id).querySelectorAll('button')];
  for(const button of buttons) button.onclick=()=>{
    for(const item of buttons) item.setAttribute('aria-pressed',String(item===button));
    action(button.dataset[field]);
  };
}

function results({metrics,endpoints,intervals}) {
  function compare(field){
    const values=metrics.map(m=>m[field]), max=Math.max(...values);
    $('#bars').replaceChildren(...metrics.map(m=>{
      const row=document.createElement('div');
      row.className='row'+(m[field]===Math.min(...values)?' best':'');
      row.innerHTML='<span>'+names[m.model]+'</span><div class="track"><i style="width:'+
        (m[field]/max*100)+'%"></i></div><b>'+m[field].toFixed(3)+'</b>';
      return row;
    }));
    const cycles=field!=='nasa_score';
    $('#unit').textContent=cycles?'Errors in cycles.':'Summed asymmetric penalty over 100 engines.';
    const pair=intervals.find(p=>p.reference==='m3_stacking' && p.metric===field);
    $('#interval').textContent='LSTM minus stacking was '+signed(pair.estimate)+(cycles?' cycles':'')+
      '. The paired 95% bootstrap interval was ['+pair.ci_low.toFixed(3)+', '+pair.ci_high.toFixed(3)+
      '], conditional on the fitted models.';
  }
  compare('rmse_true');
  segmented('#metric','field',compare);
  const selector=$('#testUnit');
  for(const r of endpoints) selector.add(new Option(padded(r.unit_id),r.unit_id));
  function display(index){
    selector.selectedIndex=index;
    $('#prev').disabled=index===0;
    $('#next').disabled=index===endpoints.length-1;
    const r=endpoints[index];
    $('#endpoint').innerHTML='<span>Cycle '+r.cycle+'</span><span>True RUL '+r.RUL+' cycles</span>';
    $('#predictions').replaceChildren(...metrics.map(({model})=>{
      const row=document.createElement('tr');
      for(const value of [names[model],r[model].toFixed(2),signed(r[model]-r.RUL,2)]){
        row.insertCell().textContent=value;
      }
      return row;
    }));
  }
  selector.onchange=()=>display(selector.selectedIndex);
  $('#prev').onclick=()=>display(selector.selectedIndex-1);
  $('#next').onclick=()=>display(selector.selectedIndex+1);
  display(endpoints.findIndex(e=>e.unit_id===40));
}

function plots(h) {
  const count=h.rul.length, slider=$('#cycle');
  slider.max=count;
  const channels=[
    [h.s3,'S03 · T30','var(--teal)'],
    [h.s4,'S04 · T50','var(--blue)'],
    [h.stacking,'Stacking RUL · cycles','#f5fbff']
  ];
  const tracks=channels.map(([values,title,color],n)=>{
    const low=n===2?0:Math.min(...values), high=Math.max(...values);
    const path=values.map((y,i)=>(300*i/(count-1)).toFixed(2)+','+(58-56*(y-low)/(high-low)).toFixed(2)).join(' ');
    const div=document.createElement('div');
    div.className='channel';
    div.style.setProperty('--color',color);
    div.innerHTML='<div class="split"><span>'+title+'</span><b></b></div>'+
      '<svg aria-hidden="true" viewBox="0 0 300 60" preserveAspectRatio="none">'+
      '<polyline points="'+path+'" stroke="'+color+'" stroke-width="1.6" stroke-linejoin="round" fill="none" vector-effect="non-scaling-stroke"/>'+
      '<path d="M0 0 V60" stroke="white" opacity=".8" vector-effect="non-scaling-stroke"/>'+
      '<circle r="3.6" fill="'+color+'" stroke="#061426" stroke-width="1.2"/></svg>';
    $('#channels').append(div);
    const b=div.querySelector('b'),line=div.querySelector('path'),dot=div.querySelector('circle');
    return (i,x)=>{
      b.textContent=values[i].toFixed(2);
      line.setAttribute('transform','translate('+x+' 0)');
      dot.setAttribute('cx',x);
      dot.setAttribute('cy',58-56*(values[i]-low)/(high-low));
    };
  });
  let current=-1;
  return i=>{
    if(current===i) return;
    current=i;
    $('#cycleN').value=padded(i+1)+' / '+count;
    slider.value=i+1;
    for(const draw of tracks) draw(i,300*i/(count-1));
  };
}

// Centers and orbit distances apply to this schematic, in drawing units.
const views={
  '':[0,21.5,'Schematic cutaway. Select an assembly to inspect it or move the cycle slider to pause the replay.'],
  'Fan':[-3.63,16.3,'The fan drives air through the bypass duct and into the compressor. It shares the low-pressure shaft.'],
  'Nacelle':[-2.2,20.7,'The outer nacelle surrounds the fan and bypass stream.'],
  'LP compressor':[-2.23,9,'The low-pressure compressor feeds the high-pressure stages.'],
  'HP compressor':[-.5,9,'Successive high-pressure stages compress the core flow. S03 marks the approximate T30 station.'],
  'Combustor':[1.18,7.4,'The annular combustion chamber adds heat to the air leaving the compressor.'],
  'HP turbine':[2,7,'The high-pressure turbine extracts power for the high-pressure compressor.'],
  'LP turbine':[3,8.4,'The low-pressure turbine drives the fan and booster. S04 marks the approximate T50 station.'],
  'Shafts':[.42,15.5,'Concentric shafts connect each turbine to its compressor. The low-pressure shaft runs through the high-pressure spool.'],
  'Exhaust':[4.59,8.5,'The inner cone and surrounding nozzle guide the core exhaust.']
};
async function viewer(data) {
  const chart=plots(data.history), count=data.history.rul.length;
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
  let playing=!reduced, visible=true, manual=false, dirty=true, time=.12;
  let part='', style='transparent', points=true;
  const canvas=$('#model'), stage=$('#stage');
  chart(Math.floor(time*count));
  $('#description').textContent=views[''][2];
  function play(run){
    playing=run;
    const button=$('#play');
    button.title=run?'Pause animation':'Resume animation';
    button.setAttribute('aria-label',button.title);
    $('#icon').setAttribute('d',run?'M4 3h4v14H4zM12 3h4v14h-4z':'M5 2L18 10 5 18Z');
    dirty=true;
  }
  play(playing);
  $('#play').onclick=()=>play(!playing);
  $('#cycle').oninput=e=>{
    play(false);
    const i=+e.target.value-1;
    time=(i+.5)/count;
    chart(i);
  };

  function fallback() {
    play(false);
    for(const elem of document.querySelectorAll('#model,.toolbar,.tools,#pins')) elem.hidden=true;
    $('.fallback').hidden=false;
    $('#description').textContent='The sensor positions are schematic. Move the slider to inspect recorded training cycles.';
  }
  if(!canvas.getContext('webgl2',{alpha:true,antialias:true,powerPreference:'high-performance'})){
    fallback();
    return;
  }
  const {Engine,T}=await import('./renderer.js');
  const engine=new Engine(canvas), camera=engine.camera;
  const controls=new T.OrbitControls(camera,canvas);
  controls.enablePan=false;
  controls.minDistance=2;
  controls.maxDistance=62;
  controls.zoomSpeed=.84;
  controls.addEventListener('start',()=>{manual=true;});
  controls.addEventListener('change',()=>{dirty=true;});
  function position(){
    const [center,dist]=views[part];
    const a=2*Math.PI*time;
    const yaw=part ? .6 : .71+.14*Math.cos(a+.25);
    const pitch=.2+.045*Math.sin(a);
    const radius=dist*Math.max(1,1.53/camera.aspect);
    controls.target.set(center,0,0);
    camera.position.set(center-radius*Math.sin(yaw)*Math.cos(pitch),
      radius*Math.sin(pitch),radius*Math.cos(yaw)*Math.cos(pitch));
    controls.update();
  }
  function resize(){
    const w=stage.clientWidth, h=stage.clientHeight;
    if(!w||!h) return;
    const ratio=Math.min(devicePixelRatio,1.85,2100/w);
    engine.resize(Math.round(w*ratio),Math.round(h*ratio));
    // Reserve room for the toolbars above and below the engine.
    camera.setViewOffset(w,h,part?0:-w*.04,part?0:h*.085,w,h);
    if(!manual) position();
    dirty=true;
  }
  new ResizeObserver(resize).observe(stage);
  resize();
  const pins=sensors.map((s,i)=>{
    const mark=document.createElement('div');
    mark.className='probe';
    mark.style.color=i?'var(--blue)':'var(--teal)';
    mark.innerHTML='<span>'+s.id+'</span>';
    $('#pins').append(mark);
    return mark;
  });
  function markStations(){
    pins.forEach((pin,i)=>{
      const [x,y,z]=engine.project(sensors[i].at);
      pin.hidden=!points||z>1||z< -1||x<.02||x>.98||y<.09||y>.91||
        (part!==''&&part!==(i?'LP turbine':'HP compressor'));
      pin.style.left=x*100+'%';
      pin.style.top=y*100+'%';
      pin.style.setProperty('--pulse',.56+.42*Math.sin(time*8*Math.PI-i*1.1));
    });
  }
  $('#sensors').onclick=()=>{
    points=!points;
    $('#sensors').setAttribute('aria-pressed',String(points));
    dirty=true;
  };
  function reset(){
    manual=false;
    resize();
    dirty=true;
  }
  $('#home').onclick=reset;
  $('#part').onchange=e=>{
    part=e.target.value;
    $('#description').textContent=views[part][2];
    engine.style(style,part);
    reset();
  };
  segmented('#views','view',value=>{
    style=value;
    engine.style(style,part);
    dirty=true;
  });
  function adjust(scale,phi=0,theta=0) {
    manual=true;
    const v=camera.position.clone().sub(controls.target);
    v.multiplyScalar(scale);
    v.applyAxisAngle(new T.Vector3(0,1,0),theta);
    v.applyAxisAngle(new T.Vector3(1,0,0).applyQuaternion(camera.quaternion),phi);
    camera.position.copy(controls.target).add(v);
    controls.update();
  }
  $('#plus').onclick=()=>adjust(.82);
  $('#minus').onclick=()=>adjust(1/.82);
  canvas.onkeydown=e=>{
    const moves={ArrowLeft:[1,0,-.12],ArrowRight:[1,0,.12],ArrowUp:[1,-.12],
      ArrowDown:[1,.12],'+':[.82],'=':[.82],'-':[1/.82]};
    if(Object.hasOwn(moves,e.key)){
      e.preventDefault();
      adjust(...moves[e.key]);
    }
  };
  new IntersectionObserver(([entry])=>{visible=entry.isIntersecting;}).observe(stage);
  let previous=0;
  function tick(now){
    const elapsed=Math.min(100,now-previous);
    previous=now;
    if(visible && (dirty||playing)) {
      if(playing) time=(time+elapsed/10000)%1;
      if(!manual) position();
      engine.draw(time,part ? .12 : .61-.37*Math.cos(time*2*Math.PI+.95));
      markStations();
      chart(Math.floor(time*count));
      dirty=false;
    }
    requestAnimationFrame(tick);
  }
  canvas.addEventListener('webglcontextlost',()=>{visible=false;fallback();});
  requestAnimationFrame(tick);
}

try {
  const response=await fetch('./data.json');
  if(!response.ok) throw Error('Could not load data.json');
  const data=await response.json();
  results(data);
  await viewer(data);
  $('#status').hidden=true;
} catch(error) {
  console.error(error);
  $('#status').textContent='The viewer could not load. Serve the docs directory over HTTP or open the film below.';
}

