import {Engine} from './renderer.js';
import {sensors} from './model.js';
const ink='#eef8ff',muted='#91b3cd',teal='#62f5eb',blue='#6fc5ff';
const {sin,PI}=Math;
function style(c) {
  function line(points,color,width=1) {
    c.beginPath();
    points.forEach(([x,y],i)=>i ? c.lineTo(x,y) : c.moveTo(x,y));
    c.lineWidth=width;c.strokeStyle=color;c.stroke();
  }
  function label(msg,x,y,size,color=ink,mono=false,align='left',spacing=0) {
    c.textAlign=align;
    c.font=mono?'normal '+size+'px Consolas, monospace':
      '600 '+size+'px "Segoe UI", Arial, sans-serif';
    c.fillStyle=color;
    c.letterSpacing=spacing+'px';
    c.fillText(msg,x,y);
  }
  function dot(x,y,r,color,stroke=false,width=1) {
    c.beginPath();c.arc(x,y,r,0,PI*2);
    if(stroke){c.lineWidth=width;c.strokeStyle=color;c.stroke();}
    else {c.fillStyle=color;c.fill();}
  }
  return {line,label,dot};
}

function backdrop(c) {
  const {line}=style(c);
  const bg=c.createRadialGradient(826,480,110,870,499,1170);
  bg.addColorStop(0,'#0c2943');bg.addColorStop(.64,'#051324');bg.addColorStop(1,'#020a16');
  c.fillStyle=bg;c.fillRect(0,0,1920,1080);
  for(let x=0;x<1920;x+=60) line([[x,0],[x,1080]],'#527d9d13');
  for(let y=0;y<1080;y+=60) line([[0,y],[1920,y]],'#527d9d13');
  for(let y=120;y<1080;y+=120) for(let x=120;x<1920;x+=120) {
    line([[x-4,y],[x+4,y]],'#76a8c233');
    line([[x,y-4],[x,y+4]],'#76a8c233');
  }
  for(let y=150;y<943;y+=18) for (const x of [38,1882]) {
    const w=(y-150)%90===0?12:5;
    line([[x,y],[x+(x<960?w:-w),y]],'#79bfee4a',1.25);
  }
}

function annotations(c,t,project) {
  const {line,label,dot}=style(c);
  const a=2*PI*t;
  for(let i=0;i<3;i++) {
    line([[72+i*13,82],[89+i*13,46]],[teal,blue,'#477db3'][i],7);
  }
  label('Turbofan Engine Prognostics',137,80,46,ink,false,'left',-1.3);
  label('SCHEMATIC   /   C-MAPSS',1702,74,24,muted,true,'right',2.2);
  line([[1727,53],[1727,75]],'#69859c',1.4);
  label('FD001',1845,74,25,teal,true,'right',2.4);

  function probe(i,left,y,color,caption) {
    const [x0,y0]=project(sensors[i].at);
    const pulse=.5+.5*sin(a*4-i*1.1);
    const bend=i ? left+34 : left+224;
    c.save();
    c.shadowColor='#010b19';c.shadowBlur=6;
    line([[x0,y0],[bend,y],[left+(i?252:0),y]],color+'dc',2);
    label(sensors[i].id,left,y-14,24,color,true,'left',.8);
    label(caption,left+62,y-14,24);
    c.restore();
    const glow=c.createRadialGradient(x0,y0,2,x0,y0,47);
    glow.addColorStop(0,color+'cd');glow.addColorStop(1,color+'00');
    dot(x0,y0,47,glow);
    dot(x0,y0,14+10*pulse,color+'99',true,1.8);
    dot(x0,y0,11,'#021c36');
    dot(x0,y0,10,color,true,2.2);
    dot(x0,y0,4.6,ink);
  }
  probe(0,946,146,teal,'HP compressor');
  probe(1,1510,146,blue,'LP turbine');
  function callout(xyz,text,left,y,end) {
    const [x0,y0]=project(xyz);
    c.save();c.shadowColor='#020c1f';c.shadowBlur=6;
    line([[x0,y0],[left,y],[end,y]],'#acd2e4c9',1.7);
    dot(x0,y0,5,'#c7e9f8');
    label(text,end+14,y+7,23,'#c6daed');
    c.restore();
  }
  callout([1.2,-.63,.65],'Combustor',1287,594,1380);
  callout([-1.81,-1.49,1.08],'Bypass duct',864,873,932);
  label('ESILV',76,1028,21,ink,true,'left',2);
  label('AEROSPACE & DEFENSE',189,1028,21,muted,true,'left',1.8);
  line([[166,1010],[166,1030]],'#507690',1.6);
  label('ASD1   /   2026–2027',760,1028,21,muted,true,'left',1.5);
}

// Each line uses one complete development trajectory. Keep the trace visible
// at the wrap and fade the moving read head through the boundary.
function traces(c,t,h) {
  const {line,label,dot}=style(c);
  const phase=(t+.31)%1;
  const fade=Math.min(1,phase*18,(1-phase)*18);
  line([[1110,705],[1844,705]],'#6f9dbb72',1.6);
  label('TRAINING UNIT 001',1110,751,22,ink,true,'left',1);
  label('CYCLES  1 – '+h.rul.length,1844,751,22,muted,true,'right',1);
  function chart(values,x,y,w,height,color,range=null) {
    const lo=range?0:Math.min(...values), hi=range||Math.max(...values);
    const coords=values.map((v,i)=>[x+w*i/(values.length-1),y+height*(1-(v-lo)/(hi-lo))]);
    for(let i=0;i<=4;i++) {
      const xx=x+w*i/4;
      line([[xx,y],[xx,y+height]],'#628fb041',1.3);
    }
    for(let i=0;i<=(range?4:1);i++){
      const yy=y+height*i/(range?4:1);
      line([[x,yy],[x+w,yy]],'#628fb041',1.3);
    }
    const index=phase*(coords.length-1), j=Math.floor(index);
    const py=coords[j][1]+(coords[j+1][1]-coords[j][1])*(index-j);
    const px=x+w*phase;
    c.save();
    c.lineJoin='round';
    c.globalAlpha=1-.69*fade;
    line(coords,color,range?3.5:2.4);
    c.globalAlpha=fade;
    line(coords.slice(0,j+1).concat([[px,py]]),color,range?3.5:2.4);
    line([[px,y],[px,y+height]],color+'b0',1.6);
    c.shadowColor=color;c.shadowBlur=12;
    dot(px,py,6,color);dot(px,py,3.8,ink);
    c.restore();
  }
  label('S03   T30',1110,813,21,teal,true,'left',1.1);
  chart(h.s3,1110,831,318,64,teal);
  label('S04   T50',1110,941,21,blue,true,'left',1.1);
  chart(h.s4,1110,959,318,64,blue);
  label('RUL   /   STACKING OOF',1513,813,21,ink,true,'left',.85);
  chart(h.stacking,1513,831,331,192,ink,140);
  label('140',1496,844,19,muted,true,'right');
  label('0',1496,1024,19,muted,true,'right');
}
export async function init(){
  const gl=document.createElement('canvas'), screen=document.createElement('canvas');
  const halo=document.createElement('canvas');
  halo.width=480;halo.height=270;
  const light=halo.getContext('2d');
  const engine=new Engine(gl);
  const c=screen.getContext('2d',{alpha:false});
  const data=await fetch('./data.json').then(r=>r.json());
  return (t,w=1920,debug=false,format='image/png')=>{
    const h=w*9/16;
    if(screen.width!==w) {
      screen.width=w; screen.height=h;
      engine.resize(w,h);
    }
    const a=2*Math.PI*t;
    const reveal=.61-.37*Math.cos(a+.95);
    engine.orbit(t);
    engine.draw(t,reveal);
    c.setTransform(w/1920,0,0,w/1920,0,0);
    backdrop(c);
    light.clearRect(0,0,480,270);
    light.drawImage(gl,0,0,480,270);
    c.save();c.globalAlpha=.46;c.filter='blur('+Math.round(34*w/1920)+'px)';
    c.drawImage(halo,0,0,1920,1080);
    c.restore();
    c.drawImage(gl,0,0,1920,1080);
    const project=p=>engine.project(p).slice(0,2).map((n,i)=>Math.round(n*[1920,1080][i]));
    annotations(c,t,project);
    traces(c,t,data.history);
    if(debug) console.log(t,...[[-4.48,0,0],[-4.22,2.2,0],[-2,2.3,0],[-1.95,1.02,0],
      ...sensors.map(s=>s.at),[1.21,.56,.58],[2.7,-.7,.45],[5.49,0,0]].map(p=>project(p).join(',')));
    return screen.toDataURL(format,.985).split(',')[1];
  };
}

