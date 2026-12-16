import * as T from './vendor/three.js';
import {engineParts, spools} from './model.js';

const vertexShader = `
  varying vec2 coord;
  varying vec3 pos, norm;
  void main() {
    mat4 object = modelMatrix;
    #ifdef USE_INSTANCING
      object = modelMatrix * instanceMatrix;
    #endif
    coord = uv;
    pos = (object * vec4(position,1.)).xyz;
    norm = mat3(object) * normal;
    gl_Position = projectionMatrix * viewMatrix * vec4(pos,1.);
  }`;

// Screen-space filtered UV isolines follow the lathe and airfoil grid. The
// lighting imitates large cool strip lights reflected by machined surfaces.
const fragmentShader = `
  varying vec2 coord;
  varying vec3 pos, norm;
  uniform vec3 tint;
  uniform vec2 cells;
  uniform float weight, reveal, lineScale, periodic;
  uniform int mode, layer;
  float stripe(float x,float w) { return exp(-x*x/(w*w)); }
  float lines(vec2 q,float width) {
    vec2 d=max(fwidth(q),vec2(.0001));
    vec2 dist=abs(fract(q+.5)-.5)/d;
    vec2 a=(1.-smoothstep(vec2(0.),vec2(width),dist))*(1.-smoothstep(.19,.62,d));
    a*=step(vec2(.1),cells);
    return max(a.x,a.y);
  }
  void main() {
    vec3 n=normalize(norm);
    vec3 view=normalize(cameraPosition-pos);
    if(dot(n,view)<0.) n=-n;
    vec3 r=reflect(-view,n);
    float rad=max(.001,length(pos.yz));
    float face=pos.z/rad;
    float ny=pos.y/rad;
    float rim=pow(1.-abs(dot(n,view)),2.75);
    float lit=dot(n,normalize(vec3(-.55,.92,.35)))*.5+.5;
    float strip=stripe(r.y+.65*r.x-.68,.18);
    float glint=stripe(r.y+.65*r.x-.68,.039);
    float kicker=stripe(r.y-.3*r.x+.49,.105);
    float edgeLight=stripe(r.z-.25*r.y+.34,.23);
    float occlusion=.72+.28*smoothstep(-.8,1.2,pos.y);
    vec3 base=tint*(.13+.73*lit*lit+.25*strip)*occlusion;
    base+=vec3(.39,.67,.82)*(.15*strip+.51*glint+.13*kicker+.22*edgeLight)*weight;
    base+=vec3(.035,.31,.48)*rim*weight;
    base*=vec3(.83,.88,1.)*(.76+.24*smoothstep(.15,1.,rad));
    float lines1=lines(coord*cells,lineScale*(mode==1?1.22:.92));
    vec2 delta=min(coord,1.-coord)/max(fwidth(coord),vec2(.00001));
    if(periodic>0.) delta.y=1000.;
    float edge=1.-smoothstep(.0,lineScale*1.35,min(delta.x,delta.y));
    if(cells.x==0. && cells.y==0.) edge=0.;
    float wire=max(.64*lines1,edge);
    vec3 cyan=vec3(.14,.81,1.);
    vec3 bright=vec3(.68,.963,1.);
    vec3 color=base;
    float alpha=1.;
    if(mode!=0) {
      float density=(layer==6?.5:.8);
      color=mix(base, mix(cyan,bright,edge*.54+.24*rim), wire*density*weight);
      color+=rim*vec3(.02,.082,.11);
    }

    // Radial cutaway in engine coordinates, stationary as the spools turn.
    float nearSide=smoothstep(-.23,.3,face);
    float openSide=smoothstep(-.75,-.4,ny)*nearSide;
    float slice=abs(ny-.235);
    if(mode!=0 && (layer==5 || layer==6 || layer==8 || layer==9 || layer==11)) {
      float limit=(layer==8?.135:.41)*smoothstep(.14,.90,reveal);
      if(layer==9) limit+=.18;
      if(face>0. && slice<limit && pos.x> -2.72) discard;
      if(face>0. && pos.x> -2.72)
        color=mix(color,cyan,.52*stripe(slice-limit,.009)*smoothstep(.0,.08,limit));
    }
    if(mode!=0 && layer==7 && pos.x<0. && face>.18 && ny>-.53) discard;
    if(mode!=0 && (layer==1 || layer==2 || layer==3 || layer==4 || layer==10)){
      float expose=reveal;
      float contour=pow(rim,.65);
      float framing=max(wire,contour);
      float shellStrength=.11+.59*framing;
      if(layer==1) {
        float a=smoothstep(-3.85,-2.36,pos.x);
        float mask=nearSide*mix(.73,1.,openSide);
        alpha=shellStrength*mix(.96,.24,mask*expose)*mix(1.,.7,a);
        alpha*=mix(.91,.53,a*openSide);
      } else if(layer==2 || layer==4) {
        alpha=shellStrength*mix(.59,.045,openSide*expose);
        if(layer==4) alpha*=.76;
      } else if(layer==3) {
        alpha=mix(.86,.29,nearSide*expose);
      } else {
        alpha=mix(.94,.31,openSide*expose);
      }
      color=mix(base,cyan,framing*.82);
      color+=bright*edge*.33;
    }
    if(mode==1){
      if(layer==1||layer==2||layer==3||layer==4||layer==10)
        alpha*=.12+.87*max(wire,rim*.62);
      color=mix(vec3(.011,.051,.097),cyan,max(wire,rim*.6)*min(1.,weight));
    }
    gl_FragColor=vec4(color,alpha);
  }`;

const palette={
  steel:[.43,.59,.78,.96], bright:[.66,.84,.96,1.14], fan:[.16,.41,.69,1.24],
  deep:[.085,.22,.35,.51], dark:[.075,.18,.31,.53], alloy:[.58,.74,.87,1.05],
  ice:[.21,1.0,1.28,1.34], glass:[.053,.22,.38,.89]
};
const layers=['body','skin','cover','inlet','shroud','drum','core','guide',
  'sleeve','liner','nozzle','injector'];

export class Engine {
  constructor(canvas) {
    this.renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:'high-performance'});
    this.camera=new T.PerspectiveCamera(20,16/9,.15,100);
    this.scene=new T.Scene();
    this.groups={};
    this.meshes=[];
    this.reveal={value:.9};
    this.mode={value:2};
    this.lineScale={value:1};
    for(const name of Object.keys(spools)){
      const g=new T.Group();
      this.groups[name]=g;
      this.scene.add(g);
    }
    for (const p of engineParts(T)) {
      const [x,y,z,weight]=palette[p.finish];
      const layer=layers.indexOf(p.layer);
      const mat=new T.ShaderMaterial({
        uniforms:{
          tint:{value:[x,y,z]}, weight:{value:weight},cells:{value:p.grid},
          layer:{value:layer}, mode:this.mode, reveal:this.reveal,
          lineScale:this.lineScale,periodic:{value:p.geo.userData.periodic?1:0}
        },
        vertexShader,fragmentShader, side:T.DoubleSide,forceSinglePass:true
      });
      const mesh=new T.InstancedMesh(p.geo,mat,p.instances.length);
      p.instances.forEach((m,i)=>mesh.setMatrixAt(i,m));
      mesh.name=p.name;
      mesh.userData={layer,section:p.section};
      this.groups[p.motion].add(mesh);
      this.meshes.push(mesh);
    }
    this.style('transparent');
  }
  style(mode,section='') {
    this.mode.value=['solid','wire','transparent'].indexOf(mode);
    for(const mesh of this.meshes) {
      const {layer,section:part}=mesh.userData;
      const shell=[1,2,3,4,10].includes(layer);
      const glass=shell&&mode!=='solid';
      mesh.material.transparent=glass;
      mesh.material.depthWrite=!glass;
      mesh.renderOrder=shell?2:1;
      // The core fairing and two shrouds span multiple assemblies.
      // Hide them when isolating a single compressor or turbine.
      mesh.visible=!section||(section===part && !(layer===2||layer===4||
        (part==='Fan' && layer===7)));
    }
  }
  resize(w,h){
    this.renderer.setSize(w,h,false);
    this.camera.aspect=w/h;
    this.camera.updateProjectionMatrix();
    this.lineScale.value=Math.max(.85,h/1020);
  }
  orbit(t) {
    const a=2*Math.PI*t;
    const yaw=.71+.164*Math.cos(a+.25);
    const pitch=.206+.049*Math.sin(a+.04);
    const dist=20.12+.78*Math.cos(a+.4)+.27*Math.sin(a);
    this.camera.position.set(-dist*Math.sin(yaw)*Math.cos(pitch),
      dist*Math.sin(pitch),dist*Math.cos(yaw)*Math.cos(pitch));
    this.camera.lookAt(0,0,0);
    this.camera.rotateZ(-.044);
    this.camera.setViewOffset(this.camera.aspect*1080,1080,30,73,this.camera.aspect*1080,1080);
  }
  project(xyz) {
    const v=new T.Vector3(...xyz).project(this.camera);
    return [(v.x+1)*.5,(1-v.y)*.5,v.z];
  }
  draw(t,exposure=.74) {
    for (const [name,rate] of Object.entries(spools)){
      this.groups[name].rotation.x=t*rate*2*Math.PI;
    }
    this.reveal.value=exposure;
    this.renderer.render(this.scene,this.camera);
  }
}
export {T};

