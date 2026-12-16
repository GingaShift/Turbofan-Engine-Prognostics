import {mkdir, writeFile, stat} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {capture} from './capture.mjs';

process.chdir(fileURLToPath(new URL('.',import.meta.url)));
const ffmpeg=process.env.FFMPEG || 'ffmpeg';
const gifsicle=process.env.GIFSICLE || 'gifsicle';
const seconds=10, rate=30, frames=seconds*rate;
const work='.render';
const still='../docs/turbofan.png';
const movie='../docs/turbofan.mp4';
const gif='../assets/readme/turbofan.gif';
const webp='../assets/readme/turbofan.webp';
const source=['-framerate',rate,'-i',work+'/%04d.jpg'];
const ff=(...args)=>execFileSync(ffmpeg,['-hide_banner','-loglevel','error','-y',...args],{stdio:'inherit'});
const option=key=>process.argv.includes(key);
function encodeWebp(){
  ff('-i',movie,'-vf','fps=15,scale=960:540:flags=lanczos:in_color_matrix=bt709:out_color_matrix=bt601',
    '-an','-c:v','libwebp_anim','-loop',0,'-compression_level',5,'-quality',62,webp);
}
await mkdir(work,{recursive:true});
execFileSync(ffmpeg,['-version']);
if(option('--webp')){
  encodeWebp();
  console.log(webp,(await stat(webp)).size,'bytes');
  process.exit(0);
}
if(!option('--still')) execFileSync(gifsicle,['--version']);
if(!option('--encode')) {
  await capture(async page=>{
    async function save(file,t,type='image/png',width=3840){
      const pixels=await page.evaluate(([t,type,w])=>window.frame(t,w,false,type),[t,type,width]);
      const buf=Buffer.from(pixels,'base64');
      if(buf.length<10000) throw Error('Empty frame '+file);
      await writeFile(file,buf);
    }
    await save(work+'/still.png',.115);
    ff('-i',work+'/still.png','-pred','mixed','-compression_level',9,still);
    // Compare the physical boundary, without inserting a repeated endpoint.
    for(const t of [0,1]) await save(work+'/edge'+t+'.png',t,'image/png',1280);
    if(option('--still')) return;
    // Sample the GIF at exactly 8 centiseconds per frame, independently of
    // the 30 Hz film. Downsample a clean 2x render once for the small grid.
    for(let i=0;i<125;i++) {
      await save(work+'/g'+String(i).padStart(3,'0')+'.png',i/125,'image/png',1536);
    }
    if(option('--gif')) return;
    for(let i=0;i<frames;i++) {
      await save(work+'/'+String(i).padStart(4,'0')+'.jpg',i/frames,'image/jpeg');
      if((i+1)%30===0) console.log(i+1,'/',frames);
    }
  });
}
if(!option('--still')){
  // Two passes bound memory while keeping a single stable palette.
  const scale='scale=768:432:flags=bicubic';
  const small=['-framerate','25/2','-i',work+'/g%03d.png'];
  const palette=work+'/palette.png';
  ff(...small,'-vf',scale+',palettegen=max_colors=56:stats_mode=full','-frames:v',1,palette);
  ff(...small,'-i',palette,'-lavfi','[0:v]'+scale+'[v];[v][1:v]paletteuse=dither=none:diff_mode=rectangle',
    '-loop','0',work+'/base.gif');
  execFileSync(gifsicle,['-O2','--lossy=40','-o',gif,work+'/base.gif']);
  if(!option('--gif')){
    ff(...source,'-frames:v',frames,'-vf',
      'scale=2560:1440:flags=lanczos:in_range=pc:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,'+
      'format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
      '-colorspace','bt709','-color_range','tv','-color_primaries','bt709','-color_trc','bt709',
      '-c:v','libx264','-preset','medium','-crf','18','-movflags','+faststart',movie);
    encodeWebp();
  }
}
for (const f of (option('--still')?[still]:option('--gif')?[still,gif]:[still,movie,gif,webp])){
  console.log(f,(await stat(f)).size,'bytes');
}

