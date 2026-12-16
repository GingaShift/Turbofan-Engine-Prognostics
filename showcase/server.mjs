import {createServer} from 'node:http';
import {createReadStream} from 'node:fs';
import {stat} from 'node:fs/promises';
import {extname,resolve,sep} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';

const root=fileURLToPath(new URL('../docs/',import.meta.url));
const types={'.html':'text/html','.js':'text/javascript','.css':'text/css',
  '.json':'application/json','.png':'image/png','.mp4':'video/mp4',
  '.glb':'model/gltf-binary','.txt':'text/plain','.svg':'image/svg+xml'};
export async function serve(port=0, capture=false) {
  const server=createServer(async (req,res)=>{
    const path=new URL(req.url,'http://localhost').pathname;
    if(path==='/favicon.ico') return res.writeHead(204).end();
    if(capture&&path==='/capture') return res.writeHead(200,{'Content-Type':'text/html'})
      .end('<!doctype html><meta charset="utf-8"><title>Frame capture</title>');
    const file=resolve(root,'.'+decodeURIComponent(path==='/'?'/index.html':path));
    const film=capture && path==='/film.js';
    const target=film ? fileURLToPath(new URL('film.js',import.meta.url)) : file;
    if(!file.startsWith(root)||file.includes(sep+'.')||
       !(await stat(target).catch(()=>null))?.isFile()) return res.writeHead(404).end();
    res.writeHead(200,{'Content-Type':types[extname(target)]||'application/octet-stream',
      'Cache-Control':'no-store'});
    createReadStream(target).pipe(res);
  });
  await new Promise((ok,fail)=>server.once('error',fail).listen(port,'127.0.0.1',ok));
  return {server,url:'http://127.0.0.1:'+server.address().port};
}
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const {url}=await serve(Number(process.env.PORT)||8080);
  console.log('Viewer running at '+url);
}

