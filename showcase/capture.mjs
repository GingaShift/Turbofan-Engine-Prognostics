import {chromium} from 'playwright';
import {serve} from './server.mjs';

export async function launch(channel=process.env.BROWSER || 'chrome') {
  return chromium.launch({channel, args:['--enable-gpu','--use-angle=default',
    '--disable-background-timer-throttling','--disable-renderer-backgrounding']});
}
export async function capture(task) {
  const {server,url}=await serve(0,true);
  let browser;
  try {
    browser=await launch();
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',err=>errors.push(err.message));
    page.on('console',msg=>{
      if(msg.type()==='error') errors.push(msg.text());
      if(msg.type()!=='warning') console.log(msg.text());
    });
    await page.goto(url+'/capture');
    await page.evaluate(async () => {
      const {init}=await import('./film.js');
      window.frame=await init();
    });
    await task(page);
    if(errors.length) throw Error(errors.join('\n'));
  } finally { await browser?.close(); server.close(); }
}

