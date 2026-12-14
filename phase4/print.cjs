// Print locally with Playwright and a system Chrome. Fail on layout overflow or broken images.
const {chromium} = require("playwright");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
(async () => {
  const browser=await chromium.launch({executablePath:process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",headless:true});
  try {
    const page=await browser.newPage();
    await page.emulateMedia({media:"print"});
    await page.goto(pathToFileURL(path.resolve("tmp/pdfs/report.html")).href);
    const layout=await page.evaluate(async()=>{
      await document.fonts.ready;
      await Promise.all([...document.images].map(el=>el.decode()));
      const out=[];
      for(const sec of document.querySelectorAll("section")){
        const main=sec.querySelector("main");
        const gap=()=>Math.floor(sec.querySelector("footer").getBoundingClientRect().top-main.getBoundingClientRect().bottom);
        if(gap()<15) sec.className="dense";
        if(gap()<15) sec.className="dense compact";
        if(gap()>106) {sec.className="relaxed";if(gap()<18)sec.className=""}
        const outside=[...main.querySelectorAll("table,pre,img,h1,h2")].some(el=>el.scrollWidth>main.clientWidth+2);
        out.push([sec.querySelector("header span").innerText,sec.className,gap(),outside]);
      }
      return out;
    });
    console.log(layout);
    if(layout.some(r=>r[2]<10||r[3])) throw Error("Print overflow");
    fs.mkdirSync("output/pdf",{recursive:true});
    await page.pdf({path:process.argv[2]||"output/pdf/flow-control-report.pdf",preferCSSPageSize:true,printBackground:true,tagged:true,outline:true});
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
