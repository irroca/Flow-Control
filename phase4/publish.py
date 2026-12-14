"""Convert the Markdown report into print pages with local figures. See docs/phase4-run.md."""
from html import escape
from pathlib import Path
import re
import argparse

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMP = ROOT / "tmp/pdfs"
CSS = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
html,body{padding:0;margin:0;font-family:"Helvetica Neue","StudyHan","Heiti SC","STHeiti","PingFang SC","Hiragino Sans GB","Noto Sans CJK SC",sans-serif;
  color:#183047;-webkit-print-color-adjust:exact;font-variant-numeric:tabular-nums}
body{background:#dce6e8}
section{width:210mm;height:296.8mm;background:#fff;position:relative;margin:0 auto;
  padding:12mm 16mm 13.5mm;page-break-after:always}
section:last-child{page-break-after:auto}
header,footer{display:flex;justify-content:space-between;align-items:center;color:#536e7b;font-size:9pt}
header{padding-bottom:2.8mm;border-bottom:1pt solid #275967;margin-bottom:6.2mm;letter-spacing:.4pt}
header b{color:#006e65;font-size:9pt;letter-spacing:1.2pt}
footer{position:absolute;bottom:8.8mm;left:16mm;right:16mm;border-top:.55pt solid #abc5c6;padding-top:2.3mm}
footer b{font-weight:500;color:#007b72;font-size:9.5pt}
main{font-size:10.8pt;line-height:1.65;display:flow-root;word-break:normal;overflow-wrap:break-word}
h2,h1,h3,th,strong{font-weight:600}
h2,h1{margin:0 0 5mm;line-height:1.35;font-size:18pt;color:#173347}
h1{font-size:26pt;letter-spacing:.3pt;line-height:1.35;margin:2mm 0 4.5mm}
h3{font-size:12.4pt;line-height:1.5;margin:5mm 0 1.5mm;color:#006f67}
p{margin:0 0 3mm}
p:last-child{margin-bottom:0}
ul,ol{margin:0;padding:0 0 0 1.42em}
li{margin:0 0 .48em}
li::marker{color:#006e65;font-weight:600}
strong{color:#133c47}
a,.local{color:#006f67;text-decoration:none;font-size:.93em}
p:has(.local){font-size:10.2pt;line-height:1.57}
em{font-style:normal;color:#51697a;font-size:.92em}
blockquote{margin:3.5mm 0 4.5mm;border-left:3.5px solid #077d75;background:#edf6f4;color:#163d49;
  padding:3mm 4.5mm;line-height:1.7}
blockquote strong{color:#005c59}
p:has(img){margin:3mm 0 4mm}
img{width:100%;height:auto;display:block}
table{border-collapse:collapse;width:100%;font-size:9.8pt;line-height:1.48;margin:3.1mm 0 4mm}
td,th{border-bottom:.55pt solid #ccdbdf;padding:1.55mm 2.0mm}
th{color:#f6fafb;background:#194354;white-space:nowrap}
tbody tr:nth-child(even){background-color:#f3f7f7}
tbody tr:has(strong){background-color:#e1f3eb}
pre{font:9.05pt/1.55 "Menlo",monospace;padding:3mm 3.7mm;margin:2.5mm 0 4mm;background:#f0f5f6;white-space:pre-wrap}
code{font-family:"Menlo",monospace;font-size:.91em;overflow-wrap:anywhere}
pre code{font-size:inherit}
section.dense main{font-size:10.3pt;line-height:1.59}
section.dense table{font-size:9.45pt;line-height:1.42}
section.dense td,section.dense th{padding:1.27mm 1.8mm}
section.dense h3{margin-top:3.6mm}
section.dense p{margin-bottom:2.5mm}
section.compact main{font-size:10.1pt;line-height:1.51}
section.compact td,section.compact th{padding:1.17mm 1.7mm}
section.compact h2{margin-bottom:3.5mm}
section.compact table{margin:2mm 0 3mm}
section.relaxed main{font-size:11.2pt;line-height:1.75}
section.relaxed table{font-size:10pt}
section.relaxed td,section.relaxed th{padding:1.8mm 2.1mm}
section.relaxed h3{margin-top:5.6mm}
@media screen{section{margin-bottom:10px}}
@media print{body{background:#fff}}
"""


def fonts(raw):
    """Remove duplicate radical encodings to keep Chinese text searchable in Chrome exports."""
    import logging
    from fontTools import subset
    from fontTools.ttLib import TTFont
    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
    css = ""
    for style,weight in [("Light",400),("Medium",600)]:
        path = Path("/System/Library/Fonts")/("STHeiti "+style+".ttc")
        if not path.exists():
            continue
        font = TTFont(path,fontNumber=1)
        options=subset.Options()
        options.layout_features=[]
        options.hinting=False
        picked=subset.Subsetter(options)
        picked.populate(text=raw+"可控生成与加速实验报告　")
        picked.subset(font)
        out=TEMP/("print-"+style+".ttf")
        font.save(out)
        css+=f'@font-face{{font-family:"StudyHan";src:url("{out.as_uri()}");font-weight:{weight}}}'
    return css


def render(source):
    md=MarkdownIt("commonmark",{"html":True}).enable("table")
    parts=re.split(r"^<!-- page (.+?) -->\s*$",source.read_text(encoding="utf-8"),flags=re.M)
    assert not parts[0].strip() and len(parts)>1
    pages=[]
    n=len(parts)//2
    for i in range(n):
        title,body=parts[2*i+1:2*i+3]
        for link in re.findall(r"\]\(([^)]+)\)",body):
            if not link.startswith(("https://","#")) and not (ROOT/link).exists():
                raise FileNotFoundError(link)
        content=md.render(body.strip()).replace("ₖ","<sub>k</sub>")
        # No private absolute filesystem links in a portable PDF.
        content=re.sub(r'<a href="(?!https://)[^"]+">(.*?)</a>',r'<span class="local">\1</span>',content)
        pages.append(f'<section><header><b>FLOW CONTROL　 /　 SD3.5</b><span>{escape(title)}</span></header>'
            f'<main>{content}</main><footer><span>可控生成与加速实验报告　　 2026.12.13</span>'
            f'<b>{i+1:02d}　/　{n:02d}</b></footer></section>')
    html=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><base href="{ROOT.as_uri()}/">'
    TEMP.mkdir(exist_ok=True,parents=True)
    faces=fonts(source.read_text(encoding="utf-8"))
    html+='<title>六步可控生成中的求值分配与局部速度修正</title><style>'+faces+CSS+'</style><body>'
    TEMP.mkdir(exist_ok=True,parents=True)
    (TEMP/"report.html").write_text(html+"".join(pages)+"</body></html>",encoding="utf-8")
    print("Prepared",n,"print pages")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,default=Path("PROJECT_REPORT.md"))
    render(ap.parse_args().source)
