"""Render observed placement estimates and realized simulated reuse on separate scales."""
import json
from pathlib import Path
import sys
from html import escape
from check_epp import check

rows=check(json.loads(Path(sys.argv[1]).read_text()))["observations"]
parts=['''<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="480" viewBox="0 0 1100 480" role="img" aria-labelledby="t d">
<title id="t">A warm-looking route can lead to a cold replica</title>
<desc id="d">The first repeated chapter reached a warm simulator. After unrelated traffic filled its cache, the picker still favored that simulator. The next request had zero reusable tokens.</desc>
<rect x="0" y="0" width="1100" height="480" fill="#f7f7f1" rx="16"/>
<g font-family="Inter, Arial, sans-serif">''']


def text(x,y,message,size=18,weight=500,fill="#16343f",align="start"):
    parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-weight="{weight}" fill="{fill}" font-size="{size}">{escape(str(message))}</text>')


def bar(x,y,ratio,caption,color):
    parts.append(f'<rect x="{x}" y="{y-16}" width="106" height="14" rx="5" fill="#dfe5e4"/>')
    if ratio>0:
        parts.append(f'<rect x="{x}" y="{y-16}" width="{106*ratio:.2f}" height="14" rx="5" fill="{color}"/>')
    text(x+53,y+26,caption,20,650,color,"middle")


text(38,48,"When a remembered route goes cold",31,750)
text(38,83,"The picker estimates reuse. The simulator counts what it actually reused.",20)
text(38,144,"Request",19,650)
text(38,180,"Destination")
text(38,243,"Selected score",19,650,"#4e4291")
text(38,269,"Scale from 0 to 1",16)
text(38,344,"Simulator hits",19,650,"#036551")
text(38,370,"Tokens reused / queried",16)
for i,r in enumerate(rows):
    x=294+154*i
    direct=r["entry"]!="proxy"
    score=None if direct else r["scores"][r["selected"]]
    if score==1 and r["hits"]==0:
        parts.append(f'<rect x="{x-17}" y="109" width="140" height="289" rx="9" fill="#f7dfcd" stroke="#bd733a"/>')
    title="Y direct" if direct else "X via EPP"
    text(x+53,144,f'{i+1}. {title}',17,650,"#16343f","middle")
    text(x+53,180,r["selected"].upper(),20,650,"#16343f","middle")
    if direct:
        text(x+53,249,"Bypassed",17,600,"#46575a","middle")
    else:
        bar(x,242,score,f"{score:g}","#4e4291")
    bar(x,343,r["hits"]/r["queries"],str(r["hits"])+" / "+str(r["queries"]),"#036551")
text(38,442,"In step 3 the picker never saw the other passage. Compare steps 2 and 4.",19,550)
parts.append("</g></svg>")
Path(sys.argv[2]).write_text("\n".join(parts)+"\n")
