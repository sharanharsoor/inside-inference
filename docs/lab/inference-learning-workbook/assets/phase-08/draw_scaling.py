"""Plot measured HPA samples. Never draw missing queue telemetry as zero."""
import json
from html import escape
from pathlib import Path
import sys

capture = json.loads(Path(sys.argv[1]).read_text())
m = capture['milestones']
rows = [r for r in capture['timeline'] if r['s'] >= m['burst'] - 1.0]
end = rows[-1]['s']
x = lambda t: 190 + max(0, t - m['burst']) / (end - m['burst']) * 858
svg = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="556" viewBox="0 0 1100 556" role="img" aria-labelledby="t d">
<title id="t">The queue drained while the autoscaler lost its signal</title>
<desc id="d">Samples from a Kubernetes horizontal autoscaler. Six clients caused the pool to grow from one ready Pod to two. Capacity stayed high during a telemetry outage and fell once queue readings returned.</desc>
<rect width="1100" height="556" rx="13" fill="#f8f7f2"/>
<g font-family="Inter, Arial, sans-serif">''']


def label(a,b,s,size=17,weight=500,color='#162e39',anchor='start'):
    svg.append(f'<text x="{a:.1f}" y="{b:.1f}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')


def line(a,b,c,d,color,width=1):
    svg.append(f'<path d="M{a:.1f},{b:.1f} L{c:.1f},{d:.1f}" fill="none" stroke="{color}" stroke-width="{width}"/>')


def dot(t,y,color):
    svg.append(f'<circle cx="{x(t):.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')


label(34,49,"Capacity stayed high while the signal was missing",31,700)
label(34,82,"Observed samples from one autoscaling run with six synthetic clients",20)
left,right=x(m['metric_unavailable']),x(m['metric_restored'])
svg.append(f'<rect x="{left:.1f}" y="132" width="{right-left:.1f}" height="290" fill="#f6ddcb"/>')
label((left+right)/2,157,'Unavailable',16,700,'#80451e','middle')
for t in range(0,int(end-m['burst'])+1,10):
    xx=x(m['burst']+t)
    line(xx,165,xx,422,'#d2d8d4')
    label(xx,450,str(t),16,500,'#394e53','middle')
for title,key,zero,step,maximum,color in (
        ('Outstanding','external_metric',249,13,6,'#104a76'),
        ('Desired Pods','deployment_desired',380,43,2,'#6e45a2'),
        ('Ready Pods','ready',467,43,2,'#116653')):
    label(24,zero-step*maximum+15,title,18,650,color)
    for tick in ([0,3,6] if maximum==6 else [1,2]):
        y=zero-step*tick
        line(190,y,1048,y,'#b6c1bd')
        label(173,y+6,tick,17,600,color,'end')
    prior=None
    for row in rows:
        value=row.get(key)
        if value is None:
            prior=None
            continue
        xx=x(row['s'])
        yy=zero-step*value
        if prior:
            line(prior[0],prior[1],xx,prior[1],color,2)
            line(xx,prior[1],xx,yy,color,2)
        dot(row['s'],yy,color)
        prior=xx,yy
label(617,482,'Seconds after the load driver started',18,550,'#31464e','middle')
label(34,528,"Each dot is an observation. The gap means no readable metric. The first zero after it means idle.",18)
svg.append('</g></svg>')
Path(sys.argv[2]).write_text('\n'.join(svg)+'\n')
