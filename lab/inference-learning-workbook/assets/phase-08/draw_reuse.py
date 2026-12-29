"""Turn measured prefix counters into a stand-alone, accessible SVG diagram."""
from html import escape
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text())
assert len(data['roundrobin']['rows']) == len(data['affinity']['rows']) == 10
svg = ['''<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="540" viewBox="0 0 1080 540" role="img" aria-labelledby="title desc">
<title id="title">Where the same ten requests land</title>
<desc id="desc">Each row shows replica A or B. Teal means the simulator reused sixteen prefix tokens. Orange means it reused zero.</desc>
<rect width="1080" height="540" fill="#f8f7f2" rx="16"/>
<g font-family="Inter, Arial, sans-serif">''']


def label(x, y, value, size=19, color='#142a38', weight=450, anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
               f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')


label(34, 49, 'Same prompts, different placement', 34, weight=700)
label(34, 86, 'Read left to right. Each replica holds two blocks, just enough for one complete prefix.', 22)
label(34, 146, 'REQUEST', 16, '#4e6468', 700)
label(34, 182, 'PREFIX', 16, '#4e6468', 700)
for i, row in enumerate(data['roundrobin']['rows']):
    center = 262 + 83*i
    label(center, 146, i+1, 18, '#4e6468', 500, 'middle')
    label(center, 182, row['group'], 24, '#102938', 700, 'middle')

for policy, title, top in (('roundrobin', 'Round robin', 207), ('affinity', 'Prefix affinity', 327)):
    run = data[policy]
    label(34, top+36, title, 22, '#112738', 700)
    label(34, top+68, f"{run['hits']} / {run['queried']} tokens", 18, '#395466')
    for i, row in enumerate(run['rows']):
        center = 262 + 83*i
        warm = row['hits'] > 0
        bg, fg = ('#0b695d', '#ffffff') if warm else ('#f9dac7', '#6a2c0b')
        svg.append(f'<rect x="{center-36}" y="{top}" width="72" height="90" rx="9" fill="{bg}"/>')
        label(center, top+36, row['pod_header'], 25, fg, 750, 'middle')
        label(center, top+68, row['hits'], 21, fg, 500, 'middle')

label(34, 471, 'Each cell shows the replica and the number of reused tokens.', 21, weight=650)
label(34, 507, 'Two local llm-d simulator processes. Placement rules belong to this lab.', 19, '#465867')
svg.append('</g></svg>')
Path(sys.argv[2]).write_text('\n'.join(svg)+'\n')
