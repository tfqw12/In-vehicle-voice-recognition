"""Create dependency-free SVG figures from public Stage-2 aggregate results."""
import csv
from pathlib import Path
from html import escape
from scripts.target_benchmark.protocol import load_json
from scripts.target_benchmark.stage2 import ROOT,paths


def create_figures(config):
    _,_,public=paths(config)
    def read(name):
        with (public/name).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
    rows=read('summary.csv');reliability=read('window_reliability.csv')
    methods=['wesep_verify','valid_simple_gate','gain_target_vad','calibrated_window','segment_mlp','segment_router']
    colors=['#65758b','#aa8a51','#d48e35','#148b8b','#6e65b5','#c35d67']
    names=['WeSep + verify','Duration gate','Gain VAD','Window model','Activity mask','Segment router']
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="760" viewBox="0 0 1180 760">',
         '<rect width="1180" height="760" fill="#f7f8fb"/>',
         '<style>text{font-family:Arial,sans-serif;fill:#203147}.title{font-size:24px;font-weight:700}.sub{font-size:13px;fill:#627185}.axis{font-size:12px}</style>',
         '<text x="42" y="46" class="title">Local target-speaker routing study</text>',
         '<text x="42" y="72" class="sub">AISHELL-5 Dev internal speaker-disjoint evaluation • fixed primary seed 42</text>',
         '<rect x="26" y="96" width="1128" height="360" rx="12" fill="white"/>',
         '<text x="48" y="126" font-size="17" font-weight="700">Conversation character error rate</text>']
    def text(x,y,s,attrs=''):
        svg.append(f'<text x="{x}" y="{y}" {attrs}>{escape(str(s))}</text>')
    base=396
    maximum=max(100.,max(100*float(r['cer']) for r in rows if r['method'] in methods and r['registration']=='same_session' and r['kind']=='conversation' and r['partition'] in ('internal_eval1','internal_eval2','evaluation')))
    top=int((maximum+19.999)//20)*20;scale=230/top
    for v in range(0,top+1,20):
        yy=base-v*scale
        svg.append(f'<line x1="78" x2="1118" y1="{yy}" y2="{yy}" stroke="#e9edf3"/>')
        text(42,yy+4,f'{v}%', 'class="axis"')
    for j,part in enumerate(['internal_eval1','internal_eval2','evaluation']):
        group=[r for r in rows if r['partition']==part and r['registration']=='same_session' and r['kind']=='conversation']
        mapping={r['method']:r for r in group}
        for k,m in enumerate(methods):
            cer=100*float(mapping[m]['cer']);xx=98+j*350+k*48;h=cer*scale
            svg.append(f'<rect x="{xx}" y="{base-h}" width="36" height="{h}" rx="3" fill="{colors[k]}"/>')
            text(xx+18,base-h-8,f'{cer:.1f}','font-size="11" text-anchor="middle"')
        text(238+j*350,425,part.replace('_',' '),'font-size="13" text-anchor="middle"')
    for k,name in enumerate(names):
        xx=45+k*185
        svg.append(f'<rect x="{xx}" y="475" width="12" height="12" rx="2" fill="{colors[k]}"/>')
        text(xx+20,486,name,'font-size="12"')
    svg+=['<rect x="26" y="512" width="1128" height="212" rx="12" fill="white"/>',
          '<text x="48" y="543" font-size="17" font-weight="700">Window presence calibration</text>']
    for j,part in enumerate(['calibration','internal_eval1','internal_eval2']):
        xx=315+j*280;yy=694;size=125
        svg.append(f'<line x1="{xx}" y1="{yy}" x2="{xx+size}" y2="{yy-size}" stroke="#b9c3d2" stroke-dasharray="4 4"/>')
        svg.append(f'<path d="M {xx} {yy-size} V {yy} H {xx+size}" fill="none" stroke="#8c99ab"/>')
        points=[]
        for r in reliability:
            if r['partition']!=part:continue
            px=xx+size*float(r['mean_probability']);py=yy-size*float(r['actual_presence_rate'])
            points.append(f'{px},{py}')
            svg.append(f'<circle cx="{px}" cy="{py}" r="3.5" fill="#148b8b"/>')
        svg.append(f'<polyline points="{" ".join(points)}" stroke="#148b8b" stroke-width="1.7" fill="none"/>')
        text(xx+size/2,714,part.replace('_',' '),'font-size="12" text-anchor="middle"')
    text(48,579,'Predicted probability vs. observed presence','font-size="12"')
    text(48,601,'10 equal-width bins, nonempty bins shown','font-size="12"')
    text(48,623,'Diagonal indicates agreement','font-size="12"')
    text(42,748,'Offline context • two evaluation speaker pairs • historical label-dependent gate result withdrawn','class="sub"')
    svg.append('</svg>')
    (public/'overview.svg').write_text('\n'.join(svg),encoding='utf8')
    report=public/'report.md';text_=report.read_text(encoding='utf8')
    if 'overview.svg' not in text_:
        text_=text_.replace('## Evaluation conversation results','![Stage-2 overview](overview.svg)\n\n## Evaluation conversation results')
        report.write_text(text_,encoding='utf8')
    print('FIGURE COMPLETE')

if __name__=='__main__':create_figures(load_json(ROOT/'configs/target_speaker_stage2.json'))
